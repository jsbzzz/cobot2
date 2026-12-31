#!/usr/bin/env python3
"""Convert `BagRecorder` Raw MCAP episodes (real HW, Gazebo, or Isaac Sim) into audited `.npz`.

Decoupled Stage A converter (ROS 2 Jazzy Python 3.12, zero `torch`/`lerobot` dependency):
  - Consumes the canonical `cobot2` `BagRecorder` MCAP schema (`debug` or `train` profile).
  - Performs strictly causal stream resampling (`data_gen/mcap_sync.py`) into SI units
    (`rad`, `m`, `s`, `N`) with optional `TaskPhase` slicing for short sub-skill IL/RL datasets.
  - Writes `.npz` episodes + `manifest.json` + `summary.csv` compatible directly with
    `data_gen/convert_to_lerobot.py` (run inside `~/venvs/vla_lab/bin/python`).

Usage:
  python3 data_gen/mcap_to_npz.py --bag-root runs/phase_a2_e2e_v3/bags --out-dir runs/datasets/mcap_npz/a2_debug --allow-no-images
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

from data_gen.episode_quality import (
    BucketQuotaTracker,
    QualityThresholds,
    evaluate_episode_quality,
    extract_sensor_outcome,
)
from data_gen.action_space import action_names_for, compute_actions
from data_gen.mcap_sync import (
    ARM_STATE_NAMES,
    ENV_STATE10_NAMES,
    SyncConfig,
    parse_episode_meta,
    resample_episode_streams,
)
from data_gen.target_vec import (
    TARGET_VEC7_NAMES,
    TargetNoiseConfig,
    compute_target_vec7,
    quat_xyzw_to_approach_axis,
)


def _load_attempts_ledger(paths: list[Path]) -> dict[str, tuple[bool, str]]:
    """Map `<run_id>_ep<attempt:04d>` -> `(ok, error_code)` from harness `attempts.jsonl` files."""
    out: dict[str, tuple[bool, str]] = {}
    for p in paths:
        rp = p.expanduser().resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"attempts ledger not found: {rp}")
        run_id = rp.parent.name
        for line in rp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "attempt" not in rec:
                continue
            tid = str(rec.get("task_id") or f"{run_id}_ep{int(rec['attempt']):04d}")
            out[tid] = (bool(rec.get("ok", False)), str(rec.get("error", "") or "REJECTED"))
    return out


def _discover_bag_dirs(inputs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for raw in inputs:
        p = raw.expanduser().resolve()
        if (p / "metadata.yaml").is_file():
            found.append(p)
        elif p.is_dir():
            for meta in sorted(p.rglob("metadata.yaml")):
                found.append(meta.parent)
    # Deduplicate preserving order
    unique: list[Path] = []
    seen: set[Path] = set()
    for d in found:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def _load_zones_pose_mm(zones_path: Optional[Path]) -> dict[str, list[float]]:
    if zones_path is None or not zones_path.is_file():
        return {}
    raw = yaml.safe_load(zones_path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[float]] = {}
    for name, spec in (raw.get("zones") or {}).items():
        if isinstance(spec, dict) and spec.get("base_pose_mm") is not None:
            out[str(name)] = [float(v) for v in spec["base_pose_mm"]]
    return out


def _decode_image_msg(msg: Any, size_wh: tuple[int, int]) -> Optional[np.ndarray]:
    if hasattr(msg, "format") and hasattr(msg, "data"):
        # sensor_msgs/msg/CompressedImage
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif hasattr(msg, "encoding") and hasattr(msg, "data"):
        if not msg.data or msg.width == 0 or msg.height == 0:
            return None
        row_step = int(getattr(msg, "step", 0) or (msg.width * 3))
        if msg.encoding in ("rgb8", "bgr8") and row_step >= msg.width * 3:
            raw2d = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, row_step)
            img3 = raw2d[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
            rgb = img3 if msg.encoding == "rgb8" else cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
        else:
            return None
    else:
        return None
    tw, th = size_wh
    if rgb.shape[1] != tw or rgb.shape[0] != th:
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb.copy()


def _resolve_wrist_topic(bag_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    import rosbag2_py

    meta = rosbag2_py.Info().read_metadata(str(bag_dir), "mcap")
    counts = {t.topic_metadata.name: int(t.message_count) for t in meta.topics_with_message_count}
    for cand in ("/camera/color/image_raw", "/camera/color/image_raw/compressed"):
        if counts.get(cand, 0) > 0:
            return cand
    return "/camera/color/image_raw"


def _read_bag_streams(
    bag_dir: Path,
    *,
    wrist_topic: str,
    top_topic: str,
    img_size_wh: tuple[int, int],
    load_images: bool,
) -> dict[str, Any]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
    cls_cache: dict[str, Any] = {}

    def _msg_cls(topic: str):
        if topic not in cls_cache:
            cls_cache[topic] = get_message(type_map[topic])
        return cls_cache[topic]

    context: Optional[dict[str, Any]] = None
    events: list[tuple[int, dict[str, Any]]] = []
    arm_joints: list[tuple[int, list[float]]] = []
    rg2_joints: list[tuple[int, float]] = []
    tcp_poses: list[tuple[int, list[float]]] = []
    ext_forces: list[tuple[int, list[float]]] = []
    wrist_frames: list[tuple[int, np.ndarray]] = []
    top_frames: list[tuple[int, np.ndarray]] = []

    want_topics = {
        "/cobot2/episode_context",
        "/cobot2/task_event",
        "/rt_topic/actual_joint_position",
        "/rt_topic/actual_tcp_position",
        "/rt_topic/external_tcp_force",
        "/onrobot_joint_states",
    }
    if load_images:
        want_topics.add(wrist_topic)
        if top_topic:
            want_topics.add(top_topic)

    try:
        while reader.has_next():
            topic, raw_bytes, t_ns = reader.read_next()
            if topic not in want_topics:
                continue
            msg = deserialize_message(raw_bytes, _msg_cls(topic))
            if topic == "/cobot2/episode_context":
                try:
                    context = json.loads(msg.data)
                except Exception:
                    pass
            elif topic == "/cobot2/task_event":
                try:
                    events.append((int(t_ns), json.loads(msg.data)))
                except Exception:
                    pass
            elif topic == "/rt_topic/actual_joint_position" and len(msg.data) >= 6:
                arm_joints.append((int(t_ns), [float(v) for v in msg.data[:6]]))
            elif topic == "/rt_topic/actual_tcp_position" and len(msg.data) >= 6:
                tcp_poses.append((int(t_ns), [float(v) for v in msg.data[:6]]))
            elif topic == "/rt_topic/external_tcp_force" and len(msg.data) >= 3:
                ext_forces.append((int(t_ns), [float(v) for v in msg.data[:3]]))
            elif topic == "/onrobot_joint_states" and msg.position:
                idx = 0
                if msg.name:
                    for cand in ("finger_joint", "rg2_finger_joint"):
                        if cand in msg.name:
                            idx = msg.name.index(cand)
                            break
                if idx < len(msg.position):
                    rg2_joints.append((int(t_ns), float(msg.position[idx])))
            elif load_images and topic == wrist_topic:
                img = _decode_image_msg(msg, img_size_wh)
                if img is not None:
                    wrist_frames.append((int(t_ns), img))
            elif load_images and top_topic and topic == top_topic:
                img = _decode_image_msg(msg, img_size_wh)
                if img is not None:
                    top_frames.append((int(t_ns), img))
    finally:
        if hasattr(reader, "close"):
            reader.close()

    return {
        "context": context,
        "events": events,
        "arm_joints": arm_joints,
        "rg2_joints": rg2_joints,
        "tcp_poses": tcp_poses,
        "ext_forces": ext_forces,
        "wrist_frames": wrist_frames,
        "top_frames": top_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag-root", type=Path, action="append", required=True, help="MCAP episode dir or parent dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--zones-config", type=Path, default=None, help="Optional zones YAML for destination_zone XYZ lookup")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--img-width", type=int, default=320)
    parser.add_argument("--img-height", type=int, default=240)
    parser.add_argument("--wrist-topic", default="auto", help="auto | /camera/color/image_raw | /camera/color/image_raw/compressed")
    parser.add_argument("--top-topic", default="/overview/image_raw")
    parser.add_argument("--phases", default="", help="Comma-separated TaskPhase filter (e.g. DESCEND,GRASP,LIFT)")
    parser.add_argument("--max-age-s", type=float, default=0.25)
    parser.add_argument("--max-image-age-s", type=float, default=0.35)
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument("--max-force-n", type=float, default=0.0)
    parser.add_argument("--allow-no-images", action="store_true", help="Allow debug MCAPs without camera topics")
    parser.add_argument("--include-failed", action="store_true", help="Keep non-SUCCEEDED episodes")
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help="Enforce Phase C sensor-only quality gates (handover 3D pre-release TCP+hold, release stroke, direction match)",
    )
    parser.add_argument("--max-per-bucket", type=int, default=0, help="Optional (action, target, style) quota cap (0 disables)")
    parser.add_argument(
        "--action-space",
        choices=("abs_q", "delta_q", "delta_tcp"),
        default="abs_q",
        help="Action encoding written into `.npz`: abs_q (default) | delta_q | delta_tcp (SE(3) base-frame)",
    )
    parser.add_argument(
        "--attempts-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Optional sim-harness attempts.jsonl file(s) to drop slips/GOAL_MISS/DISTURBANCE missed by sensor-only checks",
    )
    parser.add_argument(
        "--env-state-mode",
        choices=("legacy10", "target_vec7", "none"),
        default="legacy10",
        help="Conditioning vector stored in `env_state`: legacy10 | target_vec7 (TCP-relative) | none (0-D)",
    )
    parser.add_argument("--target-bias-pos-m", type=float, default=0.0, help="Episode-fixed position bias radius [m]")
    parser.add_argument("--target-bias-rot-deg", type=float, default=0.0, help="Episode-fixed approach tilt bias [deg]")
    parser.add_argument("--target-jitter-pos-m", type=float, default=0.0, help="Per-step small position jitter radius [m]")
    parser.add_argument("--target-jitter-rot-deg", type=float, default=0.0, help="Per-step small angular jitter [deg]")
    parser.add_argument("--target-dropout-prob", type=float, default=0.0, help="Episode probability of zeroing target_vec7")
    parser.add_argument("--noise-seed", type=int, default=42, help="RNG seed for offline target_vec7 noise injection")
    args = parser.parse_args()

    bag_dirs = _discover_bag_dirs(args.bag_root)
    if not bag_dirs:
        raise RuntimeError(f"No MCAP episodes (metadata.yaml) found under {[str(p) for p in args.bag_root]}")

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_mm = _load_zones_pose_mm(args.zones_config)
    phases = tuple(p.strip().upper() for p in args.phases.split(",") if p.strip())
    cfg = SyncConfig(
        fps=float(args.fps),
        max_age_s=float(args.max_age_s),
        max_image_age_s=float(args.max_image_age_s),
        min_frames=int(args.min_frames),
        only_succeeded=not bool(args.include_failed),
        require_wrist_image=not bool(args.allow_no_images),
        require_top_image=False,
        max_force_n=float(args.max_force_n),
        # When --strict-quality is combined with --phases, run quality checks on the FULL
        # episode first (before slicing drops RELEASE/TRANSPORT), then slice below.
        phases=() if (args.strict_quality and phases) else phases,
    )

    saved_count = 0
    total_frames = 0
    summary_rows: list[dict[str, Any]] = []
    has_wrist_count = 0
    has_top_count = 0
    quota = BucketQuotaTracker(default_target=int(args.max_per_bucket))
    quality_th = QualityThresholds(max_force_n=float(args.max_force_n) if args.max_force_n > 0 else QualityThresholds().max_force_n)
    ledger_map = _load_attempts_ledger(args.attempts_jsonl) if args.attempts_jsonl else {}
    noise_cfg = TargetNoiseConfig(
        bias_pos_m=float(args.target_bias_pos_m),
        bias_rot_deg=float(args.target_bias_rot_deg),
        jitter_pos_m=float(args.target_jitter_pos_m),
        jitter_rot_deg=float(args.target_jitter_rot_deg),
        dropout_prob=float(args.target_dropout_prob),
    )
    noise_rng = random.Random(int(args.noise_seed))
    env_state_names = (
        TARGET_VEC7_NAMES
        if args.env_state_mode == "target_vec7"
        else (() if args.env_state_mode == "none" else ENV_STATE10_NAMES)
    )

    for bag_dir in bag_dirs:
        resolved_wrist = _resolve_wrist_topic(bag_dir, args.wrist_topic)
        raw = _read_bag_streams(
            bag_dir,
            wrist_topic=resolved_wrist,
            top_topic=args.top_topic,
            img_size_wh=(int(args.img_width), int(args.img_height)),
            load_images=bool(resolved_wrist or args.top_topic),
        )
        meta = parse_episode_meta(raw["context"], raw["events"], zones_pose_mm=zones_mm)
        ep = resample_episode_streams(
            meta=meta,
            events=raw["events"],
            arm_joints_deg=raw["arm_joints"],
            rg2_joints_rad=raw["rg2_joints"],
            tcp_poses_mm_deg=raw["tcp_poses"],
            ext_forces_n=raw["ext_forces"],
            wrist_frames=raw["wrist_frames"],
            top_frames=raw["top_frames"],
            cfg=cfg,
        )
        drop_reason = ep.drop_reason
        if not drop_reason and ledger_map:
            lentry = ledger_map.get(meta.task_id)
            if lentry is None:
                drop_reason = f"HARNESS_MISSING({meta.task_id})"
            elif not lentry[0]:
                drop_reason = f"HARNESS_REJECT({lentry[1]})"
        if not drop_reason and args.strict_quality:
            outcome = extract_sensor_outcome(
                action=meta.action,
                status=meta.status,
                error_code=meta.error_code,
                instruction=meta.instruction,
                target_base_m=meta.target_base_m,
                goal_base_m=meta.goal_base_m,
                state=ep.state,
                tcp_pose=ep.tcp_pose,
                holding=ep.holding,
                peak_force_n=meta.max_force_n,
                target_name=meta.target_name,
                ext_force=ep.ext_force,
                timestamps_s=ep.timestamp,
                sustained_threshold_n=quality_th.sustained_force_n,
                phase_index=ep.phase_index,
                phase_vocab=ep.phase_vocab,
            )
            verdict = evaluate_episode_quality(outcome, quality_th)
            if not verdict.accepted:
                drop_reason = ";".join(verdict.reasons)

        # Slice to requested --phases AFTER full-episode quality evaluation
        state_out = ep.state
        action_out = ep.action
        tcp_out = ep.tcp_pose
        force_out = ep.ext_force
        env_out = ep.env_state
        ts_out = ep.timestamp
        hold_out = ep.holding
        ph_idx_out = ep.phase_index
        ph_vocab_out = ep.phase_vocab
        wrist_out = ep.wrist_rgb
        top_out = ep.top_rgb

        if not drop_reason and args.strict_quality and phases:
            allow_set = {p.upper() for p in phases}
            keep_ids = [i for i, v in enumerate(ep.phase_vocab) if v.upper() in allow_set]
            mask = np.isin(ep.phase_index, keep_ids) if keep_ids else np.zeros(len(ep.state), dtype=bool)
            idxs = np.where(mask)[0]
            if len(idxs) < int(args.min_frames):
                drop_reason = f"TOO_FEW_FRAMES({len(idxs)}<{args.min_frames})"
            else:
                new_vocab: list[str] = []
                remap: dict[int, int] = {}
                new_ph = np.empty(len(idxs), dtype=np.int32)
                for k, old_i in enumerate(idxs):
                    oid = int(ep.phase_index[old_i])
                    if oid not in remap:
                        remap[oid] = len(new_vocab)
                        new_vocab.append(ep.phase_vocab[oid])
                    new_ph[k] = remap[oid]
                state_out = ep.state[idxs]
                tcp_out = ep.tcp_pose[idxs]
                force_out = ep.ext_force[idxs]
                env_out = ep.env_state[idxs]
                ts_out = (ep.timestamp[idxs] - ep.timestamp[idxs[0]]).astype(np.float32)
                hold_out = ep.holding[idxs]
                ph_idx_out = new_ph
                ph_vocab_out = tuple(new_vocab)
                wrist_out = ep.wrist_rgb[idxs] if ep.wrist_rgb is not None else None
                top_out = ep.top_rgb[idxs] if ep.top_rgb is not None else None
                action_out = np.vstack([state_out[1:], state_out[-1:]]).astype(np.float32)

        if not drop_reason and args.action_space != "abs_q":
            try:
                action_out = compute_actions(state_out, tcp_out, action_space=args.action_space)
            except ValueError as exc:
                drop_reason = f"ACTION_ENCODE_ERR({exc})"

        vec_diag: dict[str, Any] = {}
        if not drop_reason:
            if args.env_state_mode == "target_vec7":
                t_z = meta.target_grasp_z_m if meta.target_grasp_z_m is not None else meta.target_base_m[2]
                t_pos = (meta.target_base_m[0], meta.target_base_m[1], t_z)
                app_dir = quat_xyzw_to_approach_axis(meta.target_quat_xyzw)
                env_out, vec_diag = compute_target_vec7(
                    tcp_out,
                    t_pos,
                    app_dir,
                    meta.target_width_m,
                    noise_cfg=noise_cfg,
                    rng=noise_rng,
                )
            elif args.env_state_mode == "none":
                env_out = np.zeros((state_out.shape[0], 0), dtype=np.float32)

        bucket_key = quota.key(meta.action, meta.target_name, "unspecified")
        kept = quota.record(bucket_key, accepted=not bool(drop_reason), drop_reason=drop_reason)
        if not drop_reason and not kept:
            drop_reason = "QUOTA_FULL"

        row = {
            "bag_dir": bag_dir.name,
            "task_id": meta.task_id,
            "action": meta.action,
            "target": meta.target_name,
            "target_source": meta.target_source,
            "status": meta.status,
            "saved": not bool(drop_reason),
            "episode_saved": saved_count if not drop_reason else -1,
            "drop_reason": drop_reason,
            "frames": int(state_out.shape[0]) if not drop_reason else 0,
            "peak_force_n": round(float(meta.max_force_n), 2),
            "has_wrist": (wrist_out is not None) if not drop_reason else False,
            "has_top": (top_out is not None) if not drop_reason else False,
            "phases": ",".join(ph_vocab_out) if not drop_reason else "",
            "bias_pos_mm": vec_diag.get("bias_pos_mm", ""),
            "bias_rot_deg": vec_diag.get("bias_rot_deg", ""),
            "vec_dropped": vec_diag.get("dropped", ""),
        }
        summary_rows.append(row)

        if drop_reason:
            print(f"[DROP] {bag_dir.name} ({meta.action}/{meta.target_name}): {drop_reason}", flush=True)
            continue

        ep_path = out_dir / f"ep_{saved_count:04d}.npz"
        payload: dict[str, np.ndarray] = {
            "state": state_out,
            "action": action_out,
            "tcp_pose": tcp_out,
            "ext_force": force_out,
            "env_state": env_out,
            "timestamp": ts_out,
            "holding": hold_out,
            "phase_index": ph_idx_out,
            "phase_vocab": np.asarray(list(ph_vocab_out)),
            "task": np.asarray(meta.instruction),
        }
        if wrist_out is not None:
            payload["wrist_rgb"] = wrist_out
            has_wrist_count += 1
        if top_out is not None:
            payload["top_rgb"] = top_out
            has_top_count += 1
        np.savez_compressed(ep_path, **payload)
        total_frames += int(state_out.shape[0])
        print(
            f"[SAVE] {ep_path.name} <- {bag_dir.name} | {meta.action}/{meta.target_name} "
            f"frames={state_out.shape[0]} peakF={meta.max_force_n:.1f}N wrist={wrist_out is not None} top={top_out is not None}",
            flush=True,
        )
        saved_count += 1

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    has_wrist_any = has_wrist_count > 0
    has_top_any = has_top_count > 0
    if saved_count > 0 and (0 < has_wrist_count < saved_count or 0 < has_top_count < saved_count):
        print(
            f"[WARN] Mixed camera availability across saved episodes: "
            f"wrist={has_wrist_count}/{saved_count}, top={has_top_count}/{saved_count}. "
            "Separate debug and train MCAPs before convert_to_lerobot.py.",
            flush=True,
        )

    manifest = {
        "schema": "cobot2_mcap_npz_v1",
        "source": "bag_recorder_mcap",
        "fps": float(args.fps),
        "img_width": int(args.img_width),
        "img_height": int(args.img_height),
        "has_wrist_rgb": has_wrist_any,
        "has_top_rgb": has_top_any,
        "episodes_with_wrist": has_wrist_count,
        "episodes_with_top": has_top_count,
        "phases_filter": list(phases),
        "strict_quality": bool(args.strict_quality),
        "quota_summary": quota.summary_dict(),
        "saved_episodes": saved_count,
        "total_bags": len(bag_dirs),
        "total_frames": total_frames,
        "state_names": list(ARM_STATE_NAMES),
        "action_space": str(args.action_space),
        "action_names": list(action_names_for(args.action_space)),
        "env_state_mode": str(args.env_state_mode),
        "env_state_names": list(env_state_names),
        "target_noise_config": {
            "bias_pos_m": noise_cfg.bias_pos_m,
            "bias_rot_deg": noise_cfg.bias_rot_deg,
            "jitter_pos_m": noise_cfg.jitter_pos_m,
            "jitter_rot_deg": noise_cfg.jitter_rot_deg,
            "dropout_prob": noise_cfg.dropout_prob,
            "noise_seed": int(args.noise_seed),
        },
        "attempts_jsonl": [str(p) for p in args.attempts_jsonl],
        "force_names": ["fx_n", "fy_n", "fz_n"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] saved={saved_count}/{len(bag_dirs)} frames={total_frames} -> {out_dir}", flush=True)
    return 0 if saved_count > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
