"""Pure-Python causal stream synchronization and quality filtering for `BagRecorder` MCAP data.

No `rclpy`, `rosbag2_py`, `torch`, `lerobot`, or `cv2` dependencies so unit tests and reuse stay
fast and decoupled from ROS 2 / ML runtimes. All numeric outputs follow REP-103 SI units
(`m`, `rad`, `s`, `N`).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

ARM_STATE_NAMES: tuple[str, ...] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "rg2_finger_joint",
)

TCP_NAMES: tuple[str, ...] = ("tcp_x_m", "tcp_y_m", "tcp_z_m", "tcp_rx_rad", "tcp_ry_rad", "tcp_rz_rad")

ENV_STATE10_NAMES: tuple[str, ...] = (
    "t_place",
    "t_handover",
    "t_clear",
    "t_press",
    "goal_x_m",
    "goal_y_m",
    "goal_z_m",
    "target_x_m",
    "target_y_m",
    "target_z_m",
)

ACTION_TEMPLATES: dict[str, str] = {
    "PLACE_AT": "pick up the {obj} and place it at the target position",
    "PLACE_ON_OBJECT": "pick up the {obj} and place it on the secondary object",
    "HANDOVER": "pick up the {obj} and hand it over to the user",
    "TIDY": "tidy the {obj} into the tray",
    "CLEAR_OBSTACLE": "move obstacle {obj} aside",
    "PRESS": "press the {obj}",
    "PUSH_SLIDE": "push and slide the {obj}",
    "RETURN_LOOKOUT": "return to lookout pose",
}


@dataclass(frozen=True)
class SyncConfig:
    """Sampling & quality-gate parameters for MCAP-to-episode conversion."""

    fps: float = 10.0
    max_age_s: float = 0.25
    max_image_age_s: float = 0.35
    min_frames: int = 10
    only_succeeded: bool = True
    require_wrist_image: bool = True
    require_top_image: bool = False
    max_force_n: float = 0.0  # <= 0 disables peak-force rejection
    phases: tuple[str, ...] = ()  # empty = entire episode; e.g. ("DESCEND", "GRASP", "LIFT")


@dataclass
class EpisodeMeta:
    """Parsed real-sensor-only metadata from `/cobot2/episode_context` and `/cobot2/task_event`."""

    task_id: str = ""
    action: str = ""
    target_name: str = "object"
    target_source: str = ""
    instruction: str = ""
    environment: str = ""
    status: str = "UNKNOWN"  # SUCCEEDED | FAILED | CANCELED | UNKNOWN
    error_code: str = ""
    target_base_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_grasp_z_m: Optional[float] = None
    target_quat_xyzw: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    target_width_m: float = 0.0
    goal_base_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    destination_zone: str = ""
    max_force_n: float = 0.0
    env_state10: np.ndarray = field(default_factory=lambda: np.zeros(10, dtype=np.float32))


@dataclass
class SyncedEpisode:
    """Synchronized episode arrays ready for `.npz` serialization and `convert_to_lerobot.py`."""

    meta: EpisodeMeta
    state: np.ndarray          # float32 (T, 7) [j1..j6 rad, rg2_finger_joint rad]
    action: np.ndarray         # float32 (T, 7) next-step state (last frame repeated)
    tcp_pose: np.ndarray       # float32 (T, 6) [x_m, y_m, z_m, rx_rad, ry_rad, rz_rad]
    ext_force: np.ndarray      # float32 (T, 3) [Fx, Fy, Fz] N
    env_state: np.ndarray      # float32 (T, 10)
    timestamp: np.ndarray      # float32 (T,) seconds from episode start
    holding: np.ndarray        # bool (T,)
    phase_index: np.ndarray    # int32 (T,) index into `phase_vocab`
    phase_vocab: tuple[str, ...]
    wrist_rgb: Optional[np.ndarray] = None  # uint8 (T, H, W, 3) or None
    top_rgb: Optional[np.ndarray] = None    # uint8 (T, H, W, 3) or None
    drop_reason: str = ""


def _finite_vec(seq: Any, length: int, default: float = 0.0) -> list[float]:
    if not isinstance(seq, (list, tuple)) or len(seq) < length:
        return [default] * length
    out: list[float] = []
    for i in range(length):
        v = float(seq[i])
        out.append(v if math.isfinite(v) else default)
    return out


def parse_episode_meta(
    context: Optional[Mapping[str, Any]],
    events: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    zones_pose_mm: Optional[Mapping[str, Sequence[float]]] = None,
) -> EpisodeMeta:
    """Extract real-sensor metadata strictly from `episode_context` and `task_event` (zero sim GT)."""
    ctx = dict(context or {})
    action = str(ctx.get("action", "")).strip().upper()
    task_id = str(ctx.get("task_id", "")).strip()
    env_name = str(ctx.get("environment", "")).strip()

    tgt = ctx.get("target") or {}
    target_name = str(tgt.get("name", "object")).strip() or "object"
    target_source = str(tgt.get("from", tgt.get("source", ""))).strip()
    t_mm = _finite_vec(tgt.get("base_mm"), 3, 0.0)
    target_m = (t_mm[0] * 0.001, t_mm[1] * 0.001, t_mm[2] * 0.001)
    raw_gz = tgt.get("grasp_z_mm")
    target_grasp_z_m = (float(raw_gz) * 0.001) if (raw_gz is not None and math.isfinite(float(raw_gz))) else None
    q_raw = _finite_vec(tgt.get("quat_xyzw"), 4, 0.0)
    if sum(v * v for v in q_raw) < 1e-8:
        target_quat = (1.0, 0.0, 0.0, 0.0)
    else:
        target_quat = (q_raw[0], q_raw[1], q_raw[2], q_raw[3])
    raw_w = tgt.get("width_mm")
    target_width_m = (float(raw_w) * 0.001) if (raw_w is not None and math.isfinite(float(raw_w))) else 0.0

    dest = ctx.get("destination") or {}
    dest_zone = str(dest.get("zone") or "").strip()
    if dest.get("base_pose_mm") is not None:
        g_mm = _finite_vec(dest.get("base_pose_mm"), 3, 0.0)
        goal_m = (g_mm[0] * 0.001, g_mm[1] * 0.001, g_mm[2] * 0.001)
    elif dest_zone and zones_pose_mm and dest_zone in zones_pose_mm:
        g_mm = _finite_vec(zones_pose_mm[dest_zone], 3, 0.0)
        goal_m = (g_mm[0] * 0.001, g_mm[1] * 0.001, g_mm[2] * 0.001)
    else:
        goal_m = (0.0, 0.0, 0.0)

    raw_utt = str(ctx.get("raw_utterance", "")).strip()
    if raw_utt:
        instr = raw_utt
    else:
        tmpl = ACTION_TEMPLATES.get(action, "execute {obj}")
        instr = tmpl.format(obj=target_name)

    status = "UNKNOWN"
    err_code = ""
    for _, ev in sorted(events, key=lambda item: int(item[0])):
        ev_name = str(ev.get("event", "")).strip().lower()
        if ev_name == "task_succeeded":
            status = "SUCCEEDED"
            err_code = ""
        elif ev_name in ("task_failed", "task_aborted"):
            status = "FAILED"
            err_code = str((ev.get("detail") or {}).get("error_code", "FAILED"))
        elif ev_name == "task_canceled":
            status = "CANCELED"
            err_code = "CANCELED"

    env_vec = np.array(
        [
            1.0 if action in ("PLACE_AT", "PLACE_ON_OBJECT", "TIDY") else 0.0,
            1.0 if action == "HANDOVER" else 0.0,
            1.0 if action in ("CLEAR_OBSTACLE", "PUSH_SLIDE") else 0.0,
            1.0 if action == "PRESS" else 0.0,
            goal_m[0],
            goal_m[1],
            goal_m[2],
            target_m[0],
            target_m[1],
            target_m[2],
        ],
        dtype=np.float32,
    )
    return EpisodeMeta(
        task_id=task_id,
        action=action,
        target_name=target_name,
        target_source=target_source,
        instruction=instr,
        environment=env_name,
        status=status,
        error_code=err_code,
        target_base_m=target_m,
        target_grasp_z_m=target_grasp_z_m,
        target_quat_xyzw=target_quat,
        target_width_m=target_width_m,
        goal_base_m=goal_m,
        destination_zone=dest_zone,
        env_state10=env_vec,
    )


def causal_latest_at(
    timestamps_ns: Sequence[int],
    values: Sequence[Any],
    t_ns: int,
    max_age_ns: int,
) -> Optional[Any]:
    """Return latest value with `ts <= t_ns` and `t_ns - ts <= max_age_ns` (strictly causal)."""
    if not timestamps_ns:
        return None
    idx = bisect_right(timestamps_ns, int(t_ns)) - 1
    if idx < 0:
        return None
    if max_age_ns >= 0 and (int(t_ns) - int(timestamps_ns[idx])) > max_age_ns:
        return None
    return values[idx]


def _extract_phase_spans(
    events: Sequence[tuple[int, Mapping[str, Any]]],
    t_end_ns: int,
) -> list[tuple[int, int, str, bool]]:
    """Build ordered `(start_ns, end_ns, phase, holding_object)` intervals from `task_event`."""
    spans: list[tuple[int, int, str, bool]] = []
    if not events:
        return spans
    ordered = sorted(events, key=lambda item: int(item[0]))
    for i, (t_ns, ev) in enumerate(ordered):
        nxt_ns = int(ordered[i + 1][0]) if (i + 1 < len(ordered)) else max(int(t_ns), int(t_end_ns))
        ph = str(ev.get("phase", "UNKNOWN")).strip().upper() or "UNKNOWN"
        hold = bool(ev.get("holding_object", False))
        spans.append((int(t_ns), nxt_ns, ph, hold))
    return spans


def resample_episode_streams(
    *,
    meta: EpisodeMeta,
    events: Sequence[tuple[int, Mapping[str, Any]]],
    arm_joints_deg: Sequence[tuple[int, Sequence[float]]],
    rg2_joints_rad: Sequence[tuple[int, float]],
    tcp_poses_mm_deg: Sequence[tuple[int, Sequence[float]]] = (),
    ext_forces_n: Sequence[tuple[int, Sequence[float]]] = (),
    wrist_frames: Sequence[tuple[int, Any]] = (),
    top_frames: Sequence[tuple[int, Any]] = (),
    cfg: SyncConfig = SyncConfig(),
) -> SyncedEpisode:
    """Causally resample asynchronous `BagRecorder` streams onto a uniform `cfg.fps` grid."""
    empty_ep = SyncedEpisode(
        meta=meta,
        state=np.zeros((0, 7), dtype=np.float32),
        action=np.zeros((0, 7), dtype=np.float32),
        tcp_pose=np.zeros((0, 6), dtype=np.float32),
        ext_force=np.zeros((0, 3), dtype=np.float32),
        env_state=np.zeros((0, 10), dtype=np.float32),
        timestamp=np.zeros((0,), dtype=np.float32),
        holding=np.zeros((0,), dtype=bool),
        phase_index=np.zeros((0,), dtype=np.int32),
        phase_vocab=(),
    )

    if cfg.only_succeeded and meta.status != "SUCCEEDED":
        empty_ep.drop_reason = f"STATUS_{meta.status}" + (f"({meta.error_code})" if meta.error_code else "")
        return empty_ep
    if not arm_joints_deg:
        empty_ep.drop_reason = "NO_ARM_JOINTS"
        return empty_ep
    if not rg2_joints_rad:
        empty_ep.drop_reason = "NO_RG2_JOINTS"
        return empty_ep

    arm_s = sorted(arm_joints_deg, key=lambda x: int(x[0]))
    rg2_s = sorted(rg2_joints_rad, key=lambda x: int(x[0]))
    tcp_s = sorted(tcp_poses_mm_deg, key=lambda x: int(x[0]))
    frc_s = sorted(ext_forces_n, key=lambda x: int(x[0]))
    w_s = sorted(wrist_frames, key=lambda x: int(x[0]))
    t_s = sorted(top_frames, key=lambda x: int(x[0]))

    arm_ts, arm_vals = [int(a[0]) for a in arm_s], [a[1] for a in arm_s]
    rg2_ts, rg2_vals = [int(a[0]) for a in rg2_s], [float(a[1]) for a in rg2_s]
    tcp_ts, tcp_vals = [int(a[0]) for a in tcp_s], [a[1] for a in tcp_s]
    frc_ts, frc_vals = [int(a[0]) for a in frc_s], [a[1] for a in frc_s]
    w_ts, w_vals = [int(a[0]) for a in w_s], [a[1] for a in w_s]
    top_ts, top_vals = [int(a[0]) for a in t_s], [a[1] for a in t_s]

    if cfg.require_wrist_image and not w_ts:
        empty_ep.drop_reason = "NO_WRIST_IMAGES"
        return empty_ep
    if cfg.require_top_image and not top_ts:
        empty_ep.drop_reason = "NO_TOP_IMAGES"
        return empty_ep

    t_start_ns = max(arm_ts[0], rg2_ts[0])
    t_end_ns = min(arm_ts[-1], rg2_ts[-1])
    if cfg.require_wrist_image:
        t_start_ns = max(t_start_ns, w_ts[0])
        t_end_ns = min(t_end_ns, w_ts[-1])
    if cfg.require_top_image:
        t_start_ns = max(t_start_ns, top_ts[0])
        t_end_ns = min(t_end_ns, top_ts[-1])

    dt_ns = int(round(1e9 / max(1.0, float(cfg.fps))))
    max_age_ns = int(round(max(0.0, float(cfg.max_age_s)) * 1e9))
    max_img_age_ns = int(round(max(0.0, float(cfg.max_image_age_s)) * 1e9))

    phase_spans = _extract_phase_spans(events, t_end_ns)
    ev_ts = [sp[0] for sp in phase_spans]
    ev_meta = [(sp[2], sp[3]) for sp in phase_spans]
    allowed_phases = {p.strip().upper() for p in cfg.phases if p.strip()}

    phase_vocab_list: list[str] = []
    phase_to_id: dict[str, int] = {}
    states: list[np.ndarray] = []
    tcps: list[np.ndarray] = []
    forces: list[np.ndarray] = []
    stamps_s: list[float] = []
    first_emitted_ns: Optional[int] = None
    holds: list[bool] = []
    phase_ids: list[int] = []
    w_out: list[Any] = []
    top_out: list[Any] = []
    peak_force = 0.0

    t_ns = t_start_ns
    while t_ns <= t_end_ns:
        ev_info = causal_latest_at(ev_ts, ev_meta, t_ns, max_age_ns=-1)
        ph_name, is_hold = ev_info if ev_info is not None else ("UNKNOWN", False)
        if allowed_phases and ph_name not in allowed_phases:
            t_ns += dt_ns
            continue

        j_deg = causal_latest_at(arm_ts, arm_vals, t_ns, max_age_ns)
        g_rad = causal_latest_at(rg2_ts, rg2_vals, t_ns, max_age_ns)
        if j_deg is None or g_rad is None or len(j_deg) < 6:
            t_ns += dt_ns
            continue
        q7 = np.array([math.radians(float(j_deg[i])) for i in range(6)] + [float(g_rad)], dtype=np.float32)
        if not np.all(np.isfinite(q7)):
            empty_ep.drop_reason = "NON_FINITE_STATE"
            return empty_ep

        w_img = causal_latest_at(w_ts, w_vals, t_ns, max_img_age_ns) if w_ts else None
        top_img = causal_latest_at(top_ts, top_vals, t_ns, max_img_age_ns) if top_ts else None
        if cfg.require_wrist_image and w_img is None:
            t_ns += dt_ns
            continue
        if cfg.require_top_image and top_img is None:
            t_ns += dt_ns
            continue

        tcp_raw = causal_latest_at(tcp_ts, tcp_vals, t_ns, max_age_ns) if tcp_ts else None
        if tcp_raw is not None and len(tcp_raw) >= 6:
            tcp6 = np.array(
                [float(tcp_raw[i]) * 0.001 for i in range(3)]
                + [math.radians(float(tcp_raw[i])) for i in range(3, 6)],
                dtype=np.float32,
            )
            if not np.all(np.isfinite(tcp6)):
                tcp6 = np.zeros(6, dtype=np.float32)
        else:
            tcp6 = np.zeros(6, dtype=np.float32)

        f_raw = causal_latest_at(frc_ts, frc_vals, t_ns, max_age_ns) if frc_ts else None
        if f_raw is not None and len(f_raw) >= 3:
            f3 = np.array([float(f_raw[i]) for i in range(3)], dtype=np.float32)
            if not np.all(np.isfinite(f3)):
                f3 = np.zeros(3, dtype=np.float32)
        else:
            f3 = np.zeros(3, dtype=np.float32)

        fn = float(np.linalg.norm(f3))
        if fn > peak_force:
            peak_force = fn

        if ph_name not in phase_to_id:
            phase_to_id[ph_name] = len(phase_vocab_list)
            phase_vocab_list.append(ph_name)

        if first_emitted_ns is None:
            first_emitted_ns = t_ns
        states.append(q7)
        tcps.append(tcp6)
        forces.append(f3)
        stamps_s.append((t_ns - first_emitted_ns) * 1e-9)
        holds.append(is_hold)
        phase_ids.append(phase_to_id[ph_name])
        if w_img is not None:
            w_out.append(w_img)
        if top_img is not None:
            top_out.append(top_img)
        t_ns += dt_ns

    meta.max_force_n = round(peak_force, 3)
    if len(states) < int(cfg.min_frames):
        empty_ep.drop_reason = f"TOO_FEW_FRAMES({len(states)}<{cfg.min_frames})"
        return empty_ep
    if cfg.max_force_n > 0.0 and peak_force > float(cfg.max_force_n):
        empty_ep.drop_reason = f"FORCE_EXCEEDED({peak_force:.1f}N>{cfg.max_force_n:.1f}N)"
        return empty_ep

    state_arr = np.stack(states, axis=0).astype(np.float32)
    action_arr = np.vstack([state_arr[1:], state_arr[-1:]]).astype(np.float32)
    env_arr = np.tile(meta.env_state10.astype(np.float32), (state_arr.shape[0], 1))
    wrist_arr = np.stack(w_out, axis=0).astype(np.uint8) if (w_out and len(w_out) == len(states)) else None
    top_arr = np.stack(top_out, axis=0).astype(np.uint8) if (top_out and len(top_out) == len(states)) else None

    return SyncedEpisode(
        meta=meta,
        state=state_arr,
        action=action_arr,
        tcp_pose=np.stack(tcps, axis=0).astype(np.float32),
        ext_force=np.stack(forces, axis=0).astype(np.float32),
        env_state=env_arr,
        timestamp=np.asarray(stamps_s, dtype=np.float32),
        holding=np.asarray(holds, dtype=bool),
        phase_index=np.asarray(phase_ids, dtype=np.int32),
        phase_vocab=tuple(phase_vocab_list),
        wrist_rgb=wrist_arr,
        top_rgb=top_arr,
        drop_reason="",
    )
