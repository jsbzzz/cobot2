#!/usr/bin/env python3
"""Audit raw episode datasets from `collect_lerobot_demos.py` and emit individual PNG charts + JSON summary.

Outputs under `--audit-dir` (defaults to `runs/dataset_audit/<raw_dir.name>`):
  - `audit_summary.json`: per-object / per-style / per-set counts, success rate, force/error stats
  - `dist_attempts_by_object.png`: success vs drop counts per object
  - `dist_force_n.png`: distribution of per-frame external TCP force norm (N)
  - `dist_joint_velocity.png`: per-joint absolute step delta |dq| (rad/step at collection fps)
  - `dist_goals_xy.png`: workspace goal XY scatter colored by grasp style
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_bar_by_object(out_path: Path, attempts: list[dict[str, Any]]) -> None:
    objs = sorted({str(r.get("object", "unknown")) for r in attempts})
    if not objs:
        return
    ok_counts = [sum(1 for r in attempts if r.get("object") == o and r.get("ok")) for o in objs]
    drop_counts = [sum(1 for r in attempts if r.get("object") == o and not r.get("ok")) for o in objs]
    x = np.arange(len(objs))
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    ax.bar(x, ok_counts, label="Saved", color="#2f855a")
    ax.bar(x, drop_counts, bottom=ok_counts, label="Dropped", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(objs, rotation=20, ha="right")
    ax.set_ylabel("Attempts")
    ax.set_title("Attempt Outcomes by Object")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_force_hist(out_path: Path, force_norms: np.ndarray) -> None:
    if force_norms.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    ax.hist(force_norms, bins=40, color="#2b6cb0", edgecolor="white", linewidth=0.5)
    p95 = float(np.percentile(force_norms, 95))
    p99 = float(np.percentile(force_norms, 99))
    ax.axvline(p95, color="#d69e2e", linestyle="--", linewidth=1.4, label=f"p95={p95:.1f} N")
    ax.axvline(p99, color="#c53030", linestyle="--", linewidth=1.4, label=f"p99={p99:.1f} N")
    ax.set_xlabel("External TCP Force Norm (N)")
    ax.set_ylabel("Frames")
    ax.set_title("Per-Frame External TCP Force Distribution")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_joint_delta_plot(out_path: Path, max_dq: np.ndarray, p99_dq: np.ndarray, names: list[str]) -> None:
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=140)
    w = 0.38
    ax.bar(x - w / 2, p99_dq, width=w, label="p99 |dq| (rad/step)", color="#3182ce")
    ax.bar(x + w / 2, max_dq, width=w, label="max |dq| (rad/step)", color="#e53e3e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("rad / step")
    ax.set_title("Per-Joint Step Delta Distribution Across Saved Episodes")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_goals_scatter(out_path: Path, saved_attempts: list[dict[str, Any]]) -> None:
    if not saved_attempts:
        return
    styles = sorted({str(r.get("grasp_style", "unknown")) for r in saved_attempts})
    colors = {"top": "#2f855a", "oblique": "#d69e2e", "side": "#2b6cb0"}
    markers = {"pick_and_place": "o", "pick_and_handover": "^", "clear_obstacle": "s"}
    fig, ax = plt.subplots(figsize=(6.8, 5.5), dpi=140)
    for st in styles:
        for tk, mk in markers.items():
            pts = [r["env_state"] for r in saved_attempts if r.get("grasp_style") == st and r.get("task") == tk and r.get("env_state")]
            if not pts:
                continue
            arr = np.asarray(pts, dtype=np.float64)
            # env_state[10] = [t_place, t_ho, t_clear, goal_x, goal_y, ...]; env_state[4] = [goal_x, goal_y, ...]
            gx, gy = (arr[:, 3], arr[:, 4]) if arr.shape[1] >= 10 else (arr[:, 0], arr[:, 1])
            ax.scatter(gx, gy, s=48, alpha=0.85, marker=mk, label=f"{tk} ({st})", color=colors.get(st, "#718096"))
    ax.set_xlabel("goal_x_m (base_link)")
    ax.set_ylabel("goal_y_m (base_link)")
    ax.set_title("Saved Episode Goal XY Distribution by Task & Grasp Style")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, default=None)
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    audit_dir = args.audit_dir.resolve() if args.audit_dir is not None else (Path("runs/dataset_audit") / raw_dir.name).resolve()
    audit_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    attempts_path = raw_dir / "attempts.jsonl"
    attempts = [json.loads(line) for line in attempts_path.read_text(encoding="utf-8").splitlines() if line.strip()] if attempts_path.is_file() else []
    saved_attempts = [r for r in attempts if r.get("ok")]

    ep_files = sorted(raw_dir.glob("ep_*.npz"))
    force_chunks: list[np.ndarray] = []
    dq_chunks: list[np.ndarray] = []
    lengths: list[int] = []
    state_names = list(manifest.get("state_names", [f"j{i}" for i in range(7)]))

    for ep in ep_files:
        with np.load(ep, allow_pickle=False) as d:
            st = d["state"]
            ef = d["ext_force"]
            lengths.append(int(st.shape[0]))
            if ef.shape[0] > 0:
                force_chunks.append(np.linalg.norm(ef, axis=1))
            if st.shape[0] > 1:
                dq_chunks.append(np.abs(np.diff(st, axis=0)))

    force_all = np.concatenate(force_chunks) if force_chunks else np.zeros((0,), dtype=np.float32)
    dq_all = np.concatenate(dq_chunks, axis=0) if dq_chunks else np.zeros((0, len(state_names)), dtype=np.float32)
    p99_dq = np.percentile(dq_all, 99, axis=0) if dq_all.shape[0] > 0 else np.zeros(len(state_names))
    max_dq = np.max(dq_all, axis=0) if dq_all.shape[0] > 0 else np.zeros(len(state_names))

    goal_errs = [float(r["goal_xy_err_mm"]) for r in saved_attempts if r.get("goal_xy_err_mm") is not None]
    fail_reasons = Counter(str(r.get("error", "UNKNOWN")) for r in attempts if not r.get("ok"))

    summary = {
        "run_id": manifest.get("run_id", raw_dir.name),
        "saved_episodes": len(ep_files),
        "total_attempts": len(attempts),
        "success_rate": round(len(saved_attempts) / max(1, len(attempts)), 4),
        "total_frames": int(sum(lengths)),
        "frame_len_min_mean_max": [int(min(lengths)), round(float(np.mean(lengths)), 1), int(max(lengths))] if lengths else [0, 0.0, 0],
        "counts_by_object_saved": dict(sorted(Counter(str(r.get("object", "")) for r in saved_attempts).items())),
        "counts_by_task_saved": dict(sorted(Counter(str(r.get("task", "")) for r in saved_attempts).items())),
        "counts_by_style_saved": dict(sorted(Counter(str(r.get("grasp_style", "")) for r in saved_attempts).items())),
        "counts_by_set_saved": dict(sorted(Counter(str(r.get("scene_set", "")) for r in saved_attempts).items())),
        "failure_reasons": dict(fail_reasons),
        "max_other_disp_mm_saved": round(max((float(r.get("max_other_disp_mm", 0.0)) for r in saved_attempts), default=0.0), 1),
        "max_other_tilt_deg_saved": round(max((float(r.get("max_other_tilt_deg", 0.0)) for r in saved_attempts), default=0.0), 1),
        "goal_xy_err_mm_mean_p95": [round(float(np.mean(goal_errs)), 1), round(float(np.percentile(goal_errs, 95)), 1)] if goal_errs else None,
        "force_n_p95_p99_max": [round(float(np.percentile(force_all, 95)), 2), round(float(np.percentile(force_all, 99)), 2), round(float(np.max(force_all)), 2)] if force_all.size > 0 else None,
        "joint_p99_dq_rad": {n: round(float(v), 4) for n, v in zip(state_names, p99_dq)},
        "joint_max_dq_rad": {n: round(float(v), 4) for n, v in zip(state_names, max_dq)},
    }

    (audit_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_bar_by_object(audit_dir / "dist_attempts_by_object.png", attempts)
    _save_force_hist(audit_dir / "dist_force_n.png", force_all)
    _save_joint_delta_plot(audit_dir / "dist_joint_velocity.png", max_dq, p99_dq, state_names)
    _save_goals_scatter(audit_dir / "dist_goals_xy.png", saved_attempts)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
