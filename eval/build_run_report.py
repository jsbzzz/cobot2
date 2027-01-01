#!/usr/bin/env python3
"""Generate per-episode telemetry plots, diagnostics.json, and an interactive HTML dashboard.

Works on both:
  - A single evaluator output directory containing `summary.json`
  - A benchmark root directory containing nested `*/summary.json` directories

Each episode produces:
  - `<eval_dir>/plots/<tag>_telemetry.png` (individual high-resolution 5-panel time-series plot)
  - `<eval_dir>/diagnostics.json` (uncompressed per-episode metrics including pre-grasp push)
And at `--run-root`:
  - `<run_root>/report.html` (self-contained filterable visual inspector with GIF/PNG/plot/CSV links)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

# Configure Korean font cleanly for matplotlib PNG plots (Noto Sans CJK KR installed locally)
_KO_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
_KO_FONT_NAME = None
for _fp in _KO_CANDIDATES:
    if Path(_fp).exists():
        try:
            fm.fontManager.addfont(_fp)
            _KO_FONT_NAME = fm.FontProperties(fname=_fp).get_name()
            break
        except Exception:
            continue
if _KO_FONT_NAME:
    plt.rcParams["font.family"] = [_KO_FONT_NAME, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _safe_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _compute_series_and_metrics(
    res: dict[str, Any],
    rows: list[dict[str, str]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    steps = np.array([int(_safe_float(r, "step", i)) for i, r in enumerate(rows)], dtype=np.int32)
    t_s = np.array([_safe_float(r, "t_s", i * 0.1) for i, r in enumerate(rows)], dtype=np.float64)
    lift_mm = np.array([_safe_float(r, "lift_mm") for r in rows], dtype=np.float64)
    tcp_lift_mm = np.array([_safe_float(r, "tcp_lift_mm") for r in rows], dtype=np.float64)
    follow_err_mm = (
        np.array([_safe_float(r, "follow_err_mm") for r in rows], dtype=np.float64)
        if rows and "follow_err_mm" in rows[0]
        else np.abs(lift_mm - tcp_lift_mm)
    )
    obj_tilt = np.array([_safe_float(r, "obj_tilt_deg") for r in rows], dtype=np.float64)
    obj_tcp_xy = np.array([_safe_float(r, "obj_tcp_xy_mm") for r in rows], dtype=np.float64)
    force_n = np.array([_safe_float(r, "force_n") for r in rows], dtype=np.float64)
    rg2_act = np.array([_safe_float(r, "rg2_actual_rad") for r in rows], dtype=np.float64)
    rg2_cmd = np.array([_safe_float(r, "rg2_cmd_rad") for r in rows], dtype=np.float64)
    squeeze = np.array([_safe_float(r, "squeeze_rad") for r in rows], dtype=np.float64)
    act_dx = np.array([_safe_float(r, "act_dx_mm") for r in rows], dtype=np.float64)
    act_dy = np.array([_safe_float(r, "act_dy_mm") for r in rows], dtype=np.float64)
    act_dz = np.array([_safe_float(r, "act_dz_mm") for r in rows], dtype=np.float64)
    manip = np.array([_safe_float(r, "manip") for r in rows], dtype=np.float64)
    j1_deg = np.array([_safe_float(r, "j1_deg") for r in rows], dtype=np.float64)

    # Compute object horizontal displacement from start (use logged column if present, else target_x/y_m)
    if rows and "obj_disp_xy_mm" in rows[0]:
        obj_disp_xy = np.array([_safe_float(r, "obj_disp_xy_mm") for r in rows], dtype=np.float64)
    elif rows and "target_x_m" in rows[0] and "target_y_m" in rows[0]:
        tx = np.array([_safe_float(r, "target_x_m") for r in rows], dtype=np.float64)
        ty = np.array([_safe_float(r, "target_y_m") for r in rows], dtype=np.float64)
        obj_disp_xy = np.hypot(tx - tx[0], ty - ty[0]) * 1000.0
    else:
        obj_disp_xy = np.zeros_like(t_s)

    if rows and "other_obj_max_disp_mm" in rows[0]:
        other_disp = np.array([_safe_float(r, "other_obj_max_disp_mm") for r in rows], dtype=np.float64)
    else:
        other_disp = np.full_like(t_s, np.nan)

    clamped_strs = [str(r.get("clamped", "")) for r in rows]
    sing_mask = np.array(["SINGULARITY_DAMPED" in c for c in clamped_strs], dtype=bool)
    ws_mask = np.array(["WORKSPACE_CLAMP" in c for c in clamped_strs], dtype=bool)
    rg2_mask = np.array(["RG2_RATE_CLAMP" in c for c in clamped_strs], dtype=bool)

    # Detect contact, gripper-close start, and true lift start markers
    contact_idx = int(np.argmax(force_n >= 1.5)) if np.any(force_n >= 1.5) else -1
    lift_hits = np.where((lift_mm >= 2.0) & (tcp_lift_mm >= 1.0))[0]
    if len(lift_hits) == 0:
        lift_hits = np.where(lift_mm >= 2.0)[0]
    lift_start_idx = int(lift_hits[0]) if len(lift_hits) > 0 else -1

    if rows and "grasp_stage" in rows[0]:
        gs_hits = [i for i, r in enumerate(rows) if r.get("grasp_stage") == "GRASP_SECURED"]
        secured_idx = gs_hits[0] if gs_hits else lift_start_idx
    else:
        secured_idx = lift_start_idx

    # Pre-close: while gripper fingers have NOT yet visibly started closing (+0.03 rad over start)
    close_base = float(rg2_act[0]) if len(rg2_act) else 0.0
    close_hits = np.where(rg2_act > close_base + 0.03)[0]
    pre_close_end = int(close_hits[0]) if len(close_hits) > 0 else len(rows)
    pre_grasp_end = lift_start_idx if lift_start_idx > 0 else len(rows)

    def _max_slice(arr: np.ndarray, end: int) -> float:
        return float(np.max(arr[:end])) if end > 0 and len(arr) > 0 else 0.0

    # Strict DESCEND (while gripper still open) vs full pre-lift push (open + closing)
    desc_push_mm = _max_slice(obj_disp_xy, pre_close_end)
    desc_peak_f = _max_slice(force_n, pre_close_end)
    desc_tilt = _max_slice(obj_tilt, pre_close_end)

    pre_lift_push_mm = _max_slice(obj_disp_xy, pre_grasp_end)
    pre_lift_peak_f = _max_slice(force_n, pre_grasp_end)
    pre_lift_tilt = _max_slice(obj_tilt, pre_grasp_end)

    # Other-object displacement summary
    other_max_mm = float(np.nanmax(other_disp)) if np.any(np.isfinite(other_disp)) else None
    has_other_col = other_max_mm is not None

    # Exact 3D camera-mount torso angle from full joint state q(s=0) when logged (j1..j6_deg)
    cam_mount_torso_deg: float | None = None
    cam_unified_score: float | None = None
    if rows and all(f"j{k}_deg" in rows[0] for k in range(1, 7)):
        try:
            urdf_path = Path(__file__).resolve().parents[1] / "assets" / "m0609_rg2_d435i.urdf"
            if urdf_path.exists():
                from data_gen.clean_6dof_teacher import camera_mount_metrics
                from sim.kinematics import M0609Kinematics
                kin = M0609Kinematics(str(urdf_path), tcp_z_offset_m=0.21043, end_link="link_6")
                q0 = np.array([math.radians(_safe_float(rows[0], f"j{k}_deg")) for k in range(1, 7)], dtype=np.float64)
                T_tcp0 = kin.fk_tcp(q0)
                R_l6_0 = T_tcp0[:3, :3]
                p_l6_0 = T_tcp0[:3, 3] - R_l6_0[:, 2] * 0.21043
                u_sc, _cz, t_deg = camera_mount_metrics(p_l6_0, R_l6_0)
                cam_mount_torso_deg = round(float(t_deg), 1)
                cam_unified_score = round(float(u_sc), 3)
        except Exception:
            pass

    # Clean lift = LIFT_SUCCEEDED + no pre-close push > 3 mm + no pre-close force > 6 N + no neighbor bump > 12 mm
    is_lift = res.get("outcome") == "LIFT_SUCCEEDED"
    clean_desc = (desc_push_mm <= 3.0) and (desc_peak_f <= 6.0)
    clean_pre_lift = (pre_lift_push_mm <= 3.0) and (pre_lift_peak_f <= 6.0)
    clean_other = True if other_max_mm is None else (other_max_mm <= 12.0)

    # Post-lift follow error peak
    max_follow_after = float(np.max(follow_err_mm[secured_idx:])) if secured_idx >= 0 and secured_idx < len(follow_err_mm) else 0.0

    series = {
        "steps": steps,
        "t_s": t_s,
        "lift_mm": lift_mm,
        "tcp_lift_mm": tcp_lift_mm,
        "follow_err_mm": follow_err_mm,
        "obj_disp_xy": obj_disp_xy,
        "other_disp": other_disp,
        "obj_tilt": obj_tilt,
        "obj_tcp_xy": obj_tcp_xy,
        "force_n": force_n,
        "rg2_act": rg2_act,
        "rg2_cmd": rg2_cmd,
        "squeeze": squeeze,
        "act_dx": act_dx,
        "act_dy": act_dy,
        "act_dz": act_dz,
        "manip": manip,
        "j1_deg": j1_deg,
        "sing_mask": sing_mask,
        "ws_mask": ws_mask,
        "rg2_mask": rg2_mask,
        "contact_idx": np.array([contact_idx]),
        "secured_idx": np.array([secured_idx]),
        "pre_close_end": np.array([pre_close_end]),
    }

    metrics = {
        "desc_push_mm": round(desc_push_mm, 2),
        "desc_peak_force_n": round(desc_peak_f, 2),
        "desc_tilt_deg": round(desc_tilt, 2),
        "pre_lift_push_mm": round(pre_lift_push_mm, 2),
        "pre_lift_peak_force_n": round(pre_lift_peak_f, 2),
        "pre_lift_tilt_deg": round(pre_lift_tilt, 2),
        "max_lift_mm": round(float(np.max(lift_mm)) if len(lift_mm) else 0.0, 2),
        "end_lift_mm": round(float(lift_mm[-1]) if len(lift_mm) else 0.0, 2),
        "max_tilt_deg": round(float(np.max(obj_tilt)) if len(obj_tilt) else 0.0, 2),
        "end_tilt_deg": round(float(obj_tilt[-1]) if len(obj_tilt) else 0.0, 2),
        "max_follow_err_after_grasp_mm": round(max_follow_after, 2),
        "peak_force_n": round(float(np.max(force_n)) if len(force_n) else 0.0, 2),
        "other_obj_max_disp_mm": None if other_max_mm is None else round(other_max_mm, 2),
        "has_other_obj_disp": has_other_col,
        "j1_min_deg": round(float(np.min(j1_deg)) if len(j1_deg) else 0.0, 1),
        "j1_max_deg": round(float(np.max(j1_deg)) if len(j1_deg) else 0.0, 1),
        "singularity_damped_ticks": int(np.sum(sing_mask)),
        "workspace_clamp_ticks": int(np.sum(ws_mask)),
        "rg2_rate_clamp_ticks": int(np.sum(rg2_mask)),
        "contact_step": contact_idx,
        "secured_step": secured_idx,
        "pre_close_end_step": pre_close_end,
        "clean_descend": bool(clean_desc),
        "clean_lift_strict": bool(is_lift and clean_pre_lift and clean_other),
        "clean_lift_descend": bool(is_lift and clean_desc and clean_other),
        "pushed_over_3mm": bool(pre_lift_push_mm > 3.0),
        "cam_mount_torso_deg": cam_mount_torso_deg,
        "cam_unified_score": cam_unified_score,
    }
    return series, metrics


def _shade_mask(ax: plt.Axes, x: np.ndarray, mask: np.ndarray, color: str, alpha: float, label: str) -> None:
    if not np.any(mask):
        return
    in_seg = False
    start = 0
    labeled = False
    for i, val in enumerate(mask):
        if val and not in_seg:
            in_seg = True
            start = i
        elif not val and in_seg:
            ax.axvspan(x[start], x[i - 1] + 0.5, color=color, alpha=alpha, lw=0, label=None if labeled else label)
            labeled = True
            in_seg = False
    if in_seg:
        ax.axvspan(x[start], x[-1] + 0.5, color=color, alpha=alpha, lw=0, label=None if labeled else label)


def _plot_episode(
    out_png: Path,
    title: str,
    series: dict[str, np.ndarray],
    metrics: dict[str, Any],
) -> None:
    x = series["steps"]
    if len(x) == 0:
        return
    contact_idx = int(series["contact_idx"][0])
    secured_idx = int(series["secured_idx"][0])
    pre_close_end = int(series["pre_close_end"][0])

    fig, axes = plt.subplots(5, 1, figsize=(11.5, 10.5), sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, color="#334155", linewidth=0.6, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        if contact_idx >= 0:
            ax.axvline(contact_idx, color="#fbbf24", linestyle=":", linewidth=1.1, alpha=0.85)
        if pre_close_end < len(x):
            ax.axvline(pre_close_end, color="#f472b6", linestyle="-.", linewidth=1.0, alpha=0.75)
        if secured_idx >= 0:
            ax.axvline(secured_idx, color="#34d399", linestyle="--", linewidth=1.2, alpha=0.9)

    # Panel 1: Lift & follow error
    ax = axes[0]
    ax.plot(x, series["lift_mm"], color="#34d399", lw=1.8, label="물체 상승량 (obj_lift_mm)")
    ax.plot(x, series["tcp_lift_mm"], color="#38bdf8", lw=1.3, linestyle="--", label="그리퍼 상승량 (tcp_lift_mm)")
    ax.plot(x, series["follow_err_mm"], color="#fb923c", lw=1.1, alpha=0.85, label="추종 오차 |물체-그리퍼|")
    ax.axhline(70.0, color="#34d399", ls=":", lw=1.0, alpha=0.7, label="성공 기준 >= 70 mm")
    ax.axhline(35.0, color="#fb923c", ls=":", lw=0.9, alpha=0.65, label="추종 허용 <= 35 mm")
    ax.set_ylabel("높이 (mm)", color="#e2e8f0", fontsize=9)
    ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", ncol=5, fontsize=7.6, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")

    # Panel 2: Object push displacement & tilt
    ax = axes[1]
    ax.plot(x, series["obj_disp_xy"], color="#f87171", lw=1.8, label=f"물체 수평 밀림 (리프트 전 {metrics['pre_lift_push_mm']:.1f} mm)")
    if np.any(np.isfinite(series["other_disp"])):
        ax.plot(x, series["other_disp"], color="#e879f9", lw=1.2, label="주변 물체 최대 이동")
    ax.axhline(3.0, color="#f87171", ls=":", lw=1.0, alpha=0.8, label="수집 무밀림 기준 <= 3 mm")
    ax2 = ax.twinx()
    ax2.plot(x, series["obj_tilt"], color="#fbbf24", lw=1.4, ls="--", label=f"물체 기울어짐 (최대 {metrics['max_tilt_deg']:.1f}°)")
    ax2.axhline(30.0, color="#fbbf24", ls=":", lw=0.9, alpha=0.65)
    ax2.tick_params(colors="#fde68a", labelsize=8)
    ax2.set_ylabel("기울기 (°)", color="#fde68a", fontsize=9)
    ax2.spines["right"].set_color("#475569")
    ax.set_ylabel("밀림 (mm)", color="#e2e8f0", fontsize=9)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=4, fontsize=7.6, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")

    # Panel 3: External force
    ax = axes[2]
    ax.plot(x, series["force_n"], color="#a78bfa", lw=1.7, label=f"외력 크기 (최대 {metrics['peak_force_n']:.1f} N)")
    ax.axhline(6.0, color="#fbbf24", ls=":", lw=1.0, alpha=0.8, label="수집 하강 컷 6 N")
    ax.axhline(50.0, color="#f97316", ls="--", lw=1.0, alpha=0.8, label="통과 피크 한도 50 N")
    ax.axhline(55.0, color="#ef4444", ls="-", lw=1.0, alpha=0.75, label="안전 정지 55 N")
    ax.set_ylabel("외력 (N)", color="#e2e8f0", fontsize=9)
    ax.legend(loc="upper left", ncol=4, fontsize=7.6, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")

    # Panel 4: Gripper RG2
    ax = axes[3]
    ax.plot(x, series["rg2_act"], color="#38bdf8", lw=1.7, label="그리퍼 실제 각도 (rg2_actual)")
    ax.plot(x, series["rg2_cmd"], color="#f472b6", lw=1.3, ls="--", label="그리퍼 명령 각도 (rg2_cmd)")
    ax.plot(x, series["squeeze"], color="#34d399", lw=1.1, label="압착 차이 (명령-실제)")
    ax.set_ylabel("그리퍼 (rad)", color="#e2e8f0", fontsize=9)
    ax.legend(loc="upper left", ncol=3, fontsize=7.6, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")

    # Panel 5: Policy delta action & safety clamp flags
    ax = axes[4]
    _shade_mask(ax, x, series["sing_mask"], "#fbbf24", 0.14, f"특이점 감쇠 ({metrics['singularity_damped_ticks']}틱)")
    _shade_mask(ax, x, series["ws_mask"], "#ef4444", 0.25, f"작업공간 클램프 ({metrics['workspace_clamp_ticks']}틱)")
    _shade_mask(ax, x, series["rg2_mask"], "#38bdf8", 0.16, f"그리퍼 속도 제한 ({metrics['rg2_rate_clamp_ticks']}틱)")
    ax.plot(x, series["act_dx"], color="#f87171", lw=1.2, label="로컬 이동 X (mm)")
    ax.plot(x, series["act_dy"], color="#34d399", lw=1.2, label="로컬 이동 Y (mm)")
    ax.plot(x, series["act_dz"], color="#60a5fa", lw=1.5, label="로컬 진입 Z (mm)")
    ax.set_ylabel("정책 ΔTCP (mm)", color="#e2e8f0", fontsize=9)
    ax.set_xlabel("진행 스텝 (10 Hz, 10틱 = 1초)  |  노란 점선: 첫 접촉(>=1.5N)  ·  분홍 쇄선: 그리퍼 닫힘 시작  ·  초록 파선: 리프트 시작(물체>=2mm)", color="#cbd5e1", fontsize=8.4)
    ax.legend(loc="upper left", ncol=6, fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")

    fig.tight_layout(rect=[0, 0, 1, 0.99])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def _rel(target: Path, base: Path) -> str:
    return os.path.relpath(target, start=base).replace(os.sep, "/")


def _render_html(run_root: Path, records: list[dict[str, Any]]) -> str:
    total = len(records)
    raw_lift = sum(1 for r in records if r["outcome"] == "LIFT_SUCCEEDED")
    clean_desc = sum(1 for r in records if r["metrics"]["clean_lift_descend"])
    clean_strict = sum(1 for r in records if r["metrics"]["clean_lift_strict"])
    pushed = sum(1 for r in records if r["outcome"] == "LIFT_SUCCEEDED" and r["metrics"]["pushed_over_3mm"])
    fex = sum(1 for r in records if r["outcome"] == "FORCE_EXCEEDED")

    models = sorted({r["model"] for r in records})
    scenes = sorted({r["scene"] for r in records})
    objs = sorted({r["object"] for r in records})
    outcomes = sorted({r["outcome"] for r in records})

    def _chips(items: list[str], attr: str, prefix: str = "") -> str:
        return "".join(
            f'<button type="button" data-group="{attr}" data-val="{html.escape(it)}">{html.escape(prefix + it)}</button>'
            for it in items
        )

    rows_html = []
    cards_html = []
    for i, r in enumerate(records):
        m = r["metrics"]
        out_cls = "ok" if r["outcome"] == "LIFT_SUCCEEDED" else ("warn" if r["outcome"] == "MAX_STEPS" else "bad")
        push_badge = (
            '<span class="badge warn">밀림 통과</span>'
            if (r["outcome"] == "LIFT_SUCCEEDED" and m["pushed_over_3mm"])
            else ('<span class="badge ok">깔끔</span>' if m["clean_lift_strict"] else "")
        )
        other_txt = "—" if m["other_obj_max_disp_mm"] is None else f"{m['other_obj_max_disp_mm']:.1f} mm"
        card_id = f"ep-card-{i}"
        # True 3D camera-torso check requires link_6->cam mount vector from full q (j1..j6).
        # Do NOT approximate with `tilt < 25 & cam_up_z < 0`, which falsely flags near-vertical
        # overhead views (e.g. EP2 banana) where image-UP lies almost flat in the XY plane.
        has_full_q = "cam_mount_torso_deg" in m and m["cam_mount_torso_deg"] is not None
        if has_full_q:
            is_cam_inv = float(m["cam_mount_torso_deg"]) > 110.0 or (
                float(r.get("tilt_deg", 0.0)) >= 25.0 and float(r.get("cam_up_z", 1.0)) < 0.0
            )
            cam_sub_txt = f"카메라↔바깥각도={m['cam_mount_torso_deg']:.0f}° · cam_up_z={r.get('cam_up_z',0):+.3f}"
        else:
            # Legacy CSV without j2..j6: only flag clear horizon inversion on oblique/side grasps
            is_cam_inv = float(r.get("tilt_deg", 0.0)) >= 25.0 and float(r.get("cam_up_z", 1.0)) < 0.0
            cam_sub_txt = f"cam_up_z={r.get('cam_up_z',0):+.3f} (몸통각도 미기록)"
        rows_html.append(
            f'<tr data-model="{html.escape(r["model"])}" data-scene="{html.escape(r["scene"])}" '
            f'data-obj="{html.escape(r["object"])}" data-outcome="{html.escape(r["outcome"])}" '
            f'data-pushed="{1 if m["pushed_over_3mm"] else 0}" data-caminv="{1 if is_cam_inv else 0}" onclick="jumpCard(\'{card_id}\')">'
            f'<td><code>{html.escape(r["model"])}</code></td>'
            f'<td><code>{html.escape(r["scene"])}</code></td>'
            f'<td>EP{r["ep"]} <strong>{html.escape(r["object"])}</strong> <span class="muted">{r["tilt_deg"]:.1f}°</span></td>'
            f'<td><span class="badge {out_cls}">{html.escape(r["outcome"])}</span> {push_badge}</td>'
            f'<td>{m["desc_push_mm"]:.1f} / <strong>{m["pre_lift_push_mm"]:.1f}</strong></td>'
            f'<td>{m["desc_peak_force_n"]:.1f} / {m["pre_lift_peak_force_n"]:.1f}</td>'
            f'<td>{m["peak_force_n"]:.1f}</td>'
            f'<td>{m["max_lift_mm"]:.1f} → {m["end_lift_mm"]:.1f}</td>'
            f'<td>{m["max_tilt_deg"]:.1f}° → {m["end_tilt_deg"]:.1f}°</td>'
            f'<td>{other_txt}</td>'
            f'<td>{m["singularity_damped_ticks"]} / {m["workspace_clamp_ticks"]}</td>'
            f'<td>{r["steps"]}</td>'
            f'</tr>'
        )

        gif_html = (
            f'<figure class="gif-hero"><img src="{html.escape(r["gif_rel"])}" alt="실행 GIF"/>'
            f'<figcaption>전체 실행 영상 GIF (왼쪽: 손목 카메라 시점 · 오른쪽: 전체 씬 시점)</figcaption></figure>'
            if r.get("gif_rel") else ""
        )
        cam_note = (
            '<span class="badge bad">카메라 몸통방향</span>'
            if is_cam_inv
            else ""
        )
        plot_html = (
            f'<div class="plot-box"><img src="{html.escape(r["plot_rel"])}" alt="5단 시계열 그래프"/></div>'
            if r.get("plot_rel") else ""
        )
        raw_links = []
        if r.get("csv_rel"):
            raw_links.append(f'<a href="{html.escape(r["csv_rel"])}">CSV 전체 원본 로그</a>')
        if r.get("diag_rel"):
            raw_links.append(f'<a href="{html.escape(r["diag_rel"])}">상세 지표 JSON (diagnostics.json)</a>')
        if r.get("summary_rel"):
            raw_links.append(f'<a href="{html.escape(r["summary_rel"])}">요약 JSON (summary.json)</a>')

        cards_html.append(
            f'<article class="ep-card" id="{card_id}" '
            f'data-model="{html.escape(r["model"])}" data-scene="{html.escape(r["scene"])}" '
            f'data-obj="{html.escape(r["object"])}" data-outcome="{html.escape(r["outcome"])}" '
            f'data-pushed="{1 if m["pushed_over_3mm"] else 0}" data-caminv="{1 if is_cam_inv else 0}">'
            f'<div class="ep-head">'
            f'<div><h3><code>{html.escape(r["model"])}</code> / <code>{html.escape(r["scene"])}</code> / EP{r["ep"]} {html.escape(r["object"])} (접근 기울기 {r["tilt_deg"]:.1f}°)</h3>'
            f'<div class="sub">베이스 관절 J1 {m["j1_min_deg"]:.1f}°~{m["j1_max_deg"]:.1f}° · 후보 출처={html.escape(str(r.get("cone_src","")))} · {cam_sub_txt} · 총 {r["steps"]}스텝({r["steps"]/10:.1f}초) · 추론 평균 {r.get("infer_ms_mean",0):.2f} ms</div></div>'
            f'<div><span class="badge {out_cls}">{html.escape(r["outcome"])}</span> {push_badge} {cam_note}</div>'
            f'</div>'
            f'<div class="metrics-strip">'
            f'<span>하강 중 밀림(닫기 전) <b>{m["desc_push_mm"]:.2f} mm</b></span>'
            f'<span>리프트 전 총 밀림 <b>{m["pre_lift_push_mm"]:.2f} mm</b></span>'
            f'<span>리프트 전 최대 외력 <b>{m["pre_lift_peak_force_n"]:.2f} N</b></span>'
            f'<span>전체 피크 외력 <b>{m["peak_force_n"]:.2f} N</b></span>'
            f'<span>물체 상승(최대→종료) <b>{m["max_lift_mm"]:.1f} → {m["end_lift_mm"]:.1f} mm</b></span>'
            f'<span>물체 기울어짐(최대→종료) <b>{m["max_tilt_deg"]:.1f}° → {m["end_tilt_deg"]:.1f}°</b></span>'
            f'<span>주변 물체 이동 <b>{other_txt}</b></span>'
            f'<span>특이점 감쇠 <b>{m["singularity_damped_ticks"]}틱</b></span>'
            f'<span>작업공간 클램프 <b>{m["workspace_clamp_ticks"]}틱</b></span>'
            f'</div>'
            f'{gif_html}'
            f'{plot_html}'
            f'<div class="links">{" · ".join(raw_links)}</div>'
            f'</article>'
        )

    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Eval Telemetry Dashboard — {html.escape(run_root.name)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --card2:#162033; --line:#334155; --txt:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; --bad:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans KR",sans-serif; background:var(--bg); color:var(--txt); line-height:1.45; }}
  .wrap {{ max-width:1380px; margin:0 auto; padding:24px 18px 64px; }}
  h1 {{ margin:0 0 6px; font-size:1.5rem; }}
  h2 {{ margin:24px 0 10px; font-size:1.12rem; border-left:4px solid var(--accent); padding-left:10px; }}
  .meta {{ color:var(--muted); font-size:0.88rem; margin-bottom:16px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .l {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .v {{ font-size:1.35rem; font-weight:700; margin-top:3px; }}
  .kpi .s {{ font-size:0.76rem; color:var(--muted); margin-top:2px; }}
  .filters {{ background:var(--card2); border:1px solid var(--line); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:8px; margin-bottom:16px; }}
  .frow {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .flbl {{ width:72px; font-size:0.78rem; color:var(--muted); font-weight:600; }}
  button {{ background:var(--card); color:var(--txt); border:1px solid var(--line); border-radius:999px; padding:4px 10px; font-size:0.8rem; cursor:pointer; user-select:none; }}
  button.active {{ background:var(--accent); color:#0b1120; border-color:var(--accent); font-weight:700; }}
  button.exclude {{ background:rgba(248,113,113,0.22); color:#fecaca; border-color:#f87171; font-weight:700; text-decoration:line-through; }}
  button.mode-btn.exclude-mode {{ background:#f87171; color:#0b1120; border-color:#f87171; font-weight:700; }}
  .fhead {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; padding-bottom:6px; margin-bottom:2px; border-bottom:1px dashed var(--line); font-size:0.78rem; color:var(--muted); }}
  .fhead-left {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .fcount {{ color:#e2e8f0; font-weight:700; }}
  .tbl-wrap {{ overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.81rem; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
  th {{ background:#0b1324; color:#cbd5e1; position:sticky; top:0; }}
  tbody tr {{ cursor:pointer; }}
  tbody tr:hover {{ background:#26354d; }}
  .badge {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:0.72rem; font-weight:700; }}
  .badge.ok {{ background:rgba(52,211,153,0.18); color:var(--ok); border:1px solid rgba(52,211,153,0.4); }}
  .badge.warn {{ background:rgba(251,191,36,0.18); color:var(--warn); border:1px solid rgba(251,191,36,0.4); }}
  .badge.bad {{ background:rgba(248,113,113,0.18); color:var(--bad); border:1px solid rgba(248,113,113,0.4); }}
  .muted {{ color:var(--muted); font-size:0.75rem; }}
  code {{ background:#0b1324; color:#7dd3fc; padding:1px 4px; border-radius:4px; font-size:0.85em; }}
  .ep-card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin:14px 0; scroll-margin-top:16px; transition:box-shadow 0.25s, border-color 0.25s; }}
  .ep-card.jump-highlight {{ border-color:var(--accent); box-shadow:0 0 0 3px rgba(56,189,248,0.45); }}
  .ep-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; margin-bottom:8px; }}
  .ep-head h3 {{ margin:0; font-size:1rem; }}
  .ep-head .sub {{ font-size:0.78rem; color:var(--muted); margin-top:2px; }}
  .metrics-strip {{ display:flex; flex-wrap:wrap; gap:10px; font-size:0.78rem; background:var(--card2); border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin-bottom:10px; color:#cbd5e1; }}
  .metrics-strip b {{ color:#f8fafc; }}
  .gif-hero {{ margin:0 0 12px; background:#0b1324; border:1px solid var(--line); border-radius:10px; overflow:hidden; max-width:1100px; margin-left:auto; margin-right:auto; }}
  .gif-hero img {{ display:block; width:100%; height:auto; image-rendering:auto; }}
  .gif-hero figcaption {{ font-size:0.78rem; color:var(--muted); padding:6px 10px; text-align:center; }}
  .glossary {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--accent); border-radius:10px; padding:12px 16px; margin-bottom:16px; font-size:0.82rem; color:#cbd5e1; }}
  .glossary summary {{ cursor:pointer; font-weight:700; color:#f8fafc; font-size:0.9rem; }}
  .glossary ul {{ margin:8px 0 0; padding-left:18px; display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:4px 18px; }}
  .glossary b {{ color:#f8fafc; }}
  .plot-box img {{ display:block; width:100%; height:auto; max-width:1180px; margin:0 auto; border:1px solid var(--line); border-radius:8px; background:#0f172a; }}
  .links {{ margin-top:8px; font-size:0.8rem; color:var(--muted); }}
  .links a {{ color:#7dd3fc; text-decoration:none; }}
  .links a:hover {{ text-decoration:underline; }}
  .hidden {{ display:none !important; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>폐루프 평가 상세 대시보드 — <code>{html.escape(run_root.name)}</code></h1>
  <div class="meta">원본 경로: <code>{html.escape(run_root.name)}/</code> · 각 행을 클릭하면 해당 에피소드의 GIF·스냅샷·5단 시계열 그래프·원본 CSV로 이동합니다.</div>

  <section class="kpis">
    <div class="kpi"><div class="l">전체 에피소드</div><div class="v">{total}</div><div class="s">FORCE_EXCEEDED {fex}건</div></div>
    <div class="kpi"><div class="l">기존 LIFT_SUCCEEDED</div><div class="v">{raw_lift}/{total} ({100*raw_lift/max(1,total):.1f}%)</div><div class="s">lift≥70mm · follow≤35mm · tilt≤30°</div></div>
    <div class="kpi"><div class="l">하강 무밀림 성공 (DESC ≤ 3mm)</div><div class="v">{clean_desc}/{total} ({100*clean_desc/max(1,total):.1f}%)</div><div class="s">그리퍼 닫기 전 밀림≤3mm·외력≤6N</div></div>
    <div class="kpi"><div class="l">리프트 전 무밀림 (엄격 ≤ 3mm)</div><div class="v">{clean_strict}/{total} ({100*clean_strict/max(1,total):.1f}%)</div><div class="s">밀림 통과 의심 {pushed}건</div></div>
  </section>

  <div class="filters">
    <div class="fhead">
      <div class="fhead-left">
        <button type="button" id="clickModeBtn" class="mode-btn">클릭 모드: 포함</button>
        <span>클릭 = 토글(다시 누르면 해제) · 우클릭 또는 Shift+클릭 = 제외 토글 · 복수 선택 가능</span>
      </div>
      <div class="fhead-left">
        <span class="fcount" id="matchCount">표시 중: {total} / {total}</span>
        <button type="button" id="resetFiltersBtn">필터 초기화</button>
      </div>
    </div>
    <div class="frow"><span class="flbl">모델</span>{_chips(models, "model")}</div>
    <div class="frow"><span class="flbl">씬</span>{_chips(scenes, "scene")}</div>
    <div class="frow"><span class="flbl">객체</span>{_chips(objs, "obj")}</div>
    <div class="frow"><span class="flbl">결과</span>{_chips(outcomes, "outcome")}</div>
    <div class="frow"><span class="flbl">특이조건</span><button type="button" data-group="flag" data-val="pushed">리프트 전 밀림 &gt; 3 mm</button><button type="button" data-group="flag" data-val="caminv">카메라 몸통방향 (3D 각도&gt;110° / 측면 cam_up_z&lt;0)</button></div>
  </div>

  <details class="glossary" open>
    <summary>지표 · 그래프 한국어 설명 (클릭해서 접기/펼치기)</summary>
    <ul>
      <li><b>하강 중 밀림 (닫기 전)</b>: 그리퍼 손가락이 아직 벌어진 상태에서 물체가 수평으로 밀린 최대 거리. 수집기는 <code>3 mm</code> 초과 시 탈락(REJECT)시킵니다.</li>
      <li><b>리프트 전 총 밀림</b>: 접촉 시작부터 물체가 실제로 <code>2 mm</code> 이상 들리기 직전까지의 총 수평 이동(그리퍼가 닫히며 가운데로 정렬되는 이동 포함).</li>
      <li><b>추종 오차 |물체-그리퍼|</b>: 그리퍼가 올라간 높이만큼 물체가 함께 따라 올라왔는지(<code>35 mm</code> 이내여야 통과, 크면 미끄러짐).</li>
      <li><b>물체 기울어짐</b>: 시작 자세 대비 물체 상단 축이 기울어진 각도(<code>30°</code> 초과 시 전도/미끄러짐).</li>
      <li><b>카메라 위쪽 정렬 (cam_up_z) / 몸통각도</b>: <code>cam_up_z</code>는 화면 위쪽이 월드 <code>+Z</code>를 향하는 성분이라 측면 파지에서는 음수면 뒤집힌 상태지만, 수직에 가까울 때는 평면상 벡터라 <code>0</code> 근처에서 흔들립니다. 신규 로그(<code>j1..j6</code> 포함)부터는 <code>link_6→카메라</code> 벡터와 로봇 바깥 방향 사이의 <b>실제 3D 각도</b>로 판정합니다.</li>
      <li><b>특이점 감쇠 / 작업공간 클램프 / 그리퍼 속도 제한</b>: 안전 래퍼가 팔의 특이점(<code>j5≈0°</code>)에서 감속하거나, 허용 좌표/그리퍼 최대 속도로 명령을 제한한 틱(0.1초) 수.</li>
      <li><b>그래프 5단 구성</b>: ① 물체·그리퍼 상승량과 추종 오차 ② 수평 밀림(mm)과 기울기(°) ③ 외력(N, 수집 <code>6N</code> / 통과 <code>50N</code> / 안전정지 <code>55N</code>) ④ 그리퍼 실제/명령 각도와 압착 차이 ⑤ 정책 ΔTCP 이동량과 안전 개입 음영.</li>
      <li><b>그래프 세로선</b>: 노란 점선 = 첫 접촉(<code>≥1.5 N</code>), 분홍 쇄선 = 그리퍼 닫힘 시작, 초록 파선 = 물체 리프트 시작(<code>≥2 mm</code>).</li>
    </ul>
  </details>

  <h2>1. 전체 에피소드 상세 지표 표 (행 클릭 → 아래 큰 GIF · 그래프 이동)</h2>
  <div class="tbl-wrap">
    <table>
      <thead><tr>
        <th>모델</th><th>씬</th><th>에피소드 / 객체</th><th>판정</th>
        <th>밀림(하강/리프트전 mm)</th><th>외력(하강/리프트전 N)</th><th>피크 외력(N)</th>
        <th>상승량(최대→종료 mm)</th><th>기울기(최대→종료)</th><th>주변 물체 이동</th>
        <th>특이점감쇠/WS클램프(틱)</th><th>스텝(0.1초)</th>
      </tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>

  <h2>2. 에피소드별 큰 GIF · 5단 시계열 그래프 (한국어 설명 포함)</h2>
  <div id="cardsWrap">{"".join(cards_html)}</div>
</div>
<script>
(function(){{
  const groups = ['model', 'scene', 'obj', 'outcome', 'flag'];
  const inc = {{}};
  const exc = {{}};
  groups.forEach(g => {{ inc[g] = new Set(); exc[g] = new Set(); }});
  let defaultExclude = false;

  const modeBtn = document.getElementById('clickModeBtn');
  const resetBtn = document.getElementById('resetFiltersBtn');
  const countEl = document.getElementById('matchCount');
  const chipBtns = document.querySelectorAll('.filters button[data-group]');
  const totalCount = document.querySelectorAll('.ep-card').length;

  modeBtn.addEventListener('click', () => {{
    defaultExclude = !defaultExclude;
    modeBtn.textContent = defaultExclude ? '클릭 모드: 제외' : '클릭 모드: 포함';
    modeBtn.classList.toggle('exclude-mode', defaultExclude);
  }});

  resetBtn.addEventListener('click', () => {{
    groups.forEach(g => {{ inc[g].clear(); exc[g].clear(); }});
    chipBtns.forEach(b => b.classList.remove('active', 'exclude'));
    applyFilters();
  }});

  function toggleChip(btn, wantExclude) {{
    const g = btn.dataset.group;
    const v = btn.dataset.val;
    if (wantExclude) {{
      if (exc[g].has(v)) {{
        exc[g].delete(v);
        btn.classList.remove('exclude');
      }} else {{
        inc[g].delete(v);
        exc[g].add(v);
        btn.classList.remove('active');
        btn.classList.add('exclude');
      }}
    }} else {{
      if (inc[g].has(v)) {{
        inc[g].delete(v);
        btn.classList.remove('active');
      }} else {{
        exc[g].delete(v);
        inc[g].add(v);
        btn.classList.remove('exclude');
        btn.classList.add('active');
      }}
    }}
    applyFilters();
  }}

  chipBtns.forEach(btn => {{
    btn.addEventListener('click', (e) => {{
      toggleChip(btn, e.shiftKey ? true : defaultExclude);
    }});
    btn.addEventListener('contextmenu', (e) => {{
      e.preventDefault();
      toggleChip(btn, true);
    }});
  }});

  function matchGroup(g, val) {{
    if (inc[g].size > 0 && !inc[g].has(val)) return false;
    if (exc[g].has(val)) return false;
    return true;
  }}

  function matchFlags(el) {{
    for (const f of inc.flag) {{
      if (el.dataset[f] !== '1') return false;
    }}
    for (const f of exc.flag) {{
      if (el.dataset[f] === '1') return false;
    }}
    return true;
  }}

  function applyFilters() {{
    let shown = 0;
    document.querySelectorAll('tbody tr, .ep-card').forEach(el => {{
      const ok =
        matchGroup('model', el.dataset.model) &&
        matchGroup('scene', el.dataset.scene) &&
        matchGroup('obj', el.dataset.obj) &&
        matchGroup('outcome', el.dataset.outcome) &&
        matchFlags(el);
      el.classList.toggle('hidden', !ok);
      if (ok && el.classList.contains('ep-card')) shown += 1;
    }});
    countEl.textContent = `표시 중: ${{shown}} / ${{totalCount}}`;
  }}

  window.jumpCard = function(id) {{
    const el = document.getElementById(id);
    if (!el || el.classList.contains('hidden')) return;
    document.querySelectorAll('.ep-card.jump-highlight').forEach(c => c.classList.remove('jump-highlight'));
    el.classList.add('jump-highlight');
    const doScroll = () => {{
      const y = el.getBoundingClientRect().top + window.scrollY - 16;
      window.scrollTo({{ top: Math.max(0, y), behavior: 'smooth' }});
    }};
    doScroll();
    setTimeout(doScroll, 180);
    setTimeout(() => el.classList.remove('jump-highlight'), 2200);
  }};
}})();
</script>
</body>
</html>
"""


def build_report(run_root: Path, render_plots: bool = True) -> Path:
    run_root = run_root.resolve()
    summary_files = sorted(run_root.rglob("summary.json"))
    if not summary_files:
        raise FileNotFoundError(f"No summary.json found under {run_root}")

    records: list[dict[str, Any]] = []
    for sp in summary_files:
        eval_dir = sp.parent
        rel_parts = eval_dir.relative_to(run_root).parts
        if len(rel_parts) >= 2:
            model, scene = rel_parts[0], "/".join(rel_parts[1:])
        elif len(rel_parts) == 1:
            model, scene = run_root.name, rel_parts[0]
        else:
            model, scene = run_root.name, "eval"

        summary = json.loads(sp.read_text(encoding="utf-8"))
        diag_list: list[dict[str, Any]] = []
        for res in summary.get("results", []):
            ep = res["ep"]
            obj = res["object"]
            gif_name = res.get("gif", "")
            tag = Path(gif_name).stem if gif_name else f"ep{ep}_{obj}_tilt{int(round(res.get('tilt_deg', 0)))}"
            csv_path = eval_dir / f"{tag}_traj.csv"
            if not csv_path.exists():
                hits = sorted(eval_dir.glob(f"ep{ep}_{obj}_*_traj.csv"))
                csv_path = hits[0] if hits else csv_path
            if not csv_path.exists():
                continue

            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            series, metrics = _compute_series_and_metrics(res, rows)

            plot_path = eval_dir / "plots" / f"{tag}_telemetry.png"
            if render_plots:
                title = (
                    f"{model} / {scene} / EP{ep} {obj} (접근 기울기 {res.get('tilt_deg',0):.1f}°)  —  "
                    f"{res.get('outcome')}  |  리프트 전 밀림={metrics['pre_lift_push_mm']:.1f} mm  |  "
                    f"최대 외력={metrics['peak_force_n']:.1f} N"
                )
                _plot_episode(plot_path, title, series, metrics)

            diag_entry = dict(res)
            diag_entry["model"] = model
            diag_entry["scene"] = scene
            diag_entry["metrics"] = metrics
            diag_list.append(diag_entry)

            gif_path = eval_dir / gif_name if gif_name else None
            start_path = eval_dir / "frames" / f"{tag}_start.png"
            end_path = eval_dir / "frames" / f"{tag}_end.png"
            records.append({
                **res,
                "model": model,
                "scene": scene,
                "metrics": metrics,
                "gif_rel": _rel(gif_path, run_root) if (gif_path and gif_path.exists()) else "",
                "start_rel": _rel(start_path, run_root) if start_path.exists() else "",
                "end_rel": _rel(end_path, run_root) if end_path.exists() else "",
                "plot_rel": _rel(plot_path, run_root) if plot_path.exists() else "",
                "csv_rel": _rel(csv_path, run_root),
                "diag_rel": _rel(eval_dir / "diagnostics.json", run_root),
                "summary_rel": _rel(sp, run_root),
            })

        (eval_dir / "diagnostics.json").write_text(
            json.dumps({"eval_dir": str(eval_dir.relative_to(run_root)), "episodes": diag_list}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    out_html = run_root / "report.html"
    out_html.write_text(_render_html(run_root, records), encoding="utf-8")
    return out_html


def main() -> int:
    ap = argparse.ArgumentParser(description="Build per-episode plots, diagnostics.json, and report.html for eval runs.")
    ap.add_argument("--run-root", required=True, help="Directory containing summary.json (or nested */summary.json)")
    ap.add_argument("--no-plots", action="store_true", help="Skip matplotlib PNG generation (diagnostics + HTML only)")
    args = ap.parse_args()
    out_html = build_report(Path(args.run_root), render_plots=not args.no_plots)
    print(f"[OK] report written: {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
