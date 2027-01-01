"""Clean 6-DoF geometric grasp teacher & swept-jaw pre-grasp verifier (harness-only comparison module).

Independent from `cobot2`'s `src/` packages so `upstream/main` stays untouched. Enforces:
  1) Object-geometry-constrained surface sampling (`object_frame`: box major axis, cylinder
     circumference/height, mug circular rim with >= 14 mm bite, flat-object tilt cap).
  2) Dual RG2 180-deg symmetric IK solve at `pre_grasp`, `mid_descend`, and `grasp` — strictly
     keeping only the minimal `|j6 - q_lookout[5]| <= max_j6_abs_deg` canonical branch (zero flips).
  3) Swept open-jaw clearance along the entire `pre_grasp -> grasp` corridor against the support
     surface and neighbor obstacles.
  4) Hard clean-demo gate evaluating `DESCEND` peak force, target pre-grasp slip/tilt, `|j6|`,
     `GRASP_SECURED`, and `LIFT_SUCCEEDED`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from data_gen.grasp_expert_6dof import (
    OBJECT_GEOM_SPECS,
    R_LINK6_TO_RG2,
    _build_grasp_rotmat,
    _point_to_segment_dist,
    _sample_unit_vec_in_cone,
    _world_yaw_delta_rad,
)


@dataclass(frozen=True)
class CleanTeacherConfig:
    mode: str = "hybrid"  # "camera_cone" | "world_z_cone" | "hybrid"
    half_angle_deg: float = 22.0
    num_samples: int = 40
    pre_open_clearance_m: float = 0.032  # total extra opening across both jaws (>=16 mm/side)
    jaw_pad_thickness_m: float = 0.011
    jaw_pad_half_width_m: float = 0.014
    body_back_m: float = 0.095
    body_radius_m: float = 0.042
    floor_gap_m: float = 0.010
    neighbor_margin_m: float = 0.022
    sweep_steps: int = 7
    min_j5_deg: float = 8.0
    max_j6_abs_deg: float = 95.0
    approach_dist_range_m: tuple[float, float] = (0.110, 0.145)
    box_major_span_m: float = 0.016
    cyl_height_span_m: float = 0.014
    mug_rim_azimuth_span_deg: float = 30.0
    closing_yaw_jitter_deg: float = 10.0
    ik_pos_tol_m: float = 0.003
    ik_rot_tol_rad: float = 0.035


@dataclass(frozen=True)
class CleanGraspPlan:
    label: str
    source: str
    anchor_base_m: np.ndarray       # (3,) physical grasp center in base_link
    R_grasp: np.ndarray             # (3, 3) +Z=approach, +Y=closing (chosen canonical branch)
    R_tcp: np.ndarray               # (3, 3) link_6 TCP rotation
    pre_grasp_m: np.ndarray         # (3,) pre-grasp TCP target
    q_pre_rad: np.ndarray           # (6,) verified IK at pre_grasp
    q_grasp_rad: np.ndarray         # (6,) verified IK at grasp
    width_m: float
    open_width_m: float
    approach_distance_m: float
    tilt_deg: float
    j6_deg: float
    score: float
    # Local offset in object frame so closed-loop servo tracks live object motion identically
    local_anchor_offset_m: np.ndarray
    local_approach_dir: np.ndarray
    local_closing_dir: np.ndarray


@dataclass(frozen=True)
class CleanDemoThresholds:
    max_descend_force_n: float = 2.0
    max_descend_obj_disp_m: float = 0.003
    max_descend_obj_tilt_deg: float = 3.0
    max_j6_abs_deg: float = 95.0
    min_lift_m: float = 0.070
    max_follow_err_m: float = 0.035
    max_lift_tilt_deg: float = 30.0
    max_other_disp_m: float = 0.012
    max_peak_force_n: float = 50.0


def evaluate_clean_demo_gate(
    *,
    descend_peak_force_n: float,
    descend_obj_disp_m: float,
    descend_obj_tilt_deg: float,
    max_j6_abs_deg: float,
    grasp_secured: bool,
    lift_succeeded: bool,
    max_other_disp_m: float,
    peak_force_n: float,
    th: CleanDemoThresholds = CleanDemoThresholds(),
) -> tuple[bool, tuple[str, ...]]:
    """Hard quality gate ensuring zero flipped wrists, zero pre-grasp bumps, and true lifts."""
    reasons: list[str] = []
    if max_j6_abs_deg > th.max_j6_abs_deg:
        reasons.append(f"J6_FLIP({max_j6_abs_deg:.1f}>{th.max_j6_abs_deg:.1f})")
    if descend_peak_force_n > th.max_descend_force_n:
        reasons.append(f"PRE_GRASP_FORCE({descend_peak_force_n:.2f}N>{th.max_descend_force_n:.1f}N)")
    if descend_obj_disp_m > th.max_descend_obj_disp_m:
        reasons.append(f"PRE_GRASP_PUSH({descend_obj_disp_m*1000:.1f}mm>{th.max_descend_obj_disp_m*1000:.1f}mm)")
    if descend_obj_tilt_deg > th.max_descend_obj_tilt_deg:
        reasons.append(f"PRE_GRASP_TILT({descend_obj_tilt_deg:.1f}deg>{th.max_descend_obj_tilt_deg:.1f}deg)")
    if max_other_disp_m > th.max_other_disp_m:
        reasons.append(f"NEIGHBOR_BUMP({max_other_disp_m*1000:.1f}mm>{th.max_other_disp_m*1000:.1f}mm)")
    if peak_force_n > th.max_peak_force_n:
        reasons.append(f"FORCE_EXCEEDED({peak_force_n:.1f}N>{th.max_peak_force_n:.1f}N)")
    if not grasp_secured:
        reasons.append("NO_GRASP_SECURED")
    if not lift_succeeded:
        reasons.append("NO_LIFT_SUCCEEDED")
    return (len(reasons) == 0), tuple(reasons)


def _swept_jaw_clearance_ok(
    anchor: np.ndarray,
    pre_pt: np.ndarray,
    R_grasp: np.ndarray,
    open_width_m: float,
    support_z_m: float,
    obstacles: Sequence[tuple[np.ndarray, float]],
    cfg: CleanTeacherConfig,
) -> tuple[bool, str, float]:
    """Check open left/right fingertips and RG2 body along entire `pre_pt -> anchor` segment."""
    app_ax = R_grasp[:, 2]
    close_ax = R_grasp[:, 1]
    jaw_offset = 0.5 * open_width_m + 0.5 * cfg.jaw_pad_thickness_m
    min_clear = 1e9

    n_steps = max(2, int(cfg.sweep_steps))
    for i in range(n_steps):
        alpha = i / float(n_steps - 1)
        tcp_p = (1.0 - alpha) * pre_pt + alpha * anchor
        left_p = tcp_p + jaw_offset * close_ax
        right_p = tcp_p - jaw_offset * close_ax
        body_p = tcp_p - cfg.body_back_m * app_ax

        sin_tilt = math.sqrt(max(0.0, 1.0 - float(app_ax[2]) ** 2))
        clear_l = float(left_p[2]) - cfg.jaw_pad_half_width_m * sin_tilt - support_z_m
        clear_r = float(right_p[2]) - cfg.jaw_pad_half_width_m * sin_tilt - support_z_m
        clear_b = float(body_p[2]) - cfg.body_radius_m * sin_tilt - support_z_m
        c = min(clear_l, clear_r, clear_b)
        min_clear = min(min_clear, c)
        if c < cfg.floor_gap_m:
            return False, "SUPPORT_CLEARANCE", min_clear

        for obs_p, obs_r in obstacles:
            op = np.asarray(obs_p, dtype=np.float64)
            lim = float(obs_r) + cfg.neighbor_margin_m
            if float(np.linalg.norm(left_p - op)) < (lim + 0.5 * cfg.jaw_pad_thickness_m):
                return False, "NEIGHBOR_COLLISION", min_clear
            if float(np.linalg.norm(right_p - op)) < (lim + 0.5 * cfg.jaw_pad_thickness_m):
                return False, "NEIGHBOR_COLLISION", min_clear
            if float(np.linalg.norm(body_p - op)) < (float(obs_r) + cfg.body_radius_m):
                return False, "NEIGHBOR_COLLISION", min_clear

    # Also verify segment center clearance against neighbors
    for obs_p, obs_r in obstacles:
        if _point_to_segment_dist(np.asarray(obs_p, dtype=np.float64), anchor, pre_pt) < (float(obs_r) + 0.035):
            return False, "NEIGHBOR_COLLISION", min_clear

    return True, "", min_clear


def sample_clean_6dof_plans(
    name: str,
    obj_pos_m: Sequence[float],
    obj_quat_xyzw: Sequence[float],
    *,
    kin: object,
    q_lookout_rad: np.ndarray,
    cam_pos_m: Optional[Sequence[float]] = None,
    neighbor_obstacles: Optional[Sequence[tuple[np.ndarray, float]]] = None,
    floor_z_m: float = 0.099,
    support_z_m: Optional[float] = None,
    cfg: CleanTeacherConfig = CleanTeacherConfig(),
    rng: Optional[random.Random] = None,
    out_trace: Optional[list[dict]] = None,
) -> tuple[list[CleanGraspPlan], dict[str, int]]:
    """Sample collision-free, single-branch (`|j6|<=95 deg`) 6-DoF grasp plans."""
    if name not in OBJECT_GEOM_SPECS:
        raise KeyError(f"Unknown object spec: {name!r}")
    spec = OBJECT_GEOM_SPECS[name]
    r = rng if rng is not None else random.Random(0)
    sup_z = float(floor_z_m if support_z_m is None else support_z_m)
    pos = np.asarray(obj_pos_m, dtype=np.float64)
    q_obj = tuple(float(v) for v in obj_quat_xyzw)
    R_obj = Rotation.from_quat(list(q_obj)).as_matrix()
    dyaw_rad = _world_yaw_delta_rad(q_obj, spec.spawn_quat_xyzw)
    major_yaw_rad = math.radians(spec.spawn_major_yaw_deg) + dyaw_rad
    top_z_m = sup_z + spec.height_mm * 0.001

    world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cam_axis = None
    if cam_pos_m is not None:
        dv = pos - np.asarray(cam_pos_m, dtype=np.float64)
        nrm = float(np.linalg.norm(dv))
        if nrm > 1e-4:
            cam_axis = dv / nrm

    half_rad = math.radians(max(1.0, min(75.0, float(cfg.half_angle_deg))))
    mode = str(cfg.mode).strip().lower()
    obstacles = list(neighbor_obstacles or [])
    q_look = np.asarray(q_lookout_rad, dtype=np.float64)
    is_flat = spec.height_mm < 50.0

    rejects: dict[str, int] = {
        "UPWARD_APPROACH": 0,
        "SUPPORT_CLEARANCE": 0,
        "NEIGHBOR_COLLISION": 0,
        "IK_UNREACHABLE": 0,
        "SINGULARITY_J5": 0,
        "J6_BRANCH_LIMIT": 0,
    }
    accepted: list[CleanGraspPlan] = []

    for idx in range(max(1, int(cfg.num_samples))):
        if is_flat:
            center_ax = world_down
            eff_half = min(half_rad, math.radians(max(4.0, spec.max_tilt_deg)))
            src_tag = "world_z_cone"
        elif mode == "camera_cone" and cam_axis is not None:
            center_ax = cam_axis
            eff_half = half_rad
            src_tag = "camera_cone"
        elif mode == "hybrid" and cam_axis is not None and (idx % 2 == 0):
            center_ax = cam_axis
            eff_half = half_rad
            src_tag = "camera_cone"
        else:
            center_ax = world_down
            eff_half = half_rad
            src_tag = "world_z_cone"

        app_ax = _sample_unit_vec_in_cone(center_ax, eff_half, r)
        if float(app_ax[2]) > -0.08:
            rejects["UPWARD_APPROACH"] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": "UPWARD_APPROACH"})
            continue

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(app_ax[2])))))
        eff_width_m = (
            spec.side_width_mm if (tilt_deg >= 38.0 and spec.side_width_mm > 0.0) else spec.width_mm
        ) * 0.001
        open_width_m = min(0.099, eff_width_m + cfg.pre_open_clearance_m)
        base_gz_m = (
            spec.side_grasp_z_mm if (tilt_deg >= 38.0 and spec.side_grasp_z_mm > 0.0) else spec.grasp_z_above_floor_mm
        ) * 0.001

        z_span = 0.003 if is_flat else cfg.cyl_height_span_m
        gz_jit = r.uniform(-z_span, 0.0 if (spec.mode == "mug_rim" and tilt_deg < 38.0) else z_span)
        grasp_z_m = sup_z + base_gz_m + gz_jit
        top_margin_m = 0.014 if spec.height_mm >= 40.0 else 0.005
        grasp_z_m = min(top_z_m - top_margin_m, grasp_z_m)
        grasp_z_m = max(sup_z + (0.026 if tilt_deg >= 45.0 else 0.010), grasp_z_m)

        if spec.mode == "symmetric":
            cyaw = r.uniform(0.0, math.pi)
            closing_hint = np.array([math.cos(cyaw), math.sin(cyaw), 0.0], dtype=np.float64)
            anchor = pos.copy()
        elif spec.mode == "mug_rim" and tilt_deg < 38.0:
            side = r.choice([-1.0, 1.0])
            rim_jit = math.radians(r.uniform(-cfg.mug_rim_azimuth_span_deg, cfg.mug_rim_azimuth_span_deg))
            rim_yaw = major_yaw_rad + side * (math.pi * 0.5) + rim_jit
            radial = np.array([math.cos(rim_yaw), math.sin(rim_yaw), 0.0], dtype=np.float64)
            anchor = pos + (spec.rim_radius_mm * 0.001) * radial
            closing_hint = radial
        else:
            yjit = math.radians(r.uniform(-cfg.closing_yaw_jitter_deg, cfg.closing_yaw_jitter_deg))
            base_yaw = major_yaw_rad if spec.closing_along_major else (major_yaw_rad + math.pi * 0.5)
            closing_hint = np.array([math.cos(base_yaw + yjit), math.sin(base_yaw + yjit), 0.0], dtype=np.float64)
            anchor = pos.copy()
            if not spec.closing_along_major and name in ("banana", "pudding_box"):
                span = cfg.box_major_span_m if name == "banana" else min(0.008, cfg.box_major_span_m)
                maj_dir = np.array([math.cos(major_yaw_rad), math.sin(major_yaw_rad), 0.0], dtype=np.float64)
                anchor = anchor + r.uniform(-span, span) * maj_dir

        anchor[2] = grasp_z_m
        lo_d, hi_d = cfg.approach_dist_range_m
        app_dist = r.uniform(min(lo_d, hi_d), max(lo_d, hi_d))
        pre_pt = anchor - app_ax * app_dist
        R_base_g = _build_grasp_rotmat(app_ax, closing_hint)

        # 1) Full swept-jaw clearance check along pre_grasp -> grasp
        ok_sw, sw_reason, min_clear = _swept_jaw_clearance_ok(
            anchor, pre_pt, R_base_g, open_width_m, sup_z, obstacles, cfg
        )
        if not ok_sw:
            rejects[sw_reason] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": sw_reason, "tilt_deg": round(tilt_deg, 2)})
            continue

        # 2) Dual RG2 180-deg symmetric IK solve at pre_grasp, mid_descend, grasp
        mid_pt = 0.5 * (pre_pt + anchor)
        best_branch = None
        any_ik_ok = False
        any_j5_bad = False
        for flip in (np.eye(3, dtype=np.float64), np.diag([-1.0, -1.0, 1.0])):
            Rg = R_base_g @ flip
            Rt = Rg @ R_LINK6_TO_RG2.T
            q_pre, _pe0, _re0, ok0 = kin.ik_tcp(pre_pt, Rt, q_look, pos_tol_m=cfg.ik_pos_tol_m, rot_tol_rad=cfg.ik_rot_tol_rad)
            if not ok0:
                continue
            q_mid, _pe1, _re1, ok1 = kin.ik_tcp(mid_pt, Rt, q_pre, pos_tol_m=cfg.ik_pos_tol_m, rot_tol_rad=cfg.ik_rot_tol_rad)
            if not ok1:
                continue
            q_gr, _pe2, _re2, ok2 = kin.ik_tcp(anchor, Rt, q_mid, pos_tol_m=cfg.ik_pos_tol_m, rot_tol_rad=cfg.ik_rot_tol_rad)
            if not ok2:
                continue
            any_ik_ok = True
            j5_min = min(abs(math.degrees(float(q[4]))) for q in (q_pre, q_mid, q_gr))
            if j5_min < cfg.min_j5_deg:
                any_j5_bad = True
                continue
            j6_abs = max(abs(math.degrees(float(q[5]))) for q in (q_pre, q_mid, q_gr))
            if j6_abs > cfg.max_j6_abs_deg:
                continue
            if best_branch is None or j6_abs < best_branch[0]:
                best_branch = (j6_abs, j5_min, Rg, Rt, q_pre, q_gr)

        if not any_ik_ok:
            rejects["IK_UNREACHABLE"] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": "IK_UNREACHABLE", "tilt_deg": round(tilt_deg, 2)})
            continue
        if best_branch is None:
            rkey = "SINGULARITY_J5" if any_j5_bad else "J6_BRANCH_LIMIT"
            rejects[rkey] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": rkey, "tilt_deg": round(tilt_deg, 2)})
            continue

        j6_abs, j5_min, Rg_sel, Rt_sel, q_pre, q_gr = best_branch
        align_cam = float(np.dot(app_ax, cam_axis)) if cam_axis is not None else float(np.dot(app_ax, world_down))
        j6_bonus = 1.0 - min(1.0, j6_abs / max(1.0, cfg.max_j6_abs_deg))
        score = 45.0 + 22.0 * max(0.0, align_cam) + 15.0 * min(1.0, min_clear / 0.05) + 10.0 * j6_bonus + 8.0 * min(1.0, j5_min / 45.0)
        if out_trace is not None:
            out_trace.append({"idx": idx, "src": src_tag, "status": "ACCEPTED", "tilt_deg": round(tilt_deg, 2), "j6_deg": round(float(math.degrees(q_pre[5])), 1), "score": round(score, 2)})

        accepted.append(
            CleanGraspPlan(
                label=name,
                source=src_tag,
                anchor_base_m=anchor.copy(),
                R_grasp=Rg_sel.copy(),
                R_tcp=Rt_sel.copy(),
                pre_grasp_m=pre_pt.copy(),
                q_pre_rad=q_pre.copy(),
                q_grasp_rad=q_gr.copy(),
                width_m=float(eff_width_m),
                open_width_m=float(open_width_m),
                approach_distance_m=float(app_dist),
                tilt_deg=round(tilt_deg, 2),
                j6_deg=round(float(math.degrees(q_pre[5])), 1),
                score=round(score, 2),
                local_anchor_offset_m=R_obj.T @ (anchor - pos),
                local_approach_dir=R_obj.T @ Rg_sel[:, 2],
                local_closing_dir=R_obj.T @ Rg_sel[:, 1],
            )
        )

    accepted.sort(key=lambda c: c.score, reverse=True)
    return accepted, rejects


def pick_clean_6dof_plan(
    name: str,
    obj_pos_m: Sequence[float],
    obj_quat_xyzw: Sequence[float],
    *,
    rng: Optional[random.Random] = None,
    **kwargs,
) -> tuple[Optional[CleanGraspPlan], dict[str, int], int]:
    r = rng if rng is not None else random.Random(0)
    plans, rejects = sample_clean_6dof_plans(name, obj_pos_m, obj_quat_xyzw, rng=r, **kwargs)
    if not plans:
        return None, rejects, 0
    if len(plans) == 1:
        return plans[0], rejects, 1
    min_s = min(p.score for p in plans)
    weights = [max(1.0, (p.score - min_s) + 4.0) for p in plans]
    return r.choices(plans, weights=weights, k=1)[0], rejects, len(plans)


def update_live_target_from_plan(
    plan: CleanGraspPlan,
    live_obj_pos_m: Sequence[float],
    live_obj_quat_xyzw: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Re-project `plan`'s object-frame anchor & approach orientation to live world pose."""
    pos = np.asarray(live_obj_pos_m, dtype=np.float64)
    R_obj = Rotation.from_quat([float(v) for v in live_obj_quat_xyzw]).as_matrix()
    anchor = pos + R_obj @ plan.local_anchor_offset_m
    app_w = R_obj @ plan.local_approach_dir
    close_w = R_obj @ plan.local_closing_dir
    Rg = _build_grasp_rotmat(app_w, close_w)
    return anchor, Rg @ R_LINK6_TO_RG2.T
