"""Clean 6-DoF geometric grasp teacher & swept-jaw pre-grasp verifier (harness-only comparison module).

Independent from `cobot2`'s `src/` packages so `upstream/main` stays untouched. Uses only
physically grounded constraints (no arbitrary joint truncation, no object-name hardcoding, no
score bias toward a single cone mode):
  1) Object-geometry-constrained surface sampling (`object_frame`: `spec.major_axis_span_m`,
     cylinder circumference/height, mug circular rim, `spec.max_tilt_deg`).
  2) Dual RG2 180-deg symmetric IK solve at `pre_grasp`, `mid_descend`, and `grasp`, selecting the
     exact upright camera branch (`cam_up_z > min_cam_up_z` for `tilt >= 25 deg`, minimal `|j6|`
     near vertical where `cam_up` lies in XY).
  3) Swept open-jaw clearance along the entire `pre_grasp -> grasp` corridor against support
     surface and neighbor obstacles.
  4) 3-way episode triage (`ACCEPTED` / `REVIEW` / `REJECT`) so borderline cases (e.g. phase
     stalls or minor force blips with 0 mm object push) are preserved for human inspection instead
     of silently discarded by tight loop timeouts.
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

# Measured PARK hand-eye transform link_6 -> camera_color_optical_frame
# (configs/robot/m0609_rg2_d435i_real.yaml:116-117).
# NOTE: quat_link6_to_optical_xyzw has Rx(180 deg) baked in relative to URDF's Rz(180 deg),
# so its image-UP axis (`-R[:, 1]`) matches URDF within ~1.9 deg, while columns X/Z are negated.
T_LINK6_TO_CAM_M = np.array([27.911, 67.996, 21.457], dtype=np.float64) * 0.001
R_LINK6_TO_OPTICAL = Rotation.from_quat([-0.999834, 0.016552, 0.000779, -0.00728]).as_matrix()


def optical_cam_up_z(R_tcp_base: np.ndarray) -> float:
    """World Z component of image-UP (`-Y` in `camera_color_optical_frame`)."""
    R_opt = np.asarray(R_tcp_base, dtype=np.float64) @ R_LINK6_TO_OPTICAL
    return float(-R_opt[2, 1])


def camera_mount_metrics(
    p_l6_base_m: Sequence[float],
    R_l6_base: np.ndarray,
) -> tuple[float, float, float]:
    """Compute continuous 3D wrist-camera orientation metrics relative to base torso and world +Z.

    Returns ``(unified_score, cam_up_z, torso_deg_xy)``:
      - ``unified_score = dot(v_mount_proj_xy, r_out) + cam_up_z`` (higher is better; smoothly
        transitions from outward placement on top-down grasps to upright horizon on side grasps).
      - ``cam_up_z``: world Z component of camera image-UP (`-Y_opt`).
      - ``torso_deg_xy``: angle [deg] between horizontal `link_6 -> cam` and base->wrist `r_out`
        (0 deg = fully outward away from robot torso, 180 deg = facing robot torso).
    """
    R = np.asarray(R_l6_base, dtype=np.float64)
    p = np.asarray(p_l6_base_m, dtype=np.float64)
    cam_up_z = optical_cam_up_z(R)
    v_mount = R @ T_LINK6_TO_CAM_M
    v_norm = float(np.linalg.norm(v_mount))
    v_unit = v_mount / max(1e-9, v_norm)
    r_out = np.array([p[0], p[1], 0.0], dtype=np.float64)
    r_norm = float(np.linalg.norm(r_out))
    if r_norm > 1e-6:
        r_out /= r_norm
    else:
        r_out = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    dot_out_proj = float(v_unit[0] * r_out[0] + v_unit[1] * r_out[1])
    xy_len = float(math.hypot(v_unit[0], v_unit[1]))
    if xy_len > 1e-6:
        dot_out_xy = dot_out_proj / xy_len
        torso_deg_xy = math.degrees(math.acos(float(np.clip(dot_out_xy, -1.0, 1.0))))
    else:
        torso_deg_xy = 90.0
    unified_score = dot_out_proj + cam_up_z
    return unified_score, cam_up_z, torso_deg_xy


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
    floor_gap_m: float = 0.008
    neighbor_margin_m: float = 0.022
    sweep_steps: int = 7
    min_j5_deg: float = 8.0
    min_cam_up_z: float = 0.15          # enforced when tilt_deg >= cam_up_tilt_thresh_deg
    cam_up_tilt_thresh_deg: float = 25.0
    max_j6_abs_deg: Optional[float] = None  # optional HW cable-wrap cap; None = URDF limit only
    approach_dist_range_m: tuple[float, float] = (0.110, 0.145)
    cyl_height_span_m: float = 0.014
    mug_rim_azimuth_span_deg: float = 30.0
    closing_yaw_jitter_deg: float = 10.0
    ik_pos_tol_m: float = 0.003
    ik_rot_tol_rad: float = 0.035


@dataclass(frozen=True)
class CleanGraspPlan:
    label: str
    source: str
    anchor_base_m: np.ndarray
    R_grasp: np.ndarray
    R_tcp: np.ndarray
    pre_grasp_m: np.ndarray
    q_pre_rad: np.ndarray
    q_grasp_rad: np.ndarray
    width_m: float
    open_width_m: float
    approach_distance_m: float
    tilt_deg: float
    j6_deg: float
    cam_up_z: float
    local_anchor_offset_m: np.ndarray
    local_approach_dir: np.ndarray
    local_closing_dir: np.ndarray


def rg2_width_to_q_rad(width_mm: float) -> float:
    """Calibrated RG2 opening [mm] -> `rg2_finger_joint` angle [rad] (`100.2 mm -> -0.5585`, `1.2 mm -> +0.8497`)."""
    w = max(0.0, min(100.2, float(width_mm)))
    frac = (w - 1.2) / (100.2 - 1.2)
    return float(0.8497 + frac * (-0.5585 - 0.8497))


def rg2_tip_below_tcp_m(q_rad: float, tcp_z_offset_m: float = 0.21043) -> float:
    """Exact RG2 fingertip `+Z` protrusion beyond `tcp_z_offset_m` from URDF 4-bar linkage + `inner_finger.stl`.

    URDF chain (`assets/m0609_rg2_d435i.urdf`):
      `joint0 (+4.0 mm)` + `rg2_finger_joint (+125.797 mm)`
      + outer-knuckle 4-bar `z_k(q) = 39.592*sin(q) + 38.177*cos(q) [mm]`
      + `inner_finger.stl max_z (+52.80 mm)`.
    Closing from `q=+0.14 rad` (64 mm) to `q=+0.65 rad` (13 mm) extends the fingertips by `+11.0 mm`
    (`+15.5 -> +26.5 mm` below fixed TCP `210.43 mm`).
    """
    q = float(q_rad)
    z_k = 0.039592 * math.sin(q) + 0.038177 * math.cos(q)
    z_tip_l6 = 0.004 + 0.125797 + z_k + 0.05280
    return float(z_tip_l6 - tcp_z_offset_m)


@dataclass(frozen=True)
class CleanDemoThresholds:
    # Hard reject boundaries (clear physical failure)
    reject_descend_force_n: float = 6.0
    max_descend_obj_disp_m: float = 0.003
    max_descend_obj_tilt_deg: float = 3.0
    max_other_disp_m: float = 0.012
    max_peak_force_n: float = 45.0
    max_lift_extra_rg2_close_rad: float = 0.08  # rejects accidental grasp that only closes after LIFT clears surface
    # Review boundaries (preserved in review_candidates/ for visual inspection)
    clean_descend_force_n: float = 2.0
    review_descend_ticks: int = 135
    review_grasp_ticks: int = 35
    review_lift_ticks: int = 85
    min_cam_up_z: float = 0.15
    cam_up_tilt_thresh_deg: float = 25.0


def triage_clean_demo(
    *,
    descend_peak_force_n: float,
    descend_obj_disp_m: float,
    descend_obj_tilt_deg: float,
    min_cam_up_z_seen: float,
    grasp_tilt_deg: float,
    descend_ticks: int,
    grasp_ticks: int,
    lift_ticks: int,
    grasp_secured: bool,
    lift_succeeded: bool,
    max_other_disp_m: float,
    peak_force_n: float,
    lift_extra_rg2_close_rad: float = 0.0,
    th: CleanDemoThresholds = CleanDemoThresholds(),
) -> tuple[str, tuple[str, ...]]:
    """Classify an episode into `'ACCEPTED' | 'REVIEW' | 'REJECT'` with explicit reasons."""
    reject_reasons: list[str] = []
    review_reasons: list[str] = []

    if grasp_tilt_deg >= th.cam_up_tilt_thresh_deg and min_cam_up_z_seen < th.min_cam_up_z:
        reject_reasons.append(f"CAM_UP_INVERTED({min_cam_up_z_seen:.2f}<{th.min_cam_up_z:.2f})")
    if descend_obj_disp_m > th.max_descend_obj_disp_m:
        reject_reasons.append(f"PRE_GRASP_PUSH({descend_obj_disp_m*1000:.1f}mm>{th.max_descend_obj_disp_m*1000:.1f}mm)")
    if descend_obj_tilt_deg > th.max_descend_obj_tilt_deg:
        reject_reasons.append(f"PRE_GRASP_TILT({descend_obj_tilt_deg:.1f}deg>{th.max_descend_obj_tilt_deg:.1f}deg)")
    if descend_peak_force_n > th.reject_descend_force_n:
        reject_reasons.append(f"PRE_GRASP_FORCE_HIGH({descend_peak_force_n:.2f}N>{th.reject_descend_force_n:.1f}N)")
    elif descend_peak_force_n > th.clean_descend_force_n:
        review_reasons.append(f"PRE_GRASP_FORCE_MINOR({descend_peak_force_n:.2f}N)")

    if max_other_disp_m > th.max_other_disp_m:
        reject_reasons.append(f"NEIGHBOR_BUMP({max_other_disp_m*1000:.1f}mm>{th.max_other_disp_m*1000:.1f}mm)")
    if peak_force_n > th.max_peak_force_n:
        reject_reasons.append(f"FORCE_EXCEEDED({peak_force_n:.1f}N>{th.max_peak_force_n:.1f}N)")
    if lift_extra_rg2_close_rad > th.max_lift_extra_rg2_close_rad:
        reject_reasons.append(
            f"LIFT_ACCIDENTAL_GRASP(d_rg2={lift_extra_rg2_close_rad:+.3f}>{th.max_lift_extra_rg2_close_rad:.2f})"
        )

    if descend_ticks > th.review_descend_ticks:
        review_reasons.append(f"SLOW_DESCEND({descend_ticks}f)")
    if grasp_ticks > th.review_grasp_ticks:
        review_reasons.append(f"SLOW_GRASP({grasp_ticks}f)")
    if lift_ticks > th.review_lift_ticks:
        review_reasons.append(f"SLOW_LIFT({lift_ticks}f)")

    if not grasp_secured:
        if descend_obj_disp_m <= th.max_descend_obj_disp_m and descend_peak_force_n <= th.reject_descend_force_n:
            review_reasons.append("NO_GRASP_SECURED")
        else:
            reject_reasons.append("NO_GRASP_SECURED")
    elif not lift_succeeded:
        review_reasons.append("NO_LIFT_SUCCEEDED")

    if reject_reasons:
        return "REJECT", tuple(reject_reasons + review_reasons)
    if review_reasons:
        return "REVIEW", tuple(review_reasons)
    return "ACCEPTED", ()


def _swept_jaw_clearance_ok(
    anchor: np.ndarray,
    pre_pt: np.ndarray,
    R_grasp: np.ndarray,
    open_width_m: float,
    support_z_m: float,
    obstacles: Sequence[tuple[np.ndarray, float]],
    cfg: CleanTeacherConfig,
) -> tuple[bool, str, float]:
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
        c = min(
            float(left_p[2]) - cfg.jaw_pad_half_width_m * sin_tilt - support_z_m,
            float(right_p[2]) - cfg.jaw_pad_half_width_m * sin_tilt - support_z_m,
            float(body_p[2]) - cfg.body_radius_m * sin_tilt - support_z_m,
        )
        min_clear = min(min_clear, c)
        if c < cfg.floor_gap_m:
            return False, "SUPPORT_CLEARANCE", min_clear

        for obs_p, obs_r in obstacles:
            op = np.asarray(obs_p, dtype=np.float64)
            lim = float(obs_r) + cfg.neighbor_margin_m + 0.5 * cfg.jaw_pad_thickness_m
            if float(np.linalg.norm(left_p - op)) < lim or float(np.linalg.norm(right_p - op)) < lim:
                return False, "NEIGHBOR_COLLISION", min_clear
            if float(np.linalg.norm(body_p - op)) < (float(obs_r) + cfg.body_radius_m):
                return False, "NEIGHBOR_COLLISION", min_clear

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
    """Sample collision-free, camera-upright 6-DoF grasp plans with no object-name hardcoding."""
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
    height_m = spec.height_mm * 0.001
    top_z_m = sup_z + height_m
    top_margin_m = min(0.014, 0.25 * height_m)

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

    rejects: dict[str, int] = {
        "UPWARD_APPROACH": 0,
        "SUPPORT_CLEARANCE": 0,
        "NEIGHBOR_COLLISION": 0,
        "IK_UNREACHABLE": 0,
        "SINGULARITY_J5": 0,
        "CAM_UP_BRANCH": 0,
        "J6_OPTIONAL_CAP": 0,
    }
    accepted: list[CleanGraspPlan] = []

    for idx in range(max(1, int(cfg.num_samples))):
        if mode == "camera_cone" and cam_axis is not None:
            center_ax, src_tag = cam_axis, "camera_cone"
        elif mode == "hybrid" and cam_axis is not None and (idx % 2 == 0):
            center_ax, src_tag = cam_axis, "camera_cone"
        else:
            center_ax, src_tag = world_down, "world_z_cone"

        # Respect geometry-spec max tilt when approaching near-vertical (non-side)
        eff_half = half_rad if src_tag == "camera_cone" else min(half_rad, math.radians(max(5.0, spec.max_tilt_deg)))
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

        z_span = min(cfg.cyl_height_span_m, 0.25 * height_m)
        gz_jit = r.uniform(-z_span, 0.0 if (spec.mode == "mug_rim" and tilt_deg < 38.0) else z_span)
        grasp_z_m = min(top_z_m - top_margin_m, sup_z + base_gz_m + gz_jit)
        # Account for RG2 4-bar fingertip +Z extension at the target closed width so closing
        # during GRASP clears the support surface by >= 3 mm instead of jamming on the table/drawer.
        q_closed_est = rg2_width_to_q_rad(eff_width_m * 1000.0)
        tip_ext_closed_m = max(0.0, rg2_tip_below_tcp_m(q_closed_est))
        closed_tip_min_z_m = sup_z + tip_ext_closed_m * max(0.0, -float(app_ax[2])) + 0.003
        min_geom_z_m = sup_z + min(0.026 if tilt_deg >= 45.0 else 0.010, 0.35 * height_m)
        grasp_z_m = max(min_geom_z_m, closed_tip_min_z_m, grasp_z_m)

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
            # Scale closing yaw jitter smoothly when RG2 physical max-open (99 mm) clearance is tight
            # (pure geometry: prevents side-entry brushing on wide boxes without object-name hardcoding).
            side_margin_m = max(0.0, 0.099 - eff_width_m) * 0.5
            jit_scale = min(1.0, side_margin_m / 0.020) ** 2
            eff_yaw_jit_deg = max(1.5, float(cfg.closing_yaw_jitter_deg) * jit_scale) if side_margin_m < 0.020 else float(cfg.closing_yaw_jitter_deg)
            yjit = math.radians(r.uniform(-eff_yaw_jit_deg, eff_yaw_jit_deg))
            base_yaw = major_yaw_rad if spec.closing_along_major else (major_yaw_rad + math.pi * 0.5)
            closing_hint = np.array([math.cos(base_yaw + yjit), math.sin(base_yaw + yjit), 0.0], dtype=np.float64)
            anchor = pos.copy()
            if (spec.major_axis_span_m > 0.0 or abs(spec.major_axis_offset_m) > 1e-6) and not spec.closing_along_major:
                maj_dir = np.array([math.cos(major_yaw_rad), math.sin(major_yaw_rad), 0.0], dtype=np.float64)
                off = spec.major_axis_offset_m + r.uniform(-spec.major_axis_span_m, spec.major_axis_span_m)
                anchor = anchor + off * maj_dir

        anchor[2] = grasp_z_m
        lo_d, hi_d = cfg.approach_dist_range_m
        app_dist = r.uniform(min(lo_d, hi_d), max(lo_d, hi_d))
        pre_pt = anchor - app_ax * app_dist
        R_base_g = _build_grasp_rotmat(app_ax, closing_hint)

        ok_sw, sw_reason, _min_clear = _swept_jaw_clearance_ok(
            anchor, pre_pt, R_base_g, open_width_m, sup_z, obstacles, cfg
        )
        if not ok_sw:
            rejects[sw_reason] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": sw_reason, "tilt_deg": round(tilt_deg, 2)})
            continue

        # Dual RG2 180-deg branch solve; continuous 3D camera-mount score (dot_out_proj + cam_up_z)
        mid_pt = 0.5 * (pre_pt + anchor)
        best_branch = None
        any_ik_ok = False
        any_j5_bad = False
        any_cam_bad = False
        for flip in (np.eye(3, dtype=np.float64), np.diag([-1.0, -1.0, 1.0])):
            Rg = R_base_g @ flip
            Rt = Rg @ R_LINK6_TO_RG2.T
            p_l6_pre = pre_pt - Rt[:, 2] * 0.21043
            u_score, cam_up, _torso_deg = camera_mount_metrics(p_l6_pre, Rt)
            if tilt_deg >= cfg.cam_up_tilt_thresh_deg and cam_up < cfg.min_cam_up_z:
                any_cam_bad = True
                continue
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
            if cfg.max_j6_abs_deg is not None and j6_abs > float(cfg.max_j6_abs_deg):
                continue
            # Continuous 3D rule: maximize (dot_out_proj + cam_up_z) at all tilts (no 25 deg discontinuity)
            key = -u_score
            if best_branch is None or key < best_branch[0]:
                best_branch = (key, cam_up, Rg, Rt, q_pre, q_gr)

        if best_branch is None:
            if not any_ik_ok:
                rkey = "CAM_UP_BRANCH" if any_cam_bad else "IK_UNREACHABLE"
            elif any_j5_bad:
                rkey = "SINGULARITY_J5"
            else:
                rkey = "J6_OPTIONAL_CAP"
            rejects[rkey] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": rkey, "tilt_deg": round(tilt_deg, 2)})
            continue

        _key, cam_up, Rg_sel, Rt_sel, q_pre, q_gr = best_branch
        if out_trace is not None:
            out_trace.append({"idx": idx, "src": src_tag, "status": "ACCEPTED", "tilt_deg": round(tilt_deg, 2), "cam_up_z": round(cam_up, 3)})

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
                cam_up_z=round(float(cam_up), 3),
                local_anchor_offset_m=R_obj.T @ (anchor - pos),
                local_approach_dir=R_obj.T @ Rg_sel[:, 2],
                local_closing_dir=R_obj.T @ Rg_sel[:, 1],
            )
        )

    return accepted, rejects


def pick_clean_6dof_plan(
    name: str,
    obj_pos_m: Sequence[float],
    obj_quat_xyzw: Sequence[float],
    *,
    rng: Optional[random.Random] = None,
    **kwargs,
) -> tuple[Optional[CleanGraspPlan], dict[str, int], int]:
    """Uniformly sample among valid plans (no arbitrary camera_cone score bias)."""
    r = rng if rng is not None else random.Random(0)
    plans, rejects = sample_clean_6dof_plans(name, obj_pos_m, obj_quat_xyzw, rng=r, **kwargs)
    if not plans:
        return None, rejects, 0
    return r.choice(plans), rejects, len(plans)


def update_live_target_from_plan(
    plan: CleanGraspPlan,
    live_obj_pos_m: Sequence[float],
    live_obj_quat_xyzw: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(live_obj_pos_m, dtype=np.float64)
    R_obj = Rotation.from_quat([float(v) for v in live_obj_quat_xyzw]).as_matrix()
    anchor = pos + R_obj @ plan.local_anchor_offset_m
    app_w = R_obj @ plan.local_approach_dir
    close_w = R_obj @ plan.local_closing_dir
    Rg = _build_grasp_rotmat(app_w, close_w)
    return anchor, Rg @ R_LINK6_TO_RG2.T
