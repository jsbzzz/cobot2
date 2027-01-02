"""Pure-NumPy Contact-GraspNet 6-DoF candidate filter & `CleanGraspPlan` adapter for Isaac Sim.

Zero `torch`, `rclpy`, or `omni.*` dependencies so it stays cleanly decoupled from GPU inference
and ROS 2 wrappers. Converts Panda-frame Contact-GraspNet outputs into `cobot2` `CleanGraspPlan`
using the exact same physical invariants as `clean_6dof_teacher.py`:
  1) RG2 width bounds `[min_width_m, max_width_m]`.
  2) Non-upward approach (`z_appr[2] <= -0.08`).
  3) URDF 4-bar closed-fingertip floor clearance (`rg2_tip_below_tcp_m(q_closed)`).
  4) Swept open-jaw clearance against support surface and neighbor obstacles.
  5) Dual 180-deg RG2 IK solve (`pre_grasp`, `mid_descend`, `grasp`) + continuous 3D camera-mount
     orientation selection (`dot_out_proj + cam_up_z`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from data_gen.clean_6dof_teacher import (
    CleanGraspPlan,
    CleanTeacherConfig,
    _swept_jaw_clearance_ok,
    camera_mount_metrics,
    rg2_tip_below_tcp_m,
    rg2_width_to_q_rad,
)
from data_gen.grasp_expert_6dof import R_LINK6_TO_RG2


def panda_pose_to_cobot2_matrix(
    T_panda: np.ndarray,
    *,
    panda_grasp_depth_m: float = 0.1034,
) -> np.ndarray:
    """Convert Contact-GraspNet Panda 4x4 pose (`+Z`=approach, `+X`=closing) to `cobot2` TCP frame.

    `cobot2` convention:
      - Origin: pad grasp center (`p_base + Z_panda * panda_grasp_depth_m`)
      - `+Z`: approach (`+Z_panda`)
      - `+Y`: closing (`+X_panda`)
      - `+X`: `Y x Z = -Y_panda` (`det = +1`)
    """
    T = np.asarray(T_panda, dtype=np.float64).reshape(4, 4)
    x_p = T[:3, 0]
    y_p = T[:3, 1]
    z_p = T[:3, 2]

    z_c = z_p / max(1e-12, float(np.linalg.norm(z_p)))
    y_c = x_p - float(np.dot(x_p, z_c)) * z_c
    yn = float(np.linalg.norm(y_c))
    if yn < 1e-9:
        x_c = -y_p + float(np.dot(y_p, z_c)) * z_c
        x_c /= max(1e-12, float(np.linalg.norm(x_c)))
        y_c = np.cross(z_c, x_c)
    else:
        y_c /= yn
        x_c = np.cross(y_c, z_c)
        x_c /= max(1e-12, float(np.linalg.norm(x_c)))

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, 0] = x_c
    T_out[:3, 1] = y_c
    T_out[:3, 2] = z_c
    T_out[:3, 3] = T[:3, 3] + float(panda_grasp_depth_m) * z_c
    return T_out


def estimate_grasp_width_from_points(
    pc_obj_cam: np.ndarray,
    T_cam_c2: np.ndarray,
    *,
    pad_half_thickness_x_m: float = 0.020,
    pad_half_depth_z_m: float = 0.032,
    max_half_span_y_m: float = 0.055,
    rim_margin_m: float = 0.004,
    min_width_m: float = 0.010,
    max_width_m: float = 0.098,
    default_width_m: float = 0.050,
) -> float:
    """Estimate local object closing-axis (`+Y`) grasp width from segmented camera-frame points.

    Used for width-free 6-DoF grasp proposers (e.g. `NVlabs/GraspGen`) so `pre_open` clearance
    and closed-tip Z-clearance reflect the actual object cross-section at each candidate pose.
    """
    pts = np.asarray(pc_obj_cam, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 6:
        return float(default_width_m)
    T = np.asarray(T_cam_c2, dtype=np.float64).reshape(4, 4)
    pts_local = (pts - T[:3, 3]) @ T[:3, :3]
    in_box = (
        (np.abs(pts_local[:, 0]) <= float(pad_half_thickness_x_m))
        & (np.abs(pts_local[:, 1]) <= float(max_half_span_y_m))
        & (np.abs(pts_local[:, 2]) <= float(pad_half_depth_z_m))
    )
    if int(np.count_nonzero(in_box)) < 6:
        in_box = (
            (np.abs(pts_local[:, 0]) <= float(pad_half_thickness_x_m) * 1.8)
            & (np.abs(pts_local[:, 1]) <= float(max_half_span_y_m))
            & (np.abs(pts_local[:, 2]) <= float(pad_half_depth_z_m) * 1.8)
        )
    if int(np.count_nonzero(in_box)) < 6:
        return float(default_width_m)
    y_vals = pts_local[in_box, 1]
    span = float(np.percentile(y_vals, 98) - np.percentile(y_vals, 2)) + float(rim_margin_m)
    return float(np.clip(span, min_width_m, max_width_m))


@dataclass(frozen=True)
class CgnFilterConfig:
    min_width_m: float = 0.006
    max_width_m: float = 0.098
    approach_dist_m: float = 0.125
    pre_open_clearance_m: float = 0.032
    max_floor_lift_adjust_m: float = 0.018  # allow lifting thin-object anchor up to 18 mm to clear closed tip
    min_cam_up_z: float = 0.15
    cam_up_tilt_thresh_deg: float = 25.0
    min_j5_deg: float = 8.0
    ik_pos_tol_m: float = 0.003
    ik_rot_tol_rad: float = 0.035
    max_candidates_check: int = 120


def select_cgn_clean_plan(
    candidates_base: Sequence[dict[str, Any]],
    *,
    label: str,
    obj_pos_m: Sequence[float],
    obj_quat_xyzw: Sequence[float],
    kin: object,
    q_lookout_rad: np.ndarray,
    neighbor_obstacles: Optional[Sequence[tuple[np.ndarray, float]]] = None,
    support_z_m: float = 0.099,
    cfg: CgnFilterConfig = CgnFilterConfig(),
    teacher_cfg: CleanTeacherConfig = CleanTeacherConfig(),
) -> tuple[Optional[CleanGraspPlan], dict[str, int], int]:
    """Filter Contact-GraspNet `base_link` candidates and return the highest-scoring valid `CleanGraspPlan`."""
    pos = np.asarray(obj_pos_m, dtype=np.float64)
    R_obj = Rotation.from_quat([float(v) for v in obj_quat_xyzw]).as_matrix()
    q_look = np.asarray(q_lookout_rad, dtype=np.float64)
    obstacles = list(neighbor_obstacles or [])

    rejects: dict[str, int] = {
        "WIDTH_OUT_OF_RANGE": 0,
        "UPWARD_APPROACH": 0,
        "BELOW_SUPPORT": 0,
        "SUPPORT_CLEARANCE": 0,
        "NEIGHBOR_COLLISION": 0,
        "IK_UNREACHABLE": 0,
        "SINGULARITY_J5": 0,
        "CAM_UP_BRANCH": 0,
    }
    ordered = sorted(candidates_base, key=lambda c: float(c.get("score", 0.0)), reverse=True)
    passed: list[tuple[float, CleanGraspPlan]] = []

    for c in ordered[: max(1, int(cfg.max_candidates_check))]:
        w_m = float(c.get("width_m", 0.0))
        if not math.isfinite(w_m) or w_m < cfg.min_width_m or w_m > cfg.max_width_m:
            rejects["WIDTH_OUT_OF_RANGE"] += 1
            continue

        anchor = np.asarray(c["center_base_m"], dtype=np.float64).reshape(3).copy()
        R_base_g = np.asarray(c["R_grasp_base"], dtype=np.float64).reshape(3, 3)
        if not (np.all(np.isfinite(anchor)) and np.all(np.isfinite(R_base_g))):
            rejects["IK_UNREACHABLE"] += 1
            continue

        app_ax = R_base_g[:, 2]
        app_ax = app_ax / max(1e-12, float(np.linalg.norm(app_ax)))
        if float(app_ax[2]) > -0.08:
            rejects["UPWARD_APPROACH"] += 1
            continue

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(app_ax[2])))))
        q_closed_est = rg2_width_to_q_rad(w_m * 1000.0)
        tip_ext_closed_m = max(0.0, rg2_tip_below_tcp_m(q_closed_est))
        closed_tip_min_z_m = float(support_z_m) + tip_ext_closed_m * max(0.0, -float(app_ax[2])) + 0.003

        if anchor[2] < closed_tip_min_z_m - cfg.max_floor_lift_adjust_m:
            rejects["BELOW_SUPPORT"] += 1
            continue
        if anchor[2] < closed_tip_min_z_m:
            anchor[2] = closed_tip_min_z_m

        open_width_m = min(0.099, w_m + cfg.pre_open_clearance_m)
        pre_pt = anchor - app_ax * float(cfg.approach_dist_m)

        ok_sw, sw_reason, _ = _swept_jaw_clearance_ok(
            anchor, pre_pt, R_base_g, open_width_m, float(support_z_m), obstacles, teacher_cfg
        )
        if not ok_sw:
            rejects[sw_reason] = rejects.get(sw_reason, 0) + 1
            continue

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
            key = -u_score
            if best_branch is None or key < best_branch[0]:
                best_branch = (key, cam_up, Rg, Rt, q_pre, q_gr)

        if best_branch is None:
            if not any_ik_ok:
                rkey = "CAM_UP_BRANCH" if any_cam_bad else "IK_UNREACHABLE"
            else:
                rkey = "SINGULARITY_J5"
            rejects[rkey] += 1
            continue

        _key, cam_up, Rg_sel, Rt_sel, q_pre, q_gr = best_branch
        plan = CleanGraspPlan(
            label=label,
            source="contact_graspnet",
            anchor_base_m=anchor.copy(),
            R_grasp=Rg_sel.copy(),
            R_tcp=Rt_sel.copy(),
            pre_grasp_m=pre_pt.copy(),
            q_pre_rad=q_pre.copy(),
            q_grasp_rad=q_gr.copy(),
            width_m=float(w_m),
            open_width_m=float(open_width_m),
            approach_distance_m=float(cfg.approach_dist_m),
            tilt_deg=round(tilt_deg, 2),
            j6_deg=round(float(math.degrees(q_pre[5])), 1),
            cam_up_z=round(float(cam_up), 3),
            local_anchor_offset_m=R_obj.T @ (anchor - pos),
            local_approach_dir=R_obj.T @ Rg_sel[:, 2],
            local_closing_dir=R_obj.T @ Rg_sel[:, 1],
        )
        passed.append((float(c.get("score", 0.0)), plan))

    if not passed:
        return None, rejects, 0
    passed.sort(key=lambda item: item[0], reverse=True)
    return passed[0][1], rejects, len(passed)
