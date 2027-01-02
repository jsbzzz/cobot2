"""Unit tests for pure-NumPy Contact-GraspNet 6-DoF adapter (`data_gen/cgn_6dof_teacher.py`)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from data_gen.cgn_6dof_teacher import (
    CgnFilterConfig,
    estimate_grasp_width_from_points,
    panda_pose_to_cobot2_matrix,
    select_cgn_clean_plan,
)
from sim.kinematics import M0609Kinematics


def test_panda_pose_to_cobot2_matrix_axes_and_origin() -> None:
    T_panda = np.eye(4, dtype=np.float64)
    T_panda[:3, 3] = [0.1, 0.2, 0.5]
    T_c2 = panda_pose_to_cobot2_matrix(T_panda, panda_grasp_depth_m=0.1034)
    # +Z_c2 = +Z_p, +Y_c2 = +X_p, +X_c2 = -Y_p, det = +1
    assert np.allclose(T_c2[:3, 2], [0.0, 0.0, 1.0])
    assert np.allclose(T_c2[:3, 1], [1.0, 0.0, 0.0])
    assert np.allclose(T_c2[:3, 0], [0.0, -1.0, 0.0])
    assert abs(np.linalg.det(T_c2[:3, :3]) - 1.0) < 1e-9
    assert np.allclose(T_c2[:3, 3], [0.1, 0.2, 0.6034])


def test_select_cgn_clean_plan_filters_bad_and_selects_upright_branch() -> None:
    urdf = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
    kin = M0609Kinematics(urdf, tcp_z_offset_m=0.21043, end_link="link_6")
    q_look = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])

    # Candidate 1: upward approach (must be rejected)
    R_up = np.eye(3, dtype=np.float64)
    # Candidate 2: valid top-down approach over table (must pass & pick upright outward camera branch)
    R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    cands = [
        {"center_base_m": [0.45, 0.0, 0.16], "R_grasp_base": R_up.tolist(), "width_m": 0.05, "score": 0.9},
        {"center_base_m": [0.45, 0.0, 0.16], "R_grasp_base": R_down.tolist(), "width_m": 0.05, "score": 0.5},
    ]
    plan, rej, n_ok = select_cgn_clean_plan(
        cands,
        label="test_obj",
        obj_pos_m=[0.45, 0.0, 0.15],
        obj_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        kin=kin,
        q_lookout_rad=q_look,
        support_z_m=0.099,
        cfg=CgnFilterConfig(),
    )
    assert rej["UPWARD_APPROACH"] == 1
    assert n_ok == 1 and plan is not None
    assert plan.source == "contact_graspnet"
    assert abs(plan.tilt_deg) < 2.0


def test_estimate_grasp_width_from_points_measures_closing_axis_and_handles_sparse() -> None:
    rng = np.random.default_rng(42)
    # Thin bar: 16 cm along X_cam, 2.4 cm along Y_cam, 2 cm along Z_cam centered at (0, 0, 0.5)
    pts = np.stack([
        rng.uniform(-0.08, 0.08, 500),
        rng.uniform(-0.012, 0.012, 500),
        0.50 + rng.uniform(-0.01, 0.01, 500),
    ], axis=1)
    T_cam_c2 = np.eye(4, dtype=np.float64)
    T_cam_c2[:3, 3] = [0.0, 0.0, 0.50]
    # +Y_c2 = +Y_cam (closing across 2.4 cm width)
    w = estimate_grasp_width_from_points(pts, T_cam_c2, rim_margin_m=0.004)
    assert 0.022 <= w <= 0.032, f"unexpected width {w}"
    # Sparse fallback
    w_sparse = estimate_grasp_width_from_points(pts[:3], T_cam_c2, default_width_m=0.05)
    assert w_sparse == 0.05
