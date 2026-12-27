"""Unit tests for IsaacDsrController kinematics, Doosan ZYZ conversion, and trajectory planning."""

from pathlib import Path
import math
import numpy as np

from sim.kinematics import M0609Kinematics
from sim.isaac_dsr_controller_node import (
    doosan_zyz_to_matrix,
    matrix_to_doosan_zyz,
    plan_cartesian_trajectory,
    plan_joint_trajectory,
)

URDF = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"


def test_doosan_zyz_roundtrip_and_gimbal_lock():
    for pose in (
        [420.0, -100.0, 220.0, 0.0, 180.0, 0.0],
        [480.0, 0.0, 380.0, 0.0, 135.0, 0.0],
        [365.0, 85.0, 180.0, 25.0, 175.0, -40.0],
    ):
        T = doosan_zyz_to_matrix(pose)
        recovered = matrix_to_doosan_zyz(T, cur_zyz_deg=pose[3:6])
        T2 = doosan_zyz_to_matrix(recovered)
        assert np.allclose(T[:3, 3], T2[:3, 3], atol=1e-6)
        assert np.allclose(T[:3, :3], T2[:3, :3], atol=1e-5)


def test_link6_tcp_222mm_matches_zones_lookout():
    kin = M0609Kinematics(URDF, tcp_z_offset_m=0.222, end_link="link_6")
    q_lookout = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    T = kin.fk_tcp(q_lookout)
    # zones.yaml documents TCP Z ~= 297 mm at lookout_joints_deg
    z_mm = float(T[2, 3]) * 1000.0
    assert 290.0 <= z_mm <= 305.0, f"Unexpected lookout TCP Z={z_mm:.1f} mm"
    # +Z_tcp points straight down (-Z world)
    assert T[2, 2] < -0.999


def test_cartesian_and_joint_trajectory_planning():
    kin = M0609Kinematics(URDF, tcp_z_offset_m=0.222, end_link="link_6")
    q0 = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    q1 = np.radians([10.0, 5.0, 75.0, 0.0, 100.0, 10.0])
    jwps = plan_joint_trajectory(q0, q1, vel_deg_s=30.0, rate_hz=50.0)
    assert len(jwps) >= 10
    assert np.allclose(jwps[-1], q1, atol=1e-6)

    # Plan straight-line descent to mug pre-grasp (365, 85, 250 mm)
    T_goal = doosan_zyz_to_matrix([365.0, 85.0, 250.0, 0.0, 180.0, 0.0])
    cwps = plan_cartesian_trajectory(kin, q0, T_goal, vel_mm_s=50.0, rate_hz=50.0)
    assert cwps is not None and len(cwps) >= 5
    T_end = kin.fk_tcp(cwps[-1])
    pos_err_mm = float(np.linalg.norm(T_end[:3, 3] - T_goal[:3, 3])) * 1000.0
    assert pos_err_mm < 2.0, f"Cartesian end pos error too high: {pos_err_mm:.2f} mm"
