"""Unit tests for shared pure-NumPy `action_space.py` and `delta_tcp_safety.py`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from data_gen.action_space import (
    action_names_for,
    apply_delta_tcp_local_to_pose,
    apply_delta_tcp_to_pose,
    compute_actions,
    compute_delta_tcp6,
    compute_delta_tcp_local6,
    rotmat_to_rotvec,
    rotmat_to_zyz_rad,
    rotvec_to_rotmat,
    zyz_rad_to_rotmat,
)
from data_gen.delta_tcp_safety import DeltaTcpSafetyWrapper, ServoSafetyConfig
from sim.kinematics import M0609Kinematics

URDF_PATH = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"


def _make_kin() -> M0609Kinematics:
    return M0609Kinematics(URDF_PATH, tcp_z_offset_m=0.21043, end_link="link_6")


def test_zyz_and_rotvec_roundtrip_including_gimbal_lock():
    for a_deg, b_deg, c_deg in [(25.0, 145.0, -40.0), (10.0, 180.0, 0.0), (-30.0, 0.0, 0.0), (179.0, 179.5, -175.0)]:
        R = zyz_rad_to_rotmat(math.radians(a_deg), math.radians(b_deg), math.radians(c_deg))
        a2, b2, c2 = rotmat_to_zyz_rad(R)
        R2 = zyz_rad_to_rotmat(a2, b2, c2)
        assert np.allclose(R, R2, atol=1e-6)
        rv = rotmat_to_rotvec(R)
        assert np.allclose(R, rotvec_to_rotmat(rv), atol=1e-6)


def test_delta_tcp_avoids_euler_wrap_discontinuity():
    # A wraps from +179 deg -> -179 deg (true rotation delta is only ~2 deg, not -358 deg)
    p0 = np.array([0.40, 0.00, 0.25, math.radians(179.0), math.radians(179.0), 0.0])
    p1 = np.array([0.41, -0.005, 0.24, math.radians(-179.0), math.radians(179.0), 0.0])
    d = compute_delta_tcp6(p0, p1)
    assert np.allclose(d[:3], [0.01, -0.005, -0.01], atol=1e-9)
    assert float(np.linalg.norm(d[3:6])) < math.radians(2.5)

    R0 = zyz_rad_to_rotmat(p0[3], p0[4], p0[5])
    R1 = zyz_rad_to_rotmat(p1[3], p1[4], p1[5])
    p_rec, R_rec = apply_delta_tcp_to_pose(p0[:3], R0, d)
    assert np.allclose(p_rec, p1[:3], atol=1e-7)
    assert np.allclose(R_rec, R1, atol=1e-7)


def test_compute_actions_all_spaces_and_names():
    st = np.array([
        [0.0, 0.1, 0.2, 0.0, 1.0, 0.0, 0.5],
        [0.1, 0.1, 0.3, 0.0, 1.0, 0.1, 0.3],
        [0.2, 0.2, 0.3, 0.0, 1.0, 0.1, 0.1],
    ], dtype=np.float32)
    tcp = np.array([
        [0.30, 0.00, 0.30, 0.0, math.pi, 0.0],
        [0.31, 0.01, 0.29, 0.0, math.pi, 0.05],
        [0.32, 0.01, 0.28, 0.0, math.pi, 0.05],
    ], dtype=np.float32)

    assert len(action_names_for("abs_q")) == 7
    assert len(action_names_for("delta_q")) == 7
    assert len(action_names_for("delta_tcp")) == 7

    a_abs = compute_actions(st, tcp, "abs_q")
    assert np.allclose(a_abs[0], st[1]) and np.allclose(a_abs[-1], st[-1])

    a_dq = compute_actions(st, tcp, "delta_q")
    assert np.allclose(a_dq[0, :6], [0.1, 0.0, 0.1, 0.0, 0.0, 0.1], atol=1e-6)
    assert a_dq[0, 6] == pytest.approx(0.3)
    assert np.allclose(a_dq[-1, :6], 0.0)

    a_dtcp = compute_actions(st, tcp, "delta_tcp")
    assert np.allclose(a_dtcp[0, :3], [0.01, 0.01, -0.01], atol=1e-6)
    assert a_dtcp[0, 6] == pytest.approx(0.3)
    assert np.allclose(a_dtcp[-1, :6], 0.0)


def test_safety_wrapper_clamps_nan_oversize_workspace_rg2_and_resets():
    kin = _make_kin()
    cfg = ServoSafetyConfig(max_lin_step_m=0.02, max_rot_step_rad=0.20, max_rg2_step_rad=0.05)
    wrap = DeltaTcpSafetyWrapper(kin, cfg)
    q_lookout = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])

    # 1) NaN input -> hold measured pose safely
    res_nan = wrap.step(np.array([float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), q_lookout, 0.2)
    assert res_nan.ok is False and "NON_FINITE_HOLD" in res_nan.clamped_flags
    assert np.allclose(res_nan.q_cmd_rad, q_lookout)

    # 2) Oversized linear + rotation + RG2 jump -> clamped cleanly
    wrap.reset(rg2_init_rad=0.20)
    res_big = wrap.step(np.array([0.20, 0.0, 0.0, 0.0, 0.0, 1.0, -0.50]), q_lookout, 0.20)
    assert res_big.ok is True
    assert "LIN_CLAMP" in res_big.clamped_flags
    assert "ROT_CLAMP" in res_big.clamped_flags
    assert "RG2_RATE_CLAMP" in res_big.clamped_flags
    assert res_big.rg2_cmd_rad == pytest.approx(0.15, abs=1e-6)

    # 3) Floor workspace guard (below min_z=0.031 m)
    q_low = np.radians([0.0, 25.0, 105.0, 0.0, 50.0, 0.0])
    T_low = kin.fk_tcp(q_low)
    dz_floor = -float(T_low[2, 3])  # push straight to z=0
    wrap.reset(rg2_init_rad=0.0)
    res_ws = wrap.step(np.array([0.0, 0.0, dz_floor, 0.0, 0.0, 0.0, 0.0]), q_low, 0.0)
    assert "WORKSPACE_CLAMP" in res_ws.clamped_flags or res_ws.p_target_m[2] >= cfg.workspace_min_m[2] - 1e-6

    # 4) Cycle 2 reset isolation: gripper memory resets cleanly
    wrap.reset(rg2_init_rad=-0.40)
    res_c2 = wrap.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.40]), q_lookout, -0.40)
    assert res_c2.rg2_cmd_rad == pytest.approx(-0.40, abs=1e-6)
    assert "RG2_RATE_CLAMP" not in res_c2.clamped_flags


def test_radial_workspace_allows_rear_and_clamps_ring():
    """Rear scenes (e.g. azp120 X<0) must pass unclamped; r<0.12 and r>0.78 must clamp."""
    kin = _make_kin()
    cfg = ServoSafetyConfig(max_lin_step_m=0.05)
    wrap = DeltaTcpSafetyWrapper(kin, cfg)

    # Rear-left pose similar to azp120 (J1 = +140 deg -> X < 0, r ~ 0.45 m)
    q_rear = np.radians([140.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    T_rear = kin.fk_tcp(q_rear)
    assert float(T_rear[0, 3]) < -0.10
    res_rear = wrap.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), q_rear, 0.0)
    assert "WORKSPACE_CLAMP" not in res_rear.clamped_flags
    assert res_rear.p_target_m[0] == pytest.approx(float(T_rear[0, 3]), abs=1e-5)

    # Legacy Cartesian box rejects the same rear pose
    wrap_box = DeltaTcpSafetyWrapper(kin, ServoSafetyConfig(use_radial_workspace=False))
    res_box = wrap_box.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), q_rear, 0.0)
    assert "WORKSPACE_CLAMP" in res_box.clamped_flags
    assert res_box.p_target_m[0] == pytest.approx(0.12, abs=1e-5)

    # Outer radius clamp (r > 0.78 m)
    q_far = np.radians([0.0, 35.0, 35.0, 0.0, 40.0, 0.0])
    res_far = wrap.step(np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), q_far, 0.0)
    assert math.hypot(float(res_far.p_target_m[0]), float(res_far.p_target_m[1])) <= cfg.workspace_max_radius_m + 1e-6


def test_delta_tcp_local_invariant_to_tilt_and_roundtrips():
    """Straight motion along gripper +Z must always encode to `[0, 0, +d, 0, 0, 0]` in TCP frame."""
    for a_deg, b_deg, c_deg in [(0.0, 180.0, 0.0), (25.0, 153.6, -15.0), (-40.0, 120.0, 30.0), (15.0, 95.0, 10.0)]:
        a0, b0, c0 = math.radians(a_deg), math.radians(b_deg), math.radians(c_deg)
        R0 = zyz_rad_to_rotmat(a0, b0, c0)
        p0 = np.array([0.42, -0.05, 0.30, a0, b0, c0])
        step_m = 0.003
        p1_xyz = p0[:3] + R0[:, 2] * step_m
        d_rot = rotvec_to_rotmat(np.array([0.02, -0.01, 0.03]))
        R1 = R0 @ d_rot
        a1, b1, c1 = rotmat_to_zyz_rad(R1)
        p1 = np.array([p1_xyz[0], p1_xyz[1], p1_xyz[2], a1, b1, c1])

        d_loc = compute_delta_tcp_local6(p0, p1)
        assert np.allclose(d_loc[:3], [0.0, 0.0, step_m], atol=1e-7)
        assert np.allclose(d_loc[3:6], [0.02, -0.01, 0.03], atol=1e-6)
        p_rec, R_rec = apply_delta_tcp_local_to_pose(p0[:3], R0, d_loc)
        assert np.allclose(p_rec, p1[:3], atol=1e-7)
        assert np.allclose(R_rec, R1, atol=1e-7)

    # Safety wrapper with action_frame='tcp_local' moves along FK TCP +Z axis
    kin = _make_kin()
    wrap = DeltaTcpSafetyWrapper(kin, ServoSafetyConfig(action_frame="tcp_local"))
    q0 = np.radians([10.0, 5.0, 95.0, 0.0, 60.0, -10.0])  # tilted gripper
    T0 = kin.fk_tcp(q0)
    wrap.reset(0.0)
    res = wrap.step(np.array([0.0, 0.0, 0.005, 0.0, 0.0, 0.0, 0.0]), q0, 0.0)
    assert res.ok is True
    assert np.allclose(res.p_target_m - T0[:3, 3], T0[:3, 2] * 0.005, atol=1e-7)
    assert len(action_names_for("delta_tcp_local")) == 7



def test_safety_wrapper_adaptive_damping_near_j5_singularity():
    kin = _make_kin()
    cfg = ServoSafetyConfig()
    wrap = DeltaTcpSafetyWrapper(kin, cfg)
    q_sing = np.radians([0.0, 10.0, 70.0, 0.0, 1.5, 0.0])  # j5 = 1.5 deg (near wrist singularity)
    res = wrap.step(np.array([0.0, 0.015, 0.0, 0.0, 0.05, 0.0, 0.0]), q_sing, 0.0)
    assert res.ok is True
    assert "SINGULARITY_DAMPED" in res.clamped_flags
    assert res.damping_used > cfg.damping_nominal * 3.0
    assert float(np.max(np.abs(res.q_cmd_rad - q_sing))) <= cfg.max_joint_step_rad + 1e-9
