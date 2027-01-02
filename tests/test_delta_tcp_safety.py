"""Unit tests for shared DeltaTcpSafetyWrapper physical guards (squeeze cap, surface min-Z, reset)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from data_gen.delta_tcp_safety import DeltaTcpSafetyWrapper, ServoSafetyConfig
from sim.kinematics import M0609Kinematics


def _make_kin() -> M0609Kinematics:
    urdf = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
    return M0609Kinematics(urdf, tcp_z_offset_m=0.21043, end_link="link_6")


def test_rg2_squeeze_clamp_prevents_over_squeeze_and_windup() -> None:
    kin = _make_kin()
    wrapper = DeltaTcpSafetyWrapper(
        kin,
        ServoSafetyConfig(action_frame="tcp_local", max_rg2_squeeze_rad=0.18, max_rg2_step_rad=0.06),
    )
    q0 = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    rg2_stalled = -0.17  # e.g. potted_meat_can width stalled on object
    wrapper.reset(rg2_stalled)

    # Repeatedly command aggressive close (+0.50 rad) while actual finger stays stalled at -0.17
    act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50], dtype=np.float64)
    res = None
    for _ in range(15):
        res = wrapper.step(act, q0, rg2_stalled)
        assert res.ok
        assert res.rg2_cmd_rad <= rg2_stalled + 0.18 + 1e-9
    assert res is not None
    assert abs(res.rg2_cmd_rad - (rg2_stalled + 0.18)) < 1e-6
    assert "RG2_SQUEEZE_CLAMP" in res.clamped_flags

    # Opening immediately reverses without windup lag
    res_open = wrapper.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.30]), q0, rg2_stalled)
    assert res_open.rg2_cmd_rad < res.rg2_cmd_rad


def test_surface_min_z_override_blocks_table_penetration_but_allows_lift() -> None:
    kin = _make_kin()
    wrapper = DeltaTcpSafetyWrapper(kin, ServoSafetyConfig(action_frame="base"))
    q0 = np.radians([0.0, 10.0, 95.0, 0.0, 75.0, 0.0])
    T0 = kin.fk_tcp(q0)
    z0 = float(T0[2, 3])
    min_z = z0 - 0.005  # surface guard 5 mm below current TCP

    # Command 20 mm downward -> clamped at min_z with SURFACE_Z_CLAMP
    res_dn = wrapper.step(np.array([0.0, 0.0, -0.020, 0.0, 0.0, 0.0, 0.0]), q0, 0.0, min_z_override_m=min_z)
    assert res_dn.ok
    assert res_dn.p_target_m[2] >= min_z - 1e-9
    assert "SURFACE_Z_CLAMP" in res_dn.clamped_flags

    # Command 15 mm upward -> allowed freely without SURFACE_Z_CLAMP
    res_up = wrapper.step(np.array([0.0, 0.0, +0.015, 0.0, 0.0, 0.0, 0.0]), q0, 0.0, min_z_override_m=min_z)
    assert res_up.ok
    assert res_up.p_target_m[2] > z0 + 0.010
    assert "SURFACE_Z_CLAMP" not in res_up.clamped_flags


def test_non_finite_and_reset_isolation() -> None:
    kin = _make_kin()
    wrapper = DeltaTcpSafetyWrapper(
        kin,
        ServoSafetyConfig(action_frame="tcp_local", max_rg2_squeeze_rad=0.18),
    )
    q0 = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])

    # Cycle 1: push rg2 command positive, then inject NaN
    wrapper.reset(-0.30)
    _ = wrapper.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50]), q0, 0.0)
    bad = wrapper.step(np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), q0, 0.0)
    assert not bad.ok
    assert "NON_FINITE_HOLD" in bad.clamped_flags

    # Reset -> Cycle 2 starts cleanly from new rg2_init without Cycle 1 bleed
    wrapper.reset(-0.40)
    r2 = wrapper.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.40]), q0, -0.40)
    assert r2.ok
    assert abs(r2.rg2_cmd_rad - (-0.40)) < 1e-6
