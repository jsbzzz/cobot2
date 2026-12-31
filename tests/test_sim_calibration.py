"""Unit tests for pure-Python Real-to-Sim calibration helpers (`sim/sim_calibration.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.sim_calibration import (
    CommandDelayBuffer,
    DEFAULT_FLOOR_MU,
    DEFAULT_GRIP_MU,
    DEFAULT_RG2_SPEED_RAD_S,
    compute_arm_delay_ticks,
    resolve_arm_delay_seconds,
    resolve_physics_material_params,
    resolve_rg2_max_step_rad,
    step_toward_target,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_resolve_physics_material_params_legacy_real_and_override() -> None:
    # Legacy config falls back to historical defaults.
    legacy = resolve_physics_material_params({}, {})
    assert (legacy.floor_static_mu, legacy.floor_dynamic_mu) == DEFAULT_FLOOR_MU
    assert (legacy.grip_static_mu, legacy.grip_dynamic_mu) == DEFAULT_GRIP_MU

    # Real calibrated profile resolves DR midpoints (0.75, 0.525).
    real_cfg = yaml.safe_load((REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i_real.yaml").read_text())
    real_p = resolve_physics_material_params(real_cfg, {})
    assert real_p.floor_static_mu == pytest.approx(0.75, abs=1e-4)
    assert real_p.floor_dynamic_mu == pytest.approx(0.525, abs=1e-4)

    # Explicit scene override takes precedence.
    ov = resolve_physics_material_params(
        real_cfg, {"physics": {"table_mu_static": 0.42, "table_mu_kinetic": 0.31}}
    )
    assert ov.floor_static_mu == pytest.approx(0.42)
    assert ov.floor_dynamic_mu == pytest.approx(0.31)


def test_arm_delay_buffer_latency_reset_and_validation() -> None:
    real_cfg = yaml.safe_load((REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i_real.yaml").read_text())
    delay_s = resolve_arm_delay_seconds(real_cfg)
    assert delay_s == pytest.approx(0.170)
    assert resolve_arm_delay_seconds({}) == 0.0
    assert resolve_arm_delay_seconds(real_cfg, cli_override_s=0.0) == 0.0

    ticks = compute_arm_delay_ticks(delay_s, sim_hz=60.0)
    assert ticks == 10

    # Zero-delay pass-through
    zbuf = CommandDelayBuffer(0, [0.0, 0.0])
    assert np.allclose(zbuf.push_and_pop([1.0, 2.0]), [1.0, 2.0])

    # Cycle 1 -> Reset -> Cycle 2 (no stale command leakage)
    q0 = np.array([0.0, 0.0])
    q1 = np.array([1.0, -1.0])
    buf = CommandDelayBuffer(3, q0)
    assert np.allclose(buf.push_and_pop(q1), q0)
    assert np.allclose(buf.push_and_pop(q1), q0)
    assert np.allclose(buf.push_and_pop(q1), q0)
    assert np.allclose(buf.push_and_pop(q1), q1)

    buf.reset(q0)
    assert np.allclose(buf.push_and_pop(q0), q0)
    assert np.allclose(buf.push_and_pop(q0), q0)

    with pytest.raises(ValueError):
        buf.push_and_pop([float("nan"), 0.0])


def test_rg2_velocity_ramp_and_step_toward_target() -> None:
    real_cfg = yaml.safe_load((REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i_real.yaml").read_text())
    step_real = resolve_rg2_max_step_rad(real_cfg, sim_hz=60.0)
    # 0.0420 m/s * 13.5 rad/m / 60 Hz = 0.00945 rad/tick (~0.095 rad / 0.1s vs legacy 0.927 rad snap)
    assert step_real == pytest.approx(0.00945, abs=1e-4)
    step_default = resolve_rg2_max_step_rad({}, sim_hz=60.0)
    assert step_default == pytest.approx(DEFAULT_RG2_SPEED_RAD_S / 60.0, abs=1e-5)
    assert resolve_rg2_max_step_rad(real_cfg, sim_hz=60.0, cli_override_rad_s=0.0) == 0.0

    # Multi-tick ramp from open (-0.55) to closed (+0.65) stays strictly bounded per tick
    cur = np.array([-0.55, 0.55])
    tgt = np.array([0.65, -0.65])
    ticks = 0
    while ticks < 200:
        nxt, moved = step_toward_target(cur, tgt, step_real)
        assert float(np.max(np.abs(nxt - cur))) <= step_real + 1e-9
        cur = nxt
        ticks += 1
        if not moved:
            break
    assert np.allclose(cur, tgt, atol=1e-5)
    # 1.20 rad / 0.00945 rad/tick ~= 127 ticks (+1 settle check)
    assert 120 <= ticks <= 135

    # Disable ramp (max_step_rad=0) snaps immediately; NaN rejected
    snap, moved_snap = step_toward_target([-0.5], [0.5], 0.0)
    assert moved_snap is True and np.allclose(snap, [0.5])
    with pytest.raises(ValueError):
        step_toward_target([0.0], [float("nan")], 0.01)
