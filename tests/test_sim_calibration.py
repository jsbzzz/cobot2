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
    compute_arm_delay_ticks,
    resolve_arm_delay_seconds,
    resolve_physics_material_params,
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
