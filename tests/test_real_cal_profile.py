"""Consistency checks for the 2026-12-30 real-HW calibrated Isaac Sim profile."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_YAML = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i_real.yaml"


def test_real_profile_camera_pinhole_and_hand_eye_contract() -> None:
    cfg = yaml.safe_load(REAL_YAML.read_text(encoding="utf-8"))
    cam = cfg["camera"]
    fx = cam["intrinsics_px"]["fx"]
    fy = cam["intrinsics_px"]["fy"]
    w, h = cam["width"], cam["height"]

    hfov_expected = math.degrees(2.0 * math.atan(w / (2.0 * fx)))
    vfov_expected = math.degrees(2.0 * math.atan(h / (2.0 * fy)))
    hfov_usd = math.degrees(2.0 * math.atan(cam["horizontal_aperture_mm"] / (2.0 * cam["focal_length_mm"])))
    vfov_usd = math.degrees(2.0 * math.atan(cam["vertical_aperture_mm"] / (2.0 * cam["focal_length_mm"])))

    assert hfov_usd == pytest.approx(hfov_expected, abs=0.05)
    assert vfov_usd == pytest.approx(vfov_expected, abs=0.05)
    assert len(cam["offset_xyz_m"]) == 3
    assert len(cam["rotate_xyz_deg"]) == 3
    assert cam["hand_eye_park_summary"]["board_origin_std_park_mm"] < cam["hand_eye_park_summary"]["board_origin_std_urdf_mm"]


def test_real_profile_tcp_rg2_and_dynamics_bounds() -> None:
    cfg = yaml.safe_load(REAL_YAML.read_text(encoding="utf-8"))
    robot = cfg["robot"]
    assert robot["closed_tip_minus_tcp_m"] == pytest.approx(
        robot["rg2_closed_1p4mm_tip_z_m"] - robot["tcp_z_offset_m"], abs=1e-4
    )
    assert robot["arm_dynamics"]["cmd_to_actual_lag_s"] >= robot["arm_dynamics"]["cmd_to_target_lag_s"] > 0.0

    grip = cfg["gripper"]
    open_v = grip["empty_mid_speed_by_force_m_s"]["open"]
    close_v = grip["empty_mid_speed_by_force_m_s"]["close"]
    assert open_v["10N"] < open_v["20N"] < open_v["40N"]
    assert close_v["10N"] < close_v["20N"] < close_v["40N"]
    assert grip["rigid_compliance"]["estimated_pad_stiffness_n_per_m"] > 10000.0

    dr = cfg["physics_dr_bounds"]
    assert dr["table_mu_kinetic"][1] <= dr["table_mu_static"][1]
    assert cfg["ft_sensor"]["vertical_touch_stiffness_n_per_m"] == pytest.approx(32000.0)
