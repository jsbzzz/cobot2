"""Unit tests for `data_gen/episode_quality.py` (Phase C strict quality gates & bucket quotas)."""

from __future__ import annotations

import numpy as np
import pytest

from data_gen.episode_quality import (
    BucketQuotaTracker,
    EpisodeOutcomeInput,
    QualityThresholds,
    check_instruction_goal_consistency,
    compute_sustained_force_duration_s,
    evaluate_episode_quality,
    extract_sensor_outcome,
    resolve_force_limit_n,
)


def test_place_gate_rejects_hovering_tilted_unsettled_unreleased_and_collateral():
    good = EpisodeOutcomeInput(
        action="PLACE_AT",
        status="SUCCEEDED",
        instruction="pick up the banana and place it at the target position",
        target_base_m=(0.35, 0.08, 0.14),
        goal_base_m=(0.42, 0.20, 0.16),
        target_after_m=(0.418, 0.204, 0.136),
        expected_rest_z_m=0.136,
        tilt_deg=4.0,
        final_speed_m_s=0.002,
        collateral_max_disp_m=0.005,
        final_grip_width_m=0.080,
        pre_release_holding=True,
        release_delta_rg2_rad=0.35,
        holding_at_end=False,
        peak_force_n=14.0,
    )
    assert evaluate_episode_quality(good).accepted is True

    hovering = EpisodeOutcomeInput(**{**good.__dict__, "target_after_m": (0.42, 0.20, 0.22)})
    v_hov = evaluate_episode_quality(hovering)
    assert not v_hov.accepted and any("GOAL_Z_ERR" in r for r in v_hov.reasons)

    tilted = EpisodeOutcomeInput(**{**good.__dict__, "tilt_deg": 62.0})
    v_tilt = evaluate_episode_quality(tilted)
    assert not v_tilt.accepted and any("OBJECT_TILTED" in r for r in v_tilt.reasons)

    unsettled = EpisodeOutcomeInput(**{**good.__dict__, "final_speed_m_s": 0.15})
    v_uns = evaluate_episode_quality(unsettled)
    assert not v_uns.accepted and any("OBJECT_NOT_SETTLED" in r for r in v_uns.reasons)

    collateral = EpisodeOutcomeInput(**{**good.__dict__, "collateral_max_disp_m": 0.09})
    v_col = evaluate_episode_quality(collateral)
    assert not v_col.accepted and any("COLLATERAL_MOVED" in r for r in v_col.reasons)

    not_released = EpisodeOutcomeInput(**{**good.__dict__, "holding_at_end": True, "release_delta_rg2_rad": 0.0})
    v_rel = evaluate_episode_quality(not_released)
    assert not v_rel.accepted and "STILL_HOLDING_AT_END" in v_rel.reasons


def test_handover_gate_blocks_round2_slip_defect_and_requires_3d_goal():
    # Good handover: holding retained until right before release within 3D sphere around user_handover
    good = EpisodeOutcomeInput(
        action="HANDOVER",
        status="SUCCEEDED",
        goal_base_m=(0.48, 0.0, 0.38),
        pre_release_tcp_m=(0.478, 0.004, 0.379),
        pre_release_holding=True,
        pre_release_grip_width_m=0.042,
        pre_release_rg2_rad=0.38,
        peak_force_n=16.5,
    )
    assert evaluate_episode_quality(good).accepted is True

    # Round 2 ep_0018/ep_0024 class: object slipped and stayed on drawer (no hold retained + far TCP)
    slipped = EpisodeOutcomeInput(
        action="HANDOVER",
        status="SUCCEEDED",
        goal_base_m=(0.48, 0.0, 0.38),
        pre_release_tcp_m=(0.35, 0.15, 0.22),
        pre_release_holding=False,
        pre_release_grip_width_m=0.002,
        pre_release_rg2_rad=0.82,
        peak_force_n=9.0,
    )
    v_slip = evaluate_episode_quality(slipped)
    assert not v_slip.accepted
    assert "HANDOVER_NO_GRASP_RETAINED" in v_slip.reasons
    assert any("HANDOVER_BAD_GRASP_WIDTH" in r for r in v_slip.reasons)
    assert any("HANDOVER_EMPTY_CLOSED_RG2" in r for r in v_slip.reasons)
    assert any("HANDOVER_3D_ERR" in r for r in v_slip.reasons)


def test_instruction_direction_consistency():
    ok, r = check_instruction_goal_consistency("move obstacle mug left", (0.40, 0.0, 0.12), (0.40, -0.10, 0.12))
    assert not ok and "left" in r
    ok, r = check_instruction_goal_consistency("move obstacle mug left", (0.40, 0.0, 0.12), (0.40, 0.10, 0.12))
    assert ok and r == ""
    ok, r = check_instruction_goal_consistency("컵을 오른쪽으로 옮겨줘", (0.40, 0.0, 0.12), (0.40, 0.08, 0.12))
    assert not ok and "right" in r
    ok, r = check_instruction_goal_consistency("move obstacle aside", (0.40, 0.0, 0.12), (0.405, 0.005, 0.12))
    assert not ok and "aside" in r


def test_extract_sensor_outcome_from_arrays():
    state = np.zeros((6, 7), dtype=np.float32)
    state[:, 6] = np.array([0.6, 0.38, 0.38, 0.38, 0.10, -0.40], dtype=np.float32)
    tcp = np.tile(np.array([0.48, 0.0, 0.38, 0.0, 2.35, 0.0], dtype=np.float32), (6, 1))
    holding = np.array([False, True, True, True, False, False])
    out = extract_sensor_outcome(
        action="HANDOVER",
        status="SUCCEEDED",
        error_code="",
        instruction="handover banana",
        target_base_m=(0.40, 0.10, 0.14),
        goal_base_m=(0.48, 0.0, 0.38),
        state=state,
        tcp_pose=tcp,
        holding=holding,
        peak_force_n=12.0,
    )
    assert out.pre_release_holding is True
    assert out.pre_release_tcp_m == pytest.approx((0.48, 0.0, 0.38))
    assert out.pre_release_rg2_rad == pytest.approx(0.38)
    assert out.release_delta_rg2_rad == pytest.approx(0.78)
    assert evaluate_episode_quality(out, QualityThresholds()).accepted is True


def test_extract_sensor_outcome_anchors_before_release_phase():
    # Mirrors real cobot2_control timing: `holding` remains True through RELEASE while RG2 opens.
    state = np.zeros((7, 7), dtype=np.float32)
    state[:, 6] = np.array([0.60, 0.35, 0.35, 0.15, 0.04, 0.02, 0.02], dtype=np.float32)
    tcp = np.tile(np.array([0.42, 0.20, 0.16, 0.0, 3.14, 0.0], dtype=np.float32), (7, 1))
    holding = np.array([False, True, True, True, True, False, False])
    phase_vocab = ("APPROACH", "DELIVER", "RELEASE", "RETREAT")
    phase_index = np.array([0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    out = extract_sensor_outcome(
        action="PLACE_AT",
        status="SUCCEEDED",
        error_code="",
        instruction="place banana",
        target_base_m=(0.35, 0.08, 0.14),
        goal_base_m=(0.42, 0.20, 0.16),
        state=state,
        tcp_pose=tcp,
        holding=holding,
        peak_force_n=14.0,
        phase_index=phase_index,
        phase_vocab=phase_vocab,
    )
    assert out.pre_release_rg2_rad == pytest.approx(0.35)
    assert out.release_delta_rg2_rad == pytest.approx(0.33)
    assert evaluate_episode_quality(out, QualityThresholds()).accepted is True


def test_two_stage_force_gate_and_object_action_overrides():
    th = QualityThresholds(
        max_force_n=50.0,
        sustained_force_n=35.0,
        sustained_duration_s=0.25,
        per_object_max_force_n={"fragile_glass": 22.0},
        per_action_max_force_n={"PRESS": 30.0},
    )
    assert resolve_force_limit_n(th, action="PLACE_AT", target_name="fragile_glass") == pytest.approx(22.0)
    assert resolve_force_limit_n(th, action="PRESS", target_name="call_button") == pytest.approx(30.0)
    assert resolve_force_limit_n(th, action="PLACE_AT", target_name="banana") == pytest.approx(50.0)

    # Single 1-frame 42 N spike (< 50 N hard limit, < 0.25 s sustained) is accepted for rigid objects
    dur_short, peak_short = compute_sustained_force_duration_s(
        [0.0, 0.1, 0.2, 0.3], [10.0, 42.0, 12.0, 10.0], 35.0
    )
    assert dur_short == pytest.approx(0.0) and peak_short == pytest.approx(42.0)
    v_ok = evaluate_episode_quality(
        EpisodeOutcomeInput(action="PLACE_AT", status="SUCCEEDED", target_name="banana", peak_force_n=42.0, sustained_exceed_duration_s=dur_short),
        th,
    )
    assert v_ok.accepted is True

    # Sustained 0.30 s above 35 N is rejected even when below 50 N hard-spike limit
    dur_long, _ = compute_sustained_force_duration_s(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [10.0, 38.0, 39.0, 38.5, 40.0, 10.0], 35.0
    )
    assert dur_long == pytest.approx(0.30)
    v_sus = evaluate_episode_quality(
        EpisodeOutcomeInput(action="PLACE_AT", status="SUCCEEDED", target_name="banana", peak_force_n=40.0, sustained_exceed_duration_s=dur_long),
        th,
    )
    assert not v_sus.accepted and any("SUSTAINED_FORCE_EXCEEDED" in r for r in v_sus.reasons)

    # Object override rejects fragile_glass at 25 N
    v_obj = evaluate_episode_quality(
        EpisodeOutcomeInput(action="PLACE_AT", status="SUCCEEDED", target_name="fragile_glass", peak_force_n=25.0),
        th,
    )
    assert not v_obj.accepted and any("FORCE_EXCEEDED" in r for r in v_obj.reasons)


def test_bucket_quota_tracker_balances_and_caps():
    tracker = BucketQuotaTracker(default_target=2)
    b_mustard = tracker.key("PLACE_AT", "mustard_bottle", "side")
    b_banana = tracker.key("PLACE_AT", "banana", "top")

    assert tracker.record(b_mustard, accepted=True) is True
    assert tracker.record(b_mustard, accepted=True) is True
    assert tracker.is_full(b_mustard) is True
    # 3rd mustard rejected by quota; next underrepresented picks banana
    assert tracker.record(b_mustard, accepted=True) is False
    assert tracker.record(b_banana, accepted=False, drop_reason="GOAL_Z_ERR") is False
    assert tracker.next_underrepresented([b_mustard, b_banana]) == b_banana
    assert tracker.record(b_banana, accepted=True) is True
    s = tracker.summary_dict()
    assert s["total_saved"] == 3
    assert s["drop_reasons"]["QUOTA_FULL"] == 1
    assert s["drop_reasons"]["GOAL_Z_ERR"] == 1
