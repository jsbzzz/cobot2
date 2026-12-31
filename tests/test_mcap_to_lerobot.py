"""Pure-Python unit tests for `data_gen/mcap_sync.py` (MCAP -> `.npz` -> LeRobot Stage 0)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from data_gen.mcap_sync import (
    SyncConfig,
    causal_latest_at,
    parse_episode_meta,
    resample_episode_streams,
)


def _make_streams(
    *,
    duration_s: float = 2.0,
    rate_hz: float = 50.0,
    t0_ns: int = 1_000_000_000,
    include_wrist: bool = True,
    force_xyz: tuple[float, float, float] = (0.1, -0.2, 0.3),
):
    n = int(round(duration_s * rate_hz)) + 1
    dt_ns = int(round(1e9 / rate_hz))
    arm = []
    rg2 = []
    tcp = []
    frc = []
    wrist = []
    for i in range(n):
        t = t0_ns + i * dt_ns
        arm.append((t, [float(i), -10.0, 90.0, 0.0, 90.0, 15.0]))
        rg2.append((t, 0.25 + 0.001 * i))
        tcp.append((t, [400.0 + i, -50.0, 200.0, 0.0, 180.0, 90.0]))
        frc.append((t, list(force_xyz)))
        if include_wrist and i % 5 == 0:  # 10 Hz images
            wrist.append((t, np.full((8, 12, 3), i % 255, dtype=np.uint8)))
    events = [
        (t0_ns, {"phase": "APPROACH", "event": "task_start", "holding_object": False}),
        (t0_ns + int(0.5e9), {"phase": "DESCEND", "event": "phase_change", "holding_object": False}),
        (t0_ns + int(1.0e9), {"phase": "GRASP", "event": "phase_change", "holding_object": True}),
        (t0_ns + int(1.5e9), {"phase": "LIFT", "event": "phase_change", "holding_object": True}),
        (t0_ns + int(duration_s * 1e9), {"phase": "RETREAT", "event": "task_succeeded", "holding_object": False}),
    ]
    return arm, rg2, tcp, frc, wrist, events


def test_parse_episode_meta_units_fallback_and_event_ordering():
    ctx = {
        "task_id": "t-001",
        "action": "place_at",
        "environment": "gazebo",
        "target": {"name": "banana", "from": "rgbd_click_local_antipodal", "base_mm": [350.0, 80.0, 150.0]},
        "destination": {"zone": "place_default"},
    }
    # Deliberately supply terminal events out of order (succeeded is later than transient failure)
    events = [
        (2_000, {"event": "task_succeeded", "phase": "RETREAT"}),
        (1_000, {"event": "task_failed", "phase": "GRASP", "detail": {"error_code": "GRASP_MISSED"}}),
    ]
    meta = parse_episode_meta(ctx, events, zones_pose_mm={"place_default": [420.0, 200.0, 160.0, 0.0, 180.0, 0.0]})

    assert meta.status == "SUCCEEDED"
    assert meta.error_code == ""
    assert meta.action == "PLACE_AT"
    assert meta.target_source == "rgbd_click_local_antipodal"
    assert meta.instruction == "pick up the banana and place it at the target position"
    assert meta.target_base_m == pytest.approx((0.35, 0.08, 0.15))
    assert meta.goal_base_m == pytest.approx((0.42, 0.20, 0.16))
    assert meta.env_state10.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.42, 0.20, 0.16, 0.35, 0.08, 0.15])

    ctx_utt = dict(ctx, raw_utterance="바나나를 오른쪽으로 옮겨줘")
    events_fail = [(1_000, {"event": "task_failed", "detail": {"error_code": "SHORT_STOP"}})]
    meta_fail = parse_episode_meta(ctx_utt, events_fail)
    assert meta_fail.instruction == "바나나를 오른쪽으로 옮겨줘"
    assert meta_fail.status == "FAILED"
    assert meta_fail.error_code == "SHORT_STOP"

    meta_cancel = parse_episode_meta(ctx, [(1_000, {"event": "task_canceled"})])
    assert meta_cancel.status == "CANCELED"
    assert meta_cancel.error_code == "CANCELED"


def test_causal_latest_at_rejects_future_and_stale():
    ts = [100, 200, 300]
    vals = ["a", "b", "c"]
    assert causal_latest_at(ts, vals, 99, max_age_ns=50) is None
    assert causal_latest_at(ts, vals, 100, max_age_ns=50) == "a"
    assert causal_latest_at(ts, vals, 150, max_age_ns=50) == "a"
    assert causal_latest_at(ts, vals, 151, max_age_ns=50) is None
    assert causal_latest_at(ts, vals, 299, max_age_ns=200) == "b"
    assert causal_latest_at(ts, vals, 350, max_age_ns=-1) == "c"


def test_resample_unit_conversions_and_episode_isolation():
    arm, rg2, tcp, frc, wrist, events = _make_streams(duration_s=2.0)
    meta = parse_episode_meta({"action": "PLACE_AT", "target": {"name": "banana", "base_mm": [300, 0, 100]}}, events)
    cfg = SyncConfig(fps=10.0, min_frames=10, require_wrist_image=True)

    ep1 = resample_episode_streams(
        meta=meta,
        events=events,
        arm_joints_deg=arm,
        rg2_joints_rad=rg2,
        tcp_poses_mm_deg=tcp,
        ext_forces_n=frc,
        wrist_frames=wrist,
        cfg=cfg,
    )
    assert ep1.drop_reason == ""
    assert ep1.state.shape == (21, 7)
    assert ep1.action.shape == (21, 7)
    assert ep1.wrist_rgb is not None and ep1.wrist_rgb.shape == (21, 8, 12, 3)
    assert ep1.timestamp[0] == pytest.approx(0.0)
    assert ep1.timestamp[-1] == pytest.approx(2.0, abs=1e-5)

    # Exact SI conversion check on frame 0
    assert ep1.state[0, 0] == pytest.approx(0.0)
    assert ep1.state[0, 1] == pytest.approx(math.radians(-10.0), abs=1e-5)
    assert ep1.state[0, 2] == pytest.approx(math.radians(90.0), abs=1e-5)
    assert ep1.state[0, 6] == pytest.approx(0.25, abs=1e-6)
    assert ep1.tcp_pose[0, :3].tolist() == pytest.approx([0.400, -0.050, 0.200], abs=1e-5)
    assert ep1.tcp_pose[0, 4:] .tolist() == pytest.approx([math.radians(180.0), math.radians(90.0)], abs=1e-5)
    assert np.allclose(ep1.action[:-1], ep1.state[1:])
    assert np.allclose(ep1.action[-1], ep1.state[-1])
    assert set(ep1.phase_vocab) == {"APPROACH", "DESCEND", "GRASP", "LIFT", "RETREAT"}

    # Cycle 2 isolation: second episode with shifted values must not leak ep1 data
    arm2, rg2_2, tcp2, frc2, wrist2, events2 = _make_streams(
        duration_s=1.5, t0_ns=9_000_000_000, force_xyz=(1.0, 0.0, 0.0)
    )
    meta2 = parse_episode_meta({"action": "HANDOVER", "target": {"name": "mug", "base_mm": [400, 100, 120]}}, events2)
    ep2 = resample_episode_streams(
        meta=meta2,
        events=events2,
        arm_joints_deg=arm2,
        rg2_joints_rad=rg2_2,
        tcp_poses_mm_deg=tcp2,
        ext_forces_n=frc2,
        wrist_frames=wrist2,
        cfg=SyncConfig(fps=10.0, min_frames=10, require_wrist_image=True),
    )
    assert ep2.drop_reason == ""
    assert ep2.meta.action == "HANDOVER"
    assert ep2.state.shape[0] == 16
    assert ep2.timestamp[0] == pytest.approx(0.0)
    assert ep2.ext_force[0, 0] == pytest.approx(1.0)
    assert meta.max_force_n == pytest.approx(math.sqrt(0.01 + 0.04 + 0.09), abs=1e-3)


def test_resample_phase_slicing_starts_at_zero():
    arm, rg2, tcp, frc, wrist, events = _make_streams(duration_s=2.0)
    meta = parse_episode_meta({"action": "PLACE_AT"}, events)
    ep = resample_episode_streams(
        meta=meta,
        events=events,
        arm_joints_deg=arm,
        rg2_joints_rad=rg2,
        tcp_poses_mm_deg=tcp,
        ext_forces_n=frc,
        wrist_frames=wrist,
        cfg=SyncConfig(fps=10.0, min_frames=5, phases=("GRASP", "LIFT")),
    )
    assert ep.drop_reason == ""
    assert set(ep.phase_vocab) == {"GRASP", "LIFT"}
    assert ep.timestamp[0] == pytest.approx(0.0)
    assert bool(ep.holding.all()) is True
    assert ep.state.shape[0] == 10


@pytest.mark.parametrize(
    ("kwargs", "expected_prefix"),
    [
        ({"status": "FAILED", "error_code": "GRASP_MISSED"}, "STATUS_FAILED(GRASP_MISSED)"),
        ({"force_xyz": (0.0, 0.0, 40.0), "max_force_n": 30.0}, "FORCE_EXCEEDED"),
        ({"min_frames": 50}, "TOO_FEW_FRAMES"),
        ({"include_wrist": False, "require_wrist_image": True}, "NO_WRIST_IMAGES"),
        ({"inject_nan": True}, "NON_FINITE_STATE"),
    ],
)
def test_resample_quality_gates_drop_bad_episodes(kwargs, expected_prefix):
    arm, rg2, tcp, frc, wrist, events = _make_streams(
        duration_s=1.2,
        include_wrist=kwargs.get("include_wrist", True),
        force_xyz=kwargs.get("force_xyz", (0.1, 0.0, 0.0)),
    )
    if kwargs.get("inject_nan"):
        t_nan, q_nan = arm[5]
        arm[5] = (t_nan, [float("nan")] + list(q_nan[1:]))

    meta = parse_episode_meta({"action": "PLACE_AT"}, events)
    if "status" in kwargs:
        meta.status = kwargs["status"]
        meta.error_code = kwargs.get("error_code", "")

    ep = resample_episode_streams(
        meta=meta,
        events=events,
        arm_joints_deg=arm,
        rg2_joints_rad=rg2,
        tcp_poses_mm_deg=tcp,
        ext_forces_n=frc,
        wrist_frames=wrist,
        cfg=SyncConfig(
            fps=10.0,
            min_frames=kwargs.get("min_frames", 5),
            only_succeeded=True,
            require_wrist_image=kwargs.get("require_wrist_image", True),
            max_force_n=kwargs.get("max_force_n", 0.0),
        ),
    )
    assert ep.drop_reason.startswith(expected_prefix), ep.drop_reason
    assert ep.state.shape[0] == 0
