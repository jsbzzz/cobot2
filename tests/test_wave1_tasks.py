"""Wave 1 `robot_tasks.py` · `bag_recorder.py` 단위 테스트 및 합동 Mock E2E 테스트.

실행 예:
  source /opt/ros/jazzy/setup.bash
  source ~/cobot2_ws/install/setup.bash
  pytest -v tests/test_wave1_tasks.py
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import List

import numpy as np
import pytest

from m0609_arm import ArmForceExceeded
from robot_tasks import (
    AllOf,
    AnyOf,
    ArmStep,
    Constraints,
    ControllerType,
    DestinationSpec,
    ExecutionEvent,
    ExecutionJitter,
    ExternalSignal,
    ForceExceed,
    GraspTarget,
    GripStep,
    HoldCurrent,
    ReachPose,
    StepObservation,
    TargetJoints,
    TargetPose,
    TaskCommand,
    TaskExecutor,
    TaskPhase,
    TaskStatus,
    Timeout,
    WorkspaceBounds,
    _FakeArmBackend,
    _FakeGripperBackend,
    apply_keep_level_pose,
    compute_pick_plan,
    compute_place_on_object_pose,
    load_zone_config,
    resolve_constraints,
)


def _sample_cup() -> GraspTarget:
    return GraspTarget(
        grasp_ok=True,
        name="cup",
        base_mm=[380.0, 40.0, 189.0],
        height_mm=90.0,
        width_mm=60.0,
        angle_deg=15.0,
        side_mm=0.0,
        score=88,
        source="Cornell",
    )


def _sample_tray() -> GraspTarget:
    return GraspTarget(
        grasp_ok=True,
        name="box",
        base_mm=[460.0, 140.0, 149.0],
        height_mm=50.0,
        width_mm=80.0,
        angle_deg=0.0,
    )


# ---------------------------------------------------------------------------
# 1. 설정 · 제약 · 데이터 계약 단위 테스트 (ROS 비의존)
# ---------------------------------------------------------------------------

def test_load_zone_config_cwd_independent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # CWD가 달라도 모듈 위치 기준 config/zones.yaml 로드
    cfg = load_zone_config()
    assert cfg.floor_z_mm == 99.0
    assert "user_handover" in cfg.zones
    assert "place_default" in cfg.zones
    assert "safe_drop" in cfg.zones
    assert len(cfg.tidy_slots) >= 4
    assert cfg.bounds.contains_xyz(400.0, 0.0, 300.0)
    assert not cfg.bounds.contains_xyz(100.0, 0.0, 300.0)
    assert not cfg.bounds.contains_xyz(400.0, 0.0, 50.0)


def test_constraints_resolution_priority():
    cfg = load_zone_config()
    # 1) cup 라벨 룰 적용
    c_cup = resolve_constraints(label="plastic cup", zone_config=cfg)
    assert c_cup.keep_level is True
    assert c_cup.grip_force_n == 12.0
    assert c_cup.travel_speed_mm_s == 25.0

    # 2) target recommended_force_n이 라벨 룰을 덮어씀
    c_rec = resolve_constraints(label="cup", zone_config=cfg, recommended_force_n=10.5)
    assert c_rec.grip_force_n == 10.5

    # 3) Command overrides가 최우선
    c_ov = resolve_constraints(
        label="cup",
        zone_config=cfg,
        recommended_force_n=10.5,
        overrides={"grip_force_n": 9.0, "keep_level": False},
    )
    assert c_ov.grip_force_n == 9.0
    assert c_ov.keep_level is False


def test_grasp_target_and_task_command_json_compat():
    # feat/modular-grasp /selected_object 형식 그대로 파싱
    raw_target = {
        "grasp_ok": True,
        "reason": "",
        "name": "cup",
        "stamp": 1798180000.123,
        "frame_id": "camera_color_optical_frame",
        "camera_mm": [12.4, -35.0, 480.2],
        "height_mm": 95.0,
        "width_mm": 62.0,
        "angle_deg": -15.0,
        "side_mm": 0.0,
        "score": 84,
        "from": "Cornell",
        "recommended_force_n": 13.0,
    }
    cmd = TaskCommand.from_dict(
        {
            "task_id": "20261226-001",
            "action": "handover",
            "target": raw_target,
            "destination": {"zone": "user_handover"},
            "release_mode": "hybrid",
            "raw_utterance": "저 컵 좀 가져다 줘",
        }
    )
    assert cmd.action == "HANDOVER"
    assert cmd.target is not None and cmd.target.source == "Cornell"
    assert cmd.target.recommended_force_n == 13.0
    roundtrip = TaskCommand.from_dict(cmd.to_dict())
    assert roundtrip.target.camera_mm == [12.4, -35.0, 480.2]
    assert roundtrip.raw_utterance == "저 컵 좀 가져다 줘"


# ---------------------------------------------------------------------------
# 2. Termination (`ForceExceed`, `ReachPose`, `ExternalSignal`, `AnyOf`/`AllOf`)
# ---------------------------------------------------------------------------

def test_force_exceed_axes_vectors_and_sustained():
    base = np.array([1.0, -2.0, 5.0])
    obs_template = dict(
        elapsed_s=0.5,
        quiet_s=0.0,
        pose=[400, 0, 300, 0, 180, 0],
        goal_pose=[400, 0, 200, 0, 180, 0],
        joints=None,
        goal_joints=None,
        base_force=base,
        busy=True,
        robot_state=2,
    )

    # 1) 방향 지정 "-z" vs "+z" vs 축 절대값 "z"
    f_neg_z = ForceExceed("-z", 6.0)
    f_pos_z = ForceExceed("+z", 6.0)
    f_abs_z = ForceExceed("z", 6.0)
    obs_down = StepObservation(now_s=1.0, force=base + np.array([0.0, 0.0, -7.0]), **obs_template)
    obs_up = StepObservation(now_s=1.0, force=base + np.array([0.0, 0.0, 7.0]), **obs_template)
    assert f_neg_z.check(obs_down) is not None
    assert f_neg_z.check(obs_up) is None
    assert f_pos_z.check(obs_up) is not None
    assert f_abs_z.check(obs_down) is not None and f_abs_z.check(obs_up) is not None

    # 2) 임의 3D 벡터 (1, 1, 0) 투영
    f_diag = ForceExceed((1.0, 1.0, 0.0), 5.0)
    obs_diag = StepObservation(now_s=1.0, force=base + np.array([4.0, 4.0, 0.0]), **obs_template)
    assert f_diag.check(obs_diag) is not None  # dot([4,4,0], [1/sqrt2, 1/sqrt2, 0]) = 5.66 >= 5.0

    # 3) sustained_s 노이즈 스파이크 필터
    f_sus = ForceExceed("norm", 5.0, sustained_s=0.1)
    assert f_sus.check(StepObservation(now_s=1.00, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    assert f_sus.check(StepObservation(now_s=1.05, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    assert f_sus.check(StepObservation(now_s=1.12, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is not None

    # 4) AllOf 조합
    sig = threading.Event()
    comb = AllOf(ForceExceed("norm", 5.0), ExternalSignal(sig, "ok"))
    assert comb.check(StepObservation(now_s=1.0, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    sig.set()
    assert comb.check(StepObservation(now_s=1.0, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is not None


def test_arm_step_distinguishes_normal_force_vs_safety_emergency():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    # Case A: 정상 소프트 터치 (8 N < safety 20 N) -> 정상 완료 + arm.stop()
    ticks = [0]
    def _touch_tick():
        ticks[0] += 1
        if ticks[0] == 3:
            arm.force = np.array([0.0, 0.0, 9.0])

    arm.on_tick = _touch_tick
    out = ex.execute_arm_step(
        ArmStep(
            generator=TargetPose([400.0, 0.0, 150.0, 0.0, 180.0, 0.0], vel_mm_s=15.0),
            termination=AnyOf(ReachPose(), ForceExceed("z", 8.0)),
            constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
            label="soft_touch_test",
        )
    )
    assert out.terminated_by.startswith("ForceExceed(z=")
    assert arm.stop_calls >= 1

    # Case B: 안전 상한 초과 (25 N > safety 20 N) -> 정상 종료가 아닌 비상 정지 ArmForceExceeded!
    arm.force = np.zeros(3)
    ticks[0] = 0
    def _crash_tick():
        ticks[0] += 1
        if ticks[0] == 2:
            arm.force = np.array([0.0, 0.0, 25.0])

    arm.on_tick = _crash_tick
    with pytest.raises(ArmForceExceeded):
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([400.0, 0.0, 150.0, 0.0, 180.0, 0.0], vel_mm_s=15.0),
                termination=AnyOf(ReachPose(), ForceExceed("z", 8.0)),
                constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
                label="emergency_force_test",
            )
        )


# ---------------------------------------------------------------------------
# 3. 기하 · 계획 · Jitter/DART · Hand-Eye 변환 테스트
# ---------------------------------------------------------------------------

def test_pick_plan_camera_hand_eye_and_dart_jitter():
    cfg = load_zone_config()
    cur_pose = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    # 단순 Hand-Eye 항등 변환: ZYZ(0, 180, 0) = diag(-1, 1, -1)
    # camera [10, 20, 160] -> base [400 - 10, 0 + 20, 350 - 160] = [390, 20, 190]
    hand_eye = np.eye(4, dtype=np.float64)
    target = GraspTarget(
        name="bottle",
        camera_mm=[10.0, 20.0, 160.0],
        height_mm=91.0,
        width_mm=55.0,
        angle_deg=5.0,
    )
    c = resolve_constraints(label="bottle", zone_config=cfg)
    plan = compute_pick_plan(
        target,
        cur_pose,
        cfg,
        c,
        hand_eye_matrix=hand_eye,
        jitter=ExecutionJitter(enabled=True, approach_clearance_delta_mm=15.0, dart_offset_xy_mm=12.0, seed=42),
        verify_table_z=True,
    )
    assert math.isclose(plan["spot_mm"][0], 390.0, abs_tol=1e-3)
    assert math.isclose(plan["spot_mm"][1], 20.0, abs_tol=1e-3)
    assert plan["dart_above"] is not None
    assert plan["dart_above"][:2] != plan["above"][:2]


def test_pick_plan_rejects_unsafe_targets():
    cfg = load_zone_config()
    cur_pose = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    c = resolve_constraints(zone_config=cfg)

    # 작업 영역 밖
    with pytest.raises(Exception) as e1:
        compute_pick_plan(GraspTarget(base_mm=[800.0, 0.0, 160.0], height_mm=60.0, width_mm=40.0), cur_pose, cfg, c)
    assert e1.value.error_code == "OUT_OF_WORKSPACE"

    # 옆 장애물 간섭
    with pytest.raises(Exception) as e2:
        compute_pick_plan(
            GraspTarget(base_mm=[400.0, 0.0, 160.0], height_mm=60.0, width_mm=40.0, side_mm=20.0),
            cur_pose, cfg, c,
        )
    assert e2.value.error_code == "OBSTACLE_BLOCKED"

    # grasp_ok=False
    with pytest.raises(Exception) as e3:
        compute_pick_plan(GraspTarget(grasp_ok=False, reason="depth invalid", base_mm=[400.0, 0.0, 160.0]), cur_pose, cfg, c)
    assert e3.value.error_code == "INVALID_TARGET"


def test_place_on_object_pose_height_math():
    cfg = load_zone_config()
    cur = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    c = resolve_constraints(zone_config=cfg)
    held = _sample_cup()
    tray = _sample_tray()  # height=50 mm -> z_top = 99 + 50 = 149 mm
    pose = compute_place_on_object_pose(held, tray, cur, cfg, c, tip_above_table_mm=15.0)
    assert math.isclose(pose[0], 460.0) and math.isclose(pose[1], 140.0)
    assert math.isclose(pose[2], 149.0 + 15.0)
    assert math.isclose(pose[4], 180.0)


# ---------------------------------------------------------------------------
# 4. Wave 1 태스크 전체 시나리오 + Fail-Hold 복구 테스트 (Fake 백엔드)
# ---------------------------------------------------------------------------

def test_handover_hybrid_force_pull_and_keep_level():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    deliver_ticks = [0]
    in_deliver = [False]

    def _pull_on_deliver(ev: ExecutionEvent) -> None:
        if ev.event == "await_handover_release":
            in_deliver[0] = True

    def _on_tick() -> None:
        if in_deliver[0]:
            deliver_ticks[0] += 1
            if deliver_ticks[0] == 2:
                # HoldCurrent가 base_force를 채집한 뒤 당김 외력 인가 (4.0 N < 5.5 N < safety 20.0 N)
                arm.force = np.array([5.5, 0.0, 0.0])

    arm.on_tick = _on_tick
    ex.event_callback = _pull_on_deliver
    res = ex.run(TaskCommand(task_id="ho-pull", action="HANDOVER", target=_sample_cup()))
    assert res.status == TaskStatus.SUCCEEDED, res
    assert res.holding_object is False
    assert "ForceExceed(norm=" in res.message
    transport = [s for s in res.step_history if s.label == "handover_transport"][0]
    assert math.isclose(transport.command_summary["resolved_goal_pose"][4], 180.0)


def test_handover_timeout_preserves_fail_hold_and_recovers():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    res = ex.run(
        TaskCommand(
            task_id="ho-timeout",
            action="HANDOVER",
            target=_sample_cup(),
            constraints={"handover_timeout_s": 0.08},
        )
    )
    # 불변식: 타임아웃 시 절대 물체를 놓지 않고 Fail-Hold 유지!
    assert res.status == TaskStatus.FAILED
    assert res.error_code == "HANDOVER_TIMEOUT"
    assert res.holding_object is True
    assert grip.is_holding() is True
    assert "Fail-Hold" in res.recovery_hint

    # 사용자 확인 후 안전 구역 배치 복구
    rec = ex.recover_place_down(zone="safe_drop")
    assert rec.status == TaskStatus.SUCCEEDED
    assert rec.holding_object is False
    assert grip.is_holding() is False


def test_transport_cancel_triggers_fail_hold_and_recover_release():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)
    cancel_ev = threading.Event()

    def _cancel_in_transport(ev: ExecutionEvent) -> None:
        if ev.phase == TaskPhase.TRANSPORT:
            cancel_ev.set()

    ex.event_callback = _cancel_in_transport
    res = ex.run(
        TaskCommand(task_id="cancel-1", action="PLACE_AT", target=_sample_cup()),
        cancel_event=cancel_ev,
    )
    assert res.status == TaskStatus.CANCELED
    assert res.error_code == "CANCELED"
    assert res.phase == TaskPhase.TRANSPORT
    assert res.holding_object is True
    assert grip.is_holding() is True

    rec = ex.recover_release()
    assert rec.status == TaskStatus.SUCCEEDED
    assert rec.holding_object is False
    assert grip.is_holding() is False


def test_grasp_missed_reopens_and_retreats():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=None)  # 물체 없음 -> 빈손 파지
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    res = ex.run(TaskCommand(task_id="miss-1", action="PLACE_AT", target=_sample_cup()))
    assert res.status == TaskStatus.FAILED
    assert res.error_code == "GRASP_MISSED"
    assert res.holding_object is False
    assert grip.get_width_mm() >= 100.0  # 자동 재열기 확인


def test_place_on_object_and_tidy_slots_and_lookout():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    # 1) PLACE_ON (alias -> PLACE_ON_OBJECT)
    res_on = ex.run(
        TaskCommand(
            task_id="on-1",
            action="PLACE_ON",
            target=_sample_cup(),
            secondary_target=_sample_tray(),
        )
    )
    assert res_on.status == TaskStatus.SUCCEEDED
    assert res_on.action == "PLACE_ON_OBJECT"

    # 2) TIDY 슬롯 순차 할당 -> 가득 참 -> 리셋
    for i in range(ex.tidy_slots.capacity):
        r = ex.run(TaskCommand(task_id=f"tidy-{i}", action="TIDY", target=_sample_cup()))
        assert r.status == TaskStatus.SUCCEEDED, r
        assert f"슬롯 #{i}" in r.message
    r_full = ex.run(TaskCommand(task_id="tidy-full", action="TIDY", target=_sample_cup()))
    assert r_full.status == TaskStatus.FAILED and r_full.error_code == "TRAY_FULL"
    ex.tidy_slots.reset()
    assert len(ex.tidy_slots.available_indices()) == ex.tidy_slots.capacity

    # 3) RETURN_LOOKOUT
    arm.joints = [15.0, -10.0, 70.0, 5.0, 80.0, 20.0]
    r_lo = ex.run(TaskCommand(task_id="lookout-1", action="RETURN_LOOKOUT"))
    assert r_lo.status == TaskStatus.SUCCEEDED
    assert all(math.isclose(a, b, abs_tol=1.5) for a, b in zip(arm.joints, cfg.lookout_joints_deg))

    # 4) Wave 2/3 예약 항목 NOT_IMPLEMENTED
    for reserved in ("PUSH_SLIDE", "PRESS", "POUR_TILT", "INSERT"):
        r_ni = ex.run(TaskCommand(task_id=f"ni-{reserved}", action=reserved))
        assert r_ni.status == TaskStatus.NOT_IMPLEMENTED and r_ni.error_code == "NOT_IMPLEMENTED"


# ---------------------------------------------------------------------------
# 5. ROS 2 합동 Mock E2E + Raw MCAP 녹화/검사/CSV/재발행 통합 테스트
# ---------------------------------------------------------------------------

def test_ros2_combined_mock_e2e_and_mcap_roundtrip(tmp_path):
    """M0609 Mock + RG2 Fork Mock + TaskExecutor + BagRecorder 실제 DDS 왕복 E2E."""
    from test_robot_tasks import run_combined_e2e_suite

    summary = run_combined_e2e_suite(bag_root=tmp_path)
    assert summary["handover_force_pull"] == "SUCCEEDED"
    assert summary["place_on_soft_touch"] == "SUCCEEDED"
    assert summary["tidy_slot0"] == "SUCCEEDED"
    assert summary["cancel_fail_hold"] == "CANCELED"
    assert summary["recover_place_down"] == "SUCCEEDED"
    assert summary["mcap_total_messages"] >= 15
    assert summary["mcap_csv_rows"] >= 8
    assert summary["mcap_replay_received"] >= 1
