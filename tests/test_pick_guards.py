"""범용 파지 안전 가드(`GRIPPER_OCCUPIED`, 초기 폭 하한 개방) · 오버레이 · HMI FPS 회귀 테스트."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import time

import numpy as np
import pytest

from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskExecutor,
    ZoneConfig,
    _FakeArmBackend,
    _FakeGripperBackend,
)
from cobot2_perception.grasp_overlay import render_grasp_overlay
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms


class _ObjectGripper(_FakeGripperBackend):
    """손가락 사이 `obj_mm` 폭 물체 때문에 그보다 좁게 닫히지 않는 실물 그리퍼 모의 백엔드."""

    def __init__(self, width_mm: float, obj_mm: float):
        super().__init__(None)
        self.width_mm = width_mm
        self.obj_mm = obj_mm
        self.sent: list[float] = []

    def move_to_width(self, width_mm: float, force_n: float = 15.0, **kw):
        self.sent.append(float(width_mm))
        actual = max(float(width_mm), float(self.obj_mm))
        fb = super().move_to_width(actual, force_n, **kw)
        return replace(fb, width_mm=actual, grip_detected=float(width_mm) < float(self.obj_mm))


def _sample_target(**kw) -> GraspTarget:
    base = dict(name="apple", base_mm=[346.5, -2.9, 68.5], width_mm=69.8, height_mm=64.9, angle_deg=0.0)
    return GraspTarget(**{**base, **kw})


def _run_place(gripper, refined: GraspTarget):
    events = []
    ex = TaskExecutor(
        _FakeArmBackend(),
        gripper,
        zone_config=ZoneConfig(floor_z_mm=29.5, min_object_height_mm=15.0),
        event_callback=lambda e: events.append((e.event, dict(e.detail))),
        grasp_refiner=lambda t, c: RefineResult(
            success=True,
            refined_target=refined,
            recommended_open_width_mm=refined.width_mm + 22.0,
        ),
    )
    res = ex.run(
        TaskCommand(
            task_id="guard-test",
            action="PLACE_AT",
            target=_sample_target(),
            destination=DestinationSpec(base_pose_mm=[446.0, 158.0, 38.0, 0.0, 180.0, 0.0]),
            constraints=Constraints(enable_closed_loop_refine=True),
        )
    )
    return res, events, ex


def test_gripper_occupied_pinched_during_narrow_reopens_and_aborts():
    """열려 있던 그리퍼가 transit narrow 중 물체를 물면 원래 폭으로 재개방하고 GRIPPER_OCCUPIED 중단."""
    grip = _ObjectGripper(width_mm=67.1, obj_mm=64.2)
    res, events, ex = _run_place(grip, _sample_target())
    assert res.error_code == "GRIPPER_OCCUPIED"
    assert grip.sent == [20.0, 67.1]
    assert "move_to_pre_grasp" not in [e for e, _ in events]
    assert ex.holding_object is False


def test_gripper_occupied_already_held_preserves_fail_hold():
    """이미 물고 있던 물체는 공중 낙하를 막기 위해 재개방하지 않고 holding_object=True로 동기화 후 중단."""
    grip = _ObjectGripper(width_mm=64.2, obj_mm=64.2)
    res, events, ex = _run_place(grip, _sample_target())
    assert res.error_code == "GRIPPER_OCCUPIED"
    assert grip.sent == [20.0]
    assert "move_to_pre_grasp" not in [e for e, _ in events]
    assert ex.holding_object is True


@pytest.mark.parametrize("corridor_mm,expected_open_mm", [(0.0, 91.8), (90.0, 67.1)])
def test_open_width_covers_initial_measurement_when_no_corridor_obstacle(corridor_mm, expected_open_mm):
    """근접 재관측 폭이 과소 추정(69.8 -> 45.1 mm)돼도 장애물 회랑 제약이 없으면 초기 폭 기준 개방폭(91.8 mm) 보장."""
    res, events, _ = _run_place(
        _FakeGripperBackend(64.0),
        _sample_target(width_mm=45.1, height_mm=65.6, clearance_width_mm=corridor_mm),
    )
    assert not res.error_code, res.message
    assert dict(events)["pre_open_gripper"]["open_width_mm"] == pytest.approx(expected_open_mm, abs=0.2)


def test_urdf_fingertip_points_and_overlay_frozen_alert():
    """URDF STL 손가락 끝점 추출 및 오버레이의 실시간 손가락 끝/CAMERA FROZEN 경고 렌더링 검증."""
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.008)
    T_rg2 = np.array(
        [[0.0, 1.0, 0.0, 0.38], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.35], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tfs = compute_rg2_link_transforms(T_rg2, width_m=0.060)
    tips = sf.fingertip_points_base(tfs)
    assert tips is not None
    p_l, p_r = tips
    dist_m = float(np.linalg.norm(p_l - p_r))
    assert 0.03 <= dist_m <= 0.12

    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    T_base_cam = np.array(
        [[1.0, 0.0, 0.0, 0.38], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.65], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    vis = render_grasp_overlay(
        rgb,
        None,
        intrinsics=(300.0, 300.0, 160.0, 120.0),
        T_base_cam=T_base_cam,
        fingertips_base=tips,
        image_age_s=1.5,
    )
    # Red frozen border drawn at (0, 0) + orange fingertip pixels drawn inside image
    assert int(vis[0, 0, 0]) >= 200 and int(vis[0, 0, 1]) <= 50
    assert int(vis.sum()) > 0


def test_hmi_camera_fps_returns_zero_when_stream_stale():
    """카메라 스트림이 1초 이상 멈추면 이전 FPS가 아니라 0.0 Hz를 반환해야 함."""
    from cobot2_hmi.ros_bridge import HmiRosBridge
    import threading

    dummy = object.__new__(HmiRosBridge)
    dummy.lock = threading.Lock()
    now = time.monotonic()
    dummy._rgb_times = deque([now - 2.5, now - 2.4, now - 2.3], maxlen=25)
    dummy._overlay_times = deque([now - 0.2, now - 0.1, now - 0.02], maxlen=25)
    fps_rgb, fps_ov = dummy.get_camera_fps()
    assert fps_rgb == 0.0
    assert fps_ov > 5.0
