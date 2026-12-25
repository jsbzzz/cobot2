"""보조공학 로봇팔 Wave 1 Task 실행기 (`ArmStep` + `GripStep` + `SkillRegistry`).

설계 기준:
  - `docs/robot_task_design.md`: 액추에이터 기준 2-원자 통일 모델 (`ArmStep` + `GripStep`)
  - `docs/package_structure.md`: 파트 간 데이터 계약 (`GraspTarget`, `TaskCommand`, `TaskResult`)

핵심 특징:
  1. 모든 팔 동작(이동 · 자세 유지 · 외력 감시 · 외부 시그널 대기)을 단일 `ArmStep` 모델
     (`Generator + Controller + Termination + Constraints`)로 통일합니다.
  2. 정상 종료(`Termination.ForceExceed`)와 비상 정지(`Constraints.safety_max_force_n`)를
     엄격히 분리합니다. 안전 상한 검사는 매 틱 최우선으로 평가됩니다.
  3. 어느 단계에서든 취소/오류 발생 시 즉시 `arm.stop()`을 호출하고 `fail_hold=True`
     기본 정책으로 그리퍼를 열지 않고 파지 상태를 유지합니다.
  4. 핵심 모델·기하·레시피는 ROS 비의존 순수 파이썬으로 동작하며, 실기/Mock 연동 시
     `M0609Arm`과 `RG2ActionAdapter`/`RG2LegacyAdapter`를 주입해 사용합니다.

순수 단위 검증 (ROS 불필요):
  python3 robot_tasks.py --self-test
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
import yaml

from m0609_arm import (
    ArmCanceled,
    ArmError,
    ArmForceExceeded,
    ROBOT_STATE_NAMES,
    force_delta_norm,
    joint_gap,
    pose_gap,
    pose_matrix,
)
from rg2_gripper import MAX_WIDTH_MM, GripperError, joint_rad_to_width_mm, width_mm_to_joint_rad

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ZONES_PATH = REPO_ROOT / "config" / "zones.yaml"


# ---------------------------------------------------------------------------
# 상태 · 단계 · 오류 코드 열거형
# ---------------------------------------------------------------------------

class TaskPhase(str, Enum):
    PRECHECK = "PRECHECK"
    APPROACH = "APPROACH"
    DESCEND = "DESCEND"
    GRASP = "GRASP"
    LIFT = "LIFT"
    TRANSPORT = "TRANSPORT"
    DELIVER = "DELIVER"
    RELEASE = "RELEASE"
    RETREAT = "RETREAT"
    RECOVER = "RECOVER"


class TaskStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    CANCELED = "CANCELED"
    FAILED = "FAILED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class ControllerType(str, Enum):
    POSITION = "POSITION"           # 1차: amovel / amovej (sync_type=1)
    COMPLIANCE = "COMPLIANCE"       # 2차 예약: TaskComplianceCtrl / SetDesiredForce
    SERVO_STREAM = "SERVO_STREAM"   # 2·3차 예약: servol_stream / speedl_stream


class TaskExecutionError(RuntimeError):
    """명시적 `error_code`와 복구 힌트를 포함하는 태스크 실행 예외."""

    def __init__(self, error_code: str, message: str, *, recovery_hint: str = ""):
        self.error_code = str(error_code)
        self.recovery_hint = str(recovery_hint)
        super().__init__(message)


class GraspMissedError(TaskExecutionError):
    """`GripStep(expect_object=True)` 사후 조건 위반 (빈손 파지)."""

    def __init__(self, message: str = "물체를 잡지 못했습니다 (grip_detected=False)."):
        super().__init__(
            "GRASP_MISSED",
            message,
            recovery_hint="그리퍼를 열고 안전 높이로 상승한 뒤 타깃 위치를 재확인하세요.",
        )


# ---------------------------------------------------------------------------
# 작업 공간 · 구역 설정 (`config/zones.yaml`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkspaceBounds:
    area_x_mm: Tuple[float, float] = (200.0, 650.0)
    area_y_mm: Tuple[float, float] = (-350.0, 350.0)
    min_z_mm: float = 95.0
    max_z_mm: float = 700.0

    def contains_xyz(self, x_mm: float, y_mm: float, z_mm: float) -> bool:
        return (
            self.area_x_mm[0] <= float(x_mm) <= self.area_x_mm[1]
            and self.area_y_mm[0] <= float(y_mm) <= self.area_y_mm[1]
            and self.min_z_mm <= float(z_mm) <= self.max_z_mm
        )

    def contains_xy(self, x_mm: float, y_mm: float) -> bool:
        return (
            self.area_x_mm[0] <= float(x_mm) <= self.area_x_mm[1]
            and self.area_y_mm[0] <= float(y_mm) <= self.area_y_mm[1]
        )

    def to_dict(self) -> dict:
        return {
            "area_x_mm": list(self.area_x_mm),
            "area_y_mm": list(self.area_y_mm),
            "min_z_mm": self.min_z_mm,
            "max_z_mm": self.max_z_mm,
        }


@dataclass
class ZoneConfig:
    floor_z_mm: float = 99.0
    floor_gap_mm: float = 8.0
    grip_depth_mm: float = 75.0
    max_grasp_width_mm: float = 95.0
    min_object_height_mm: float = 15.0
    bounds: WorkspaceBounds = field(default_factory=WorkspaceBounds)
    lookout_joints_deg: List[float] = field(default_factory=lambda: [0.0, 0.0, 90.0, 0.0, 90.0, 0.0])
    default_tcp_name: str = "GripperDA_v2"
    hand_eye_path: str = "config/T_gripper2camera.npy"
    defaults: Dict[str, Any] = field(default_factory=dict)
    zones: Dict[str, List[float]] = field(default_factory=dict)
    tidy_slots: List[List[float]] = field(default_factory=list)
    config_path: Optional[Path] = None

    def resolve_hand_eye_path(self) -> Optional[Path]:
        env_path = os.environ.get("COBOT2_HAND_EYE_PATH", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        if not self.hand_eye_path:
            return None
        p = Path(self.hand_eye_path).expanduser()
        if not p.is_absolute():
            base = self.config_path.resolve().parent.parent if self.config_path else REPO_ROOT
            p = base / p
        return p


def load_zone_config(path: Optional[Union[str, Path]] = None) -> ZoneConfig:
    """`config/zones.yaml`을 로드합니다 (CWD에 무관하게 모듈 위치 기준 기본 경로 사용)."""
    cfg_path = Path(path) if path is not None else DEFAULT_ZONES_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"zones 설정 파일을 찾을 수 없습니다: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    ws = raw.get("workspace", {})
    cal = raw.get("calibration", {})
    defaults = dict(raw.get("defaults", {}))
    zones_raw = raw.get("zones", {})

    ax = ws.get("area_x_mm", [200.0, 650.0])
    ay = ws.get("area_y_mm", [-350.0, 350.0])
    bounds = WorkspaceBounds(
        area_x_mm=(float(ax[0]), float(ax[1])),
        area_y_mm=(float(ay[0]), float(ay[1])),
        min_z_mm=float(ws.get("min_z_mm", 95.0)),
        max_z_mm=float(ws.get("max_z_mm", 700.0)),
    )

    zones: Dict[str, List[float]] = {}
    tidy_slots: List[List[float]] = []
    for name, spec in zones_raw.items():
        if not isinstance(spec, dict):
            continue
        if "base_pose_mm" in spec and spec["base_pose_mm"] is not None:
            zones[name] = [float(v) for v in spec["base_pose_mm"]]
        if name == "tidy_tray" and "slots_base_pose_mm" in spec:
            tidy_slots = [[float(v) for v in pose] for pose in spec["slots_base_pose_mm"]]

    return ZoneConfig(
        floor_z_mm=float(ws.get("floor_z_mm", 99.0)),
        floor_gap_mm=float(ws.get("floor_gap_mm", 8.0)),
        grip_depth_mm=float(ws.get("grip_depth_mm", 75.0)),
        max_grasp_width_mm=float(ws.get("max_grasp_width_mm", 95.0)),
        min_object_height_mm=float(ws.get("min_object_height_mm", 15.0)),
        bounds=bounds,
        lookout_joints_deg=[float(v) for v in ws.get("lookout_joints_deg", [0.0, 0.0, 90.0, 0.0, 90.0, 0.0])],
        default_tcp_name=str(ws.get("default_tcp_name", "GripperDA_v2")),
        hand_eye_path=str(cal.get("hand_eye_path", "config/T_gripper2camera.npy")),
        defaults=defaults,
        zones=zones,
        tidy_slots=tidy_slots,
        config_path=cfg_path.resolve(),
    )


# ---------------------------------------------------------------------------
# 제약 조건 (`Constraints`) & 라벨 기본 룰 테이블
# ---------------------------------------------------------------------------

@dataclass
class Constraints:
    keep_level: bool = False
    approach_clearance_mm: float = 80.0
    lift_mm: float = 100.0
    delivery_yaw_offset_deg: float = 0.0
    travel_speed_mm_s: float = 40.0
    descend_speed_mm_s: float = 15.0
    joint_speed_deg_s: float = 30.0
    grip_force_n: float = 15.0
    touch_force_n: float = 8.0
    pull_threshold_n: float = 4.0
    handover_timeout_s: float = 15.0
    safety_max_force_n: float = 20.0
    fail_hold: bool = True
    max_retries: int = 0
    workspace_bounds: Optional[WorkspaceBounds] = None

    def to_dict(self) -> dict:
        return {
            "keep_level": self.keep_level,
            "approach_clearance_mm": self.approach_clearance_mm,
            "lift_mm": self.lift_mm,
            "delivery_yaw_offset_deg": self.delivery_yaw_offset_deg,
            "travel_speed_mm_s": self.travel_speed_mm_s,
            "descend_speed_mm_s": self.descend_speed_mm_s,
            "joint_speed_deg_s": self.joint_speed_deg_s,
            "grip_force_n": self.grip_force_n,
            "touch_force_n": self.touch_force_n,
            "pull_threshold_n": self.pull_threshold_n,
            "handover_timeout_s": self.handover_timeout_s,
            "safety_max_force_n": self.safety_max_force_n,
            "fail_hold": self.fail_hold,
            "max_retries": self.max_retries,
            "workspace_bounds": (
                self.workspace_bounds.to_dict() if self.workspace_bounds is not None else None
            ),
        }

    def copy_with(self, **kwargs) -> "Constraints":
        data = {
            f: getattr(self, f)
            for f in (
                "keep_level",
                "approach_clearance_mm",
                "lift_mm",
                "delivery_yaw_offset_deg",
                "travel_speed_mm_s",
                "descend_speed_mm_s",
                "joint_speed_deg_s",
                "grip_force_n",
                "touch_force_n",
                "pull_threshold_n",
                "handover_timeout_s",
                "safety_max_force_n",
                "fail_hold",
                "max_retries",
                "workspace_bounds",
            )
        }
        data.update(kwargs)
        return Constraints(**data)


LABEL_CONSTRAINT_RULES: Dict[str, Dict[str, Any]] = {
    "cup": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 12.0},
    "mug": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 14.0},
    "glass": {"keep_level": True, "travel_speed_mm_s": 20.0, "grip_force_n": 10.0, "touch_force_n": 6.0},
    "bowl": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 12.0},
    "bottle": {"keep_level": True, "travel_speed_mm_s": 30.0, "grip_force_n": 15.0},
    "can": {"keep_level": True, "travel_speed_mm_s": 30.0, "grip_force_n": 12.0},
    "tissue": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "sponge": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "snack": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "paper": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "phone": {"grip_force_n": 10.0, "descend_speed_mm_s": 10.0, "touch_force_n": 6.0},
    "remote": {"grip_force_n": 10.0, "descend_speed_mm_s": 12.0, "touch_force_n": 6.0},
    "glasses": {"grip_force_n": 8.0, "descend_speed_mm_s": 10.0, "touch_force_n": 5.0},
}


def resolve_constraints(
    *,
    label: str = "",
    zone_config: Optional[ZoneConfig] = None,
    recommended_force_n: Optional[float] = None,
    overrides: Optional[Union[Constraints, Dict[str, Any]]] = None,
) -> Constraints:
    """우선순위: zones.yaml defaults → 라벨 룰 → GraspTarget 추천 힘 → Command 오버라이드."""
    merged: Dict[str, Any] = {}
    bounds = zone_config.bounds if zone_config is not None else WorkspaceBounds()
    if zone_config is not None:
        merged.update(zone_config.defaults)

    norm_label = label.strip().lower()
    if norm_label in LABEL_CONSTRAINT_RULES:
        merged.update(LABEL_CONSTRAINT_RULES[norm_label])
    else:
        for key, rule in LABEL_CONSTRAINT_RULES.items():
            if key and key in norm_label:
                merged.update(rule)
                break

    if recommended_force_n is not None and float(recommended_force_n) > 0.0:
        merged["grip_force_n"] = float(recommended_force_n)

    if isinstance(overrides, Constraints):
        return overrides.copy_with(
            workspace_bounds=overrides.workspace_bounds or bounds,
        )
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            if v is not None and k != "workspace_bounds":
                merged[k] = v

    valid_keys = {
        "keep_level",
        "approach_clearance_mm",
        "lift_mm",
        "delivery_yaw_offset_deg",
        "travel_speed_mm_s",
        "descend_speed_mm_s",
        "joint_speed_deg_s",
        "grip_force_n",
        "touch_force_n",
        "pull_threshold_n",
        "handover_timeout_s",
        "safety_max_force_n",
        "fail_hold",
        "max_retries",
    }
    filtered = {k: v for k, v in merged.items() if k in valid_keys}
    filtered["workspace_bounds"] = bounds
    return Constraints(**filtered)


# ---------------------------------------------------------------------------
# 파트 간 데이터 계약 (`GraspTarget`, `TaskCommand`, `TaskResult`, `ExecutionEvent`)
# ---------------------------------------------------------------------------

@dataclass
class GraspTarget:
    """Part 2 → Part 3 파지 대상 계약 (`/selected_object` JSON 하위 호환)."""

    grasp_ok: bool = True
    reason: str = ""
    name: str = "object"
    stamp: float = 0.0
    frame_id: str = "camera_color_optical_frame"
    camera_mm: Optional[List[float]] = None
    base_mm: Optional[List[float]] = None
    height_mm: float = 60.0
    width_mm: float = 50.0
    angle_deg: float = 0.0
    side_mm: float = 0.0
    score: float = 0.0
    source: str = ""
    recommended_force_n: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraspTarget":
        cam = data.get("camera_mm")
        base = data.get("base_mm")
        rec_f = data.get("recommended_force_n")
        return cls(
            grasp_ok=bool(data.get("grasp_ok", True)),
            reason=str(data.get("reason", "")),
            name=str(data.get("name", "object")),
            stamp=float(data.get("stamp", 0.0)),
            frame_id=str(data.get("frame_id", "camera_color_optical_frame")),
            camera_mm=[float(v) for v in cam[:3]] if cam is not None else None,
            base_mm=[float(v) for v in base[:3]] if base is not None else None,
            height_mm=float(data.get("height_mm", 60.0)),
            width_mm=float(data.get("width_mm", 50.0)),
            angle_deg=float(data.get("angle_deg", 0.0)),
            side_mm=float(data.get("side_mm", 0.0)),
            score=float(data.get("score", 0.0)),
            source=str(data.get("from", data.get("source", ""))),
            recommended_force_n=None if rec_f is None else float(rec_f),
        )

    def to_dict(self) -> dict:
        return {
            "grasp_ok": self.grasp_ok,
            "reason": self.reason,
            "name": self.name,
            "stamp": self.stamp,
            "frame_id": self.frame_id,
            "camera_mm": list(self.camera_mm) if self.camera_mm is not None else None,
            "base_mm": list(self.base_mm) if self.base_mm is not None else None,
            "height_mm": self.height_mm,
            "width_mm": self.width_mm,
            "angle_deg": self.angle_deg,
            "side_mm": self.side_mm,
            "score": self.score,
            "from": self.source,
            "recommended_force_n": self.recommended_force_n,
        }


@dataclass
class DestinationSpec:
    zone: Optional[str] = None
    base_pose_mm: Optional[List[float]] = None
    slot_index: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DestinationSpec":
        if not data:
            return cls()
        pose = data.get("base_pose_mm")
        return cls(
            zone=data.get("zone"),
            base_pose_mm=[float(v) for v in pose[:6]] if pose is not None else None,
            slot_index=data.get("slot_index"),
        )

    def to_dict(self) -> dict:
        return {
            "zone": self.zone,
            "base_pose_mm": list(self.base_pose_mm) if self.base_pose_mm is not None else None,
            "slot_index": self.slot_index,
        }


@dataclass
class ExecutionJitter:
    """실행 시점 궤적 다양화 / DART 복구 궤적 수집용 파라미터 (기본 비활성)."""

    enabled: bool = False
    approach_clearance_delta_mm: float = 0.0   # 예: 20.0 → ±20 mm 범위 균등 변형
    dart_offset_xy_mm: float = 0.0             # 예: 15.0 → 접근 시 의도적 XY 오프셋 후 중심으로 보정
    seed: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "approach_clearance_delta_mm": self.approach_clearance_delta_mm,
            "dart_offset_xy_mm": self.dart_offset_xy_mm,
            "seed": self.seed,
        }


@dataclass
class TaskCommand:
    """Part 4 → Part 3 태스크 실행 명령 계약."""

    task_id: str
    action: str
    target: Optional[GraspTarget] = None
    secondary_target: Optional[GraspTarget] = None
    destination: DestinationSpec = field(default_factory=DestinationSpec)
    constraints: Optional[Union[Constraints, Dict[str, Any]]] = None
    grip_force_n: Optional[float] = None
    speed_mm_s: Optional[float] = None
    release_mode: str = "hybrid"       # hybrid | force_pull | confirm | immediate
    raw_utterance: str = ""
    dialogue_history: List[str] = field(default_factory=list)
    gaze_context: Dict[str, Any] = field(default_factory=dict)
    execution_jitter: ExecutionJitter = field(default_factory=ExecutionJitter)
    environment: str = "real"          # real | virtual | mock | isaac_sim

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskCommand":
        tgt = data.get("target")
        sec = data.get("secondary_target")
        jit = data.get("execution_jitter") or {}
        return cls(
            task_id=str(data.get("task_id", f"task-{int(time.time())}")),
            action=str(data["action"]).strip().upper(),
            target=GraspTarget.from_dict(tgt) if isinstance(tgt, dict) else tgt,
            secondary_target=GraspTarget.from_dict(sec) if isinstance(sec, dict) else sec,
            destination=DestinationSpec.from_dict(data.get("destination")),
            constraints=data.get("constraints"),
            grip_force_n=None if data.get("grip_force_n") is None else float(data["grip_force_n"]),
            speed_mm_s=None if data.get("speed_mm_s") is None else float(data["speed_mm_s"]),
            release_mode=str(data.get("release_mode", "hybrid")).strip().lower(),
            raw_utterance=str(data.get("raw_utterance", "")),
            dialogue_history=list(data.get("dialogue_history", [])),
            gaze_context=dict(data.get("gaze_context", {})),
            execution_jitter=(
                jit if isinstance(jit, ExecutionJitter) else ExecutionJitter(
                    enabled=bool(jit.get("enabled", False)),
                    approach_clearance_delta_mm=float(jit.get("approach_clearance_delta_mm", 0.0)),
                    dart_offset_xy_mm=float(jit.get("dart_offset_xy_mm", 0.0)),
                    seed=jit.get("seed"),
                )
            ),
            environment=str(data.get("environment", "real")),
        )

    def to_dict(self) -> dict:
        c_dict = (
            self.constraints.to_dict()
            if isinstance(self.constraints, Constraints)
            else (dict(self.constraints) if isinstance(self.constraints, dict) else None)
        )
        return {
            "task_id": self.task_id,
            "action": self.action,
            "target": self.target.to_dict() if self.target is not None else None,
            "secondary_target": (
                self.secondary_target.to_dict() if self.secondary_target is not None else None
            ),
            "destination": self.destination.to_dict(),
            "constraints": c_dict,
            "grip_force_n": self.grip_force_n,
            "speed_mm_s": self.speed_mm_s,
            "release_mode": self.release_mode,
            "raw_utterance": self.raw_utterance,
            "dialogue_history": list(self.dialogue_history),
            "gaze_context": dict(self.gaze_context),
            "execution_jitter": self.execution_jitter.to_dict(),
            "environment": self.environment,
        }


@dataclass
class ExecutionEvent:
    timestamp: float
    task_id: str
    action: str
    phase: TaskPhase
    event: str
    holding_object: bool
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "action": self.action,
            "phase": self.phase.value,
            "event": self.event,
            "holding_object": self.holding_object,
            "detail": dict(self.detail),
        }


@dataclass
class StepOutcome:
    step_type: str                     # "ArmStep" | "GripStep"
    label: str
    terminated_by: str
    duration_s: float
    final_pose: Optional[List[float]] = None
    final_joints: Optional[List[float]] = None
    final_width_mm: Optional[float] = None
    grip_detected: Optional[bool] = None
    max_force_delta_n: float = 0.0
    command_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step_type": self.step_type,
            "label": self.label,
            "terminated_by": self.terminated_by,
            "duration_s": round(self.duration_s, 4),
            "final_pose": list(self.final_pose) if self.final_pose is not None else None,
            "final_joints": list(self.final_joints) if self.final_joints is not None else None,
            "final_width_mm": self.final_width_mm,
            "grip_detected": self.grip_detected,
            "max_force_delta_n": round(self.max_force_delta_n, 3),
            "command_summary": dict(self.command_summary),
        }


@dataclass
class TaskResult:
    """Part 3 → Part 4 / UI / HMI 태스크 실행 최종 결과."""

    task_id: str
    action: str
    status: TaskStatus
    phase: TaskPhase
    holding_object: bool
    error_code: str = ""
    message: str = ""
    recovery_hint: str = ""
    duration_s: float = 0.0
    step_history: List[StepOutcome] = field(default_factory=list)
    bag_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "action": self.action,
            "status": self.status.value,
            "phase": self.phase.value,
            "holding_object": self.holding_object,
            "error_code": self.error_code,
            "message": self.message,
            "recovery_hint": self.recovery_hint,
            "duration_s": round(self.duration_s, 4),
            "step_history": [s.to_dict() for s in self.step_history],
            "bag_path": self.bag_path,
        }


# ---------------------------------------------------------------------------
# 통일 2-원자 프리미티브 (`ArmStep` + `GripStep`)
# ---------------------------------------------------------------------------

class TrajectoryGenerator(ABC):
    """`ArmStep` 목표 생성기 인터페이스 (추후 `MoveItBackend`, `ServoPolicy` 확장 슬롯)."""

    @abstractmethod
    def describe(self) -> dict:
        ...


@dataclass(frozen=True)
class TargetPose(TrajectoryGenerator):
    """6D 태스크 공간 목표 포즈 `[x, y, z, rx, ry, rz]` (mm, ZYZ deg)."""

    pose_mm: Tuple[float, float, float, float, float, float]
    ref: int = 0
    relative: bool = False
    vel_mm_s: Optional[float] = None
    rot_vel_deg_s: float = 20.0

    def __init__(
        self,
        pose_mm: Sequence[float],
        *,
        ref: int = 0,
        relative: bool = False,
        vel_mm_s: Optional[float] = None,
        rot_vel_deg_s: float = 20.0,
    ):
        if len(pose_mm) != 6:
            raise ValueError(f"Expected 6D pose, got length {len(pose_mm)}")
        object.__setattr__(self, "pose_mm", tuple(float(v) for v in pose_mm))
        object.__setattr__(self, "ref", int(ref))
        object.__setattr__(self, "relative", bool(relative))
        object.__setattr__(self, "vel_mm_s", None if vel_mm_s is None else float(vel_mm_s))
        object.__setattr__(self, "rot_vel_deg_s", float(rot_vel_deg_s))

    def describe(self) -> dict:
        return {
            "type": "TargetPose",
            "pose_mm": list(self.pose_mm),
            "ref": self.ref,
            "relative": self.relative,
            "vel_mm_s": self.vel_mm_s,
            "rot_vel_deg_s": self.rot_vel_deg_s,
        }


@dataclass(frozen=True)
class TargetJoints(TrajectoryGenerator):
    """6축 관절 공간 목표 각도 `[j1..j6]` (deg)."""

    joints_deg: Tuple[float, float, float, float, float, float]
    relative: bool = False
    vel_deg_s: Optional[float] = None

    def __init__(
        self,
        joints_deg: Sequence[float],
        *,
        relative: bool = False,
        vel_deg_s: Optional[float] = None,
    ):
        if len(joints_deg) != 6:
            raise ValueError(f"Expected 6 joint values, got length {len(joints_deg)}")
        object.__setattr__(self, "joints_deg", tuple(float(v) for v in joints_deg))
        object.__setattr__(self, "relative", bool(relative))
        object.__setattr__(self, "vel_deg_s", None if vel_deg_s is None else float(vel_deg_s))

    def describe(self) -> dict:
        return {
            "type": "TargetJoints",
            "joints_deg": list(self.joints_deg),
            "relative": self.relative,
            "vel_deg_s": self.vel_deg_s,
        }


@dataclass(frozen=True)
class HoldCurrent(TrajectoryGenerator):
    """현재 자세 유지 (변위 0 — 외력 당김·외부 시그널 감시 등)."""

    def describe(self) -> dict:
        return {"type": "HoldCurrent"}


@dataclass
class StepObservation:
    """`ArmStep` 감시 루프의 매 틱 관측 스냅샷."""

    now_s: float
    elapsed_s: float
    quiet_s: float
    pose: Optional[List[float]]
    goal_pose: Optional[List[float]]
    joints: Optional[List[float]]
    goal_joints: Optional[List[float]]
    force: np.ndarray
    base_force: np.ndarray
    busy: bool
    robot_state: int


class Termination(ABC):
    """`ArmStep` 정상 완료 조건 인터페이스."""

    def reset(self) -> None:
        pass

    @abstractmethod
    def check(self, obs: StepObservation) -> Optional[str]:
        """조건 충족 시 사유 문자열 반환, 미충족 시 `None`."""
        ...

    @abstractmethod
    def describe(self) -> dict:
        ...


@dataclass
class ReachPose(Termination):
    """6D 태스크 포즈(위치+회전 전체) 또는 6축 관절 목표 도달 조건."""

    pos_tol_mm: float = 2.0
    rot_tol_deg: float = 2.0
    joint_tol_deg: float = 1.5
    settle_s: float = 0.25
    min_wait_s: float = 0.15

    def check(self, obs: StepObservation) -> Optional[str]:
        if obs.busy or obs.quiet_s < self.settle_s or obs.elapsed_s < self.min_wait_s:
            return None
        if obs.goal_pose is not None and obs.pose is not None:
            d_mm, a_deg = pose_gap(obs.pose, obs.goal_pose)
            if d_mm <= self.pos_tol_mm and a_deg <= self.rot_tol_deg:
                return f"ReachPose(d={d_mm:.2f}mm, r={a_deg:.2f}deg)"
            return None
        if obs.goal_joints is not None and obs.joints is not None:
            j_deg = joint_gap(obs.joints, obs.goal_joints)
            if j_deg <= self.joint_tol_deg:
                return f"ReachJoints(j={j_deg:.2f}deg)"
            return None
        return None

    def describe(self) -> dict:
        return {
            "type": "ReachPose",
            "pos_tol_mm": self.pos_tol_mm,
            "rot_tol_deg": self.rot_tol_deg,
            "joint_tol_deg": self.joint_tol_deg,
            "settle_s": self.settle_s,
            "min_wait_s": self.min_wait_s,
        }


_AXIS_VECTORS: Dict[str, Tuple[np.ndarray, bool]] = {
    "+x": (np.array([1.0, 0.0, 0.0]), False),
    "-x": (np.array([-1.0, 0.0, 0.0]), False),
    "+y": (np.array([0.0, 1.0, 0.0]), False),
    "-y": (np.array([0.0, -1.0, 0.0]), False),
    "+z": (np.array([0.0, 0.0, 1.0]), False),
    "-z": (np.array([0.0, 0.0, -1.0]), False),
    "x": (np.array([1.0, 0.0, 0.0]), True),   # 축 양방향 절대값 |ΔFx|
    "y": (np.array([0.0, 1.0, 0.0]), True),   # 축 양방향 절대값 |ΔFy|
    "z": (np.array([0.0, 0.0, 1.0]), True),   # 축 양방향 절대값 |ΔFz|
}


class ForceExceed(Termination):
    """축·임의 3D 벡터 방향 또는 노름 기준 외력 변화량 정상 종료 조건.

    `axis_or_vec` 규약:
      - `"norm"`: 3축 변화량 L2 노름 `||ΔF||_2 >= threshold_n`
      - `"+x" | "-x" | "+y" | "-y" | "+z" | "-z"`: 해당 방향 투영 `dot(ΔF, û) >= threshold_n`
      - `"x" | "y" | "z"`: 해당 축 절대값 `|ΔF_axis| >= threshold_n` (반력 부호 무관 축 접촉 감지)
      - `(vx, vy, vz)` 3D 벡터: 정규화 단위벡터 `û` 방향 투영 `dot(ΔF, û) >= threshold_n`
    """

    def __init__(
        self,
        axis_or_vec: Union[str, Sequence[float]] = "norm",
        threshold_n: float = 8.0,
        *,
        sustained_s: float = 0.0,
    ):
        self.threshold_n = float(threshold_n)
        if self.threshold_n <= 0.0:
            raise ValueError(f"threshold_n must be positive, got {threshold_n}")
        self.sustained_s = max(0.0, float(sustained_s))
        self._since_s: Optional[float] = None

        if isinstance(axis_or_vec, str):
            key = axis_or_vec.strip().lower()
            self._spec_str = key
            if key == "norm":
                self._unit_vec: Optional[np.ndarray] = None
                self._abs_axis = False
            elif key in _AXIS_VECTORS:
                self._unit_vec, self._abs_axis = _AXIS_VECTORS[key]
            else:
                raise ValueError(
                    f"Unsupported axis_or_vec={axis_or_vec!r}. "
                    "Use 'norm', '±x/y/z', 'x/y/z', or a 3D vector."
                )
        else:
            vec = np.asarray(list(axis_or_vec), dtype=np.float64)
            if vec.shape != (3,):
                raise ValueError(f"3D vector expected, got shape {vec.shape}")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-9:
                raise ValueError("ForceExceed direction vector cannot be zero")
            self._unit_vec = vec / norm
            self._abs_axis = False
            self._spec_str = f"vec({vec[0]:.2f},{vec[1]:.2f},{vec[2]:.2f})"

    def reset(self) -> None:
        self._since_s = None

    def measure(self, cur_force: np.ndarray, base_force: np.ndarray) -> float:
        delta = np.asarray(cur_force[:3], dtype=np.float64) - np.asarray(
            base_force[:3], dtype=np.float64
        )
        if self._unit_vec is None:
            return float(np.linalg.norm(delta))
        proj = float(np.dot(delta, self._unit_vec))
        return abs(proj) if self._abs_axis else proj

    def check(self, obs: StepObservation) -> Optional[str]:
        val = self.measure(obs.force, obs.base_force)
        if val >= self.threshold_n:
            if self._since_s is None:
                self._since_s = obs.now_s
            if (obs.now_s - self._since_s) >= self.sustained_s:
                return f"ForceExceed({self._spec_str}={val:.2f}N>={self.threshold_n:.2f}N)"
        else:
            self._since_s = None
        return None

    def describe(self) -> dict:
        return {
            "type": "ForceExceed",
            "axis_or_vec": self._spec_str,
            "threshold_n": self.threshold_n,
            "sustained_s": self.sustained_s,
        }


class ExternalSignal(Termination):
    """음성 확인·UI 버튼 등 상위 HRI 이벤트를 추상화한 외부 정상 종료 조건."""

    def __init__(
        self,
        signal: Union[threading.Event, Callable[[], bool]],
        name: str = "external_confirm",
    ):
        self._signal = signal
        self.name = str(name)

    def check(self, obs: StepObservation) -> Optional[str]:
        fired = self._signal.is_set() if isinstance(self._signal, threading.Event) else bool(self._signal())
        return f"ExternalSignal({self.name})" if fired else None

    def describe(self) -> dict:
        return {"type": "ExternalSignal", "name": self.name}


class Timeout(Termination):
    """지정 시간 경과 시 종료 조건 (예: `HoldCurrent` 대기 상한)."""

    def __init__(self, seconds: float):
        self.seconds = max(0.0, float(seconds))

    def check(self, obs: StepObservation) -> Optional[str]:
        if obs.elapsed_s >= self.seconds:
            return f"Timeout({self.seconds:.2f}s)"
        return None

    def describe(self) -> dict:
        return {"type": "Timeout", "seconds": self.seconds}


class AnyOf(Termination):
    """복수 종료 조건 중 하나라도 충족되면 즉시 정상 종료."""

    def __init__(self, *conditions: Termination):
        if not conditions:
            raise ValueError("AnyOf requires at least one Termination condition")
        self.conditions = tuple(conditions)

    def reset(self) -> None:
        for cond in self.conditions:
            cond.reset()

    def check(self, obs: StepObservation) -> Optional[str]:
        for cond in self.conditions:
            reason = cond.check(obs)
            if reason is not None:
                return reason
        return None

    def describe(self) -> dict:
        return {"type": "AnyOf", "conditions": [c.describe() for c in self.conditions]}


class AllOf(Termination):
    """복수 종료 조건이 모두 충족되면 정상 종료."""

    def __init__(self, *conditions: Termination):
        if not conditions:
            raise ValueError("AllOf requires at least one Termination condition")
        self.conditions = tuple(conditions)

    def reset(self) -> None:
        for cond in self.conditions:
            cond.reset()

    def check(self, obs: StepObservation) -> Optional[str]:
        reasons = []
        for cond in self.conditions:
            r = cond.check(obs)
            if r is None:
                return None
            reasons.append(r)
        return "AllOf(" + " & ".join(reasons) + ")"

    def describe(self) -> dict:
        return {"type": "AllOf", "conditions": [c.describe() for c in self.conditions]}


@dataclass
class ArmStep:
    """통일 팔 프리미티브: `Generator + Controller + Termination + Constraints`."""

    generator: TrajectoryGenerator
    termination: Termination = field(default_factory=ReachPose)
    controller: ControllerType = ControllerType.POSITION
    constraints: Constraints = field(default_factory=Constraints)
    label: str = ""
    timeout_s: Optional[float] = None
    poll_dt_s: float = 0.03

    def describe(self) -> dict:
        return {
            "step_type": "ArmStep",
            "label": self.label,
            "generator": self.generator.describe(),
            "controller": self.controller.value,
            "termination": self.termination.describe(),
            "constraints": self.constraints.to_dict(),
            "timeout_s": self.timeout_s,
        }


@dataclass
class GripStep:
    """통일 그리퍼 프리미티브: 목표 폭 · 힘 · 사후 파지 검증(`expect_object`)."""

    width_mm: float
    force_n: float = 15.0
    expect_object: Optional[bool] = None
    timeout_s: float = 8.0
    label: str = ""

    def describe(self) -> dict:
        return {
            "step_type": "GripStep",
            "label": self.label,
            "width_mm": float(self.width_mm),
            "force_n": float(self.force_n),
            "expect_object": self.expect_object,
            "timeout_s": float(self.timeout_s),
        }


# ---------------------------------------------------------------------------
# 백엔드 프로토콜 & 녹화기 프로토콜 & RG2 어댑터
# ---------------------------------------------------------------------------

class ArmBackend(Protocol):
    moving: bool

    def spin_once(self, timeout_sec: float = 0.02) -> None: ...
    def get_pose(self, ref: int = 0, timeout: float = 3.0) -> List[float]: ...
    def get_joints(self, timeout: float = 3.0) -> List[float]: ...
    def get_tool_force(self, ref: int = 0, timeout: float = 3.0) -> np.ndarray: ...
    def get_robot_state(self, timeout: float = 3.0) -> int: ...
    def is_motion_busy(self) -> bool: ...
    def is_joint_motion_busy(self) -> bool: ...
    def send_move_line(
        self,
        target: Sequence[float],
        vel: float,
        acc: Optional[float] = None,
        *,
        rot_vel: float = 20.0,
        rot_acc: float = 20.0,
        ref: int = 0,
        mode: int = 0,
    ) -> None: ...
    def send_move_joint(
        self,
        target_j6: Sequence[float],
        vel: float = 30.0,
        acc: Optional[float] = None,
        *,
        mode: int = 0,
    ) -> None: ...
    def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None: ...
    def check_ready(self, **kwargs) -> dict: ...


@dataclass
class GripFeedback:
    width_mm: Optional[float]
    grip_detected: bool
    reached_goal: bool
    stalled: bool
    canceled: bool = False
    effort_n: float = 0.0
    source: str = "unknown"


class GripperBackend(Protocol):
    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback: ...
    def cancel(self) -> None: ...
    def get_width_mm(self) -> Optional[float]: ...
    def is_holding(self) -> bool: ...


class EpisodeRecorderProtocol(Protocol):
    def record_episode_context(self, context: Dict[str, Any]) -> None: ...
    def record_primitive_cmd(self, cmd: Dict[str, Any]) -> None: ...
    def record_task_event(self, event: Dict[str, Any]) -> None: ...


class RG2ActionAdapter:
    """`onrobot-ros2` fork(`/onrobot/gripper_cmd` 액션 + `/onrobot/status` 토픽) 어댑터."""

    def __init__(
        self,
        node,
        *,
        action_name: str = "/onrobot/gripper_cmd",
        status_topic: str = "/onrobot/status",
        spin_fn: Optional[Callable[[float], None]] = None,
        callback_group=None,
    ):
        import rclpy
        from rclpy.action import ActionClient
        from control_msgs.action import GripperCommand
        from onrobot_rg_msgs.msg import OnRobotRGInput

        self._rclpy = rclpy
        self._GripperCommand = GripperCommand
        self.node = node
        self._spin_fn = spin_fn
        self._lock = threading.Lock()
        self._last_width_mm: Optional[float] = None
        self._last_grip: bool = False
        self._last_busy: bool = False
        self._active_gh = None

        kwargs = {"callback_group": callback_group} if callback_group is not None else {}
        self._action_client = ActionClient(node, GripperCommand, action_name, **kwargs)
        self._status_sub = node.create_subscription(
            OnRobotRGInput, status_topic, self._on_status, 10, **kwargs
        )

    def _spin_once(self, dt: float = 0.02) -> None:
        if self._spin_fn is not None:
            self._spin_fn(dt)
        else:
            self._rclpy.spin_once(self.node, timeout_sec=dt)

    def _on_status(self, msg) -> None:
        gsta = int(msg.gsta)
        with self._lock:
            self._last_width_mm = int(msg.gwdf) / 10.0
            self._last_busy = bool(gsta & 1)
            self._last_grip = bool(gsta & 2)

    def wait_for_server(self, timeout_sec: float = 1.0) -> bool:
        return bool(self._action_client.wait_for_server(timeout_sec=timeout_sec))

    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback:
        if not self._action_client.wait_for_server(timeout_sec=min(3.0, timeout)):
            raise GripperError("RG2 GripperCommand 액션 서버에 연결할 수 없습니다.")

        goal = self._GripperCommand.Goal()
        goal.command.position = width_mm_to_joint_rad(width_mm, clamp_to_urdf=True)
        goal.command.max_effort = float(force_n)

        goal_fut = self._action_client.send_goal_async(goal)
        deadline = time.monotonic() + timeout
        while not goal_fut.done():
            self._spin_once(0.02)
            if time.monotonic() > deadline:
                raise GripperError("RG2 액션 목표 수락 시간이 초과되었습니다.")

        gh = goal_fut.result()
        if gh is None or not gh.accepted:
            raise GripperError("RG2 액션 목표가 거절되었습니다.")

        with self._lock:
            self._active_gh = gh

        if not wait:
            return GripFeedback(
                width_mm=self.get_width_mm(),
                grip_detected=self.is_holding(),
                reached_goal=False,
                stalled=False,
                effort_n=float(force_n),
                source="rg2_action",
            )

        res_fut = gh.get_result_async()
        cancel_sent = False
        try:
            while not res_fut.done():
                self._spin_once(0.02)
                if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                    gh.cancel_goal_async()
                    cancel_sent = True
                if time.monotonic() > deadline:
                    gh.cancel_goal_async()
                    raise GripperError(f"RG2 액션 완료 시간이 초과되었습니다 ({timeout:.1f}s).")
            wrapped = res_fut.result()
        finally:
            with self._lock:
                self._active_gh = None

        if wrapped is None:
            raise GripperError("RG2 액션 결과가 비어 있습니다.")

        res = wrapped.result
        w_mm = joint_rad_to_width_mm(float(res.position))
        # STATUS_CANCELED == 5 in action_msgs/GoalStatus
        canceled = int(wrapped.status) == 5
        stalled = bool(res.stalled)
        reached = bool(res.reached_goal)
        # /onrobot/status의 최신 GRIP 비트와 액션 결과 stalled 모두 반영
        with self._lock:
            grip_bit = self._last_grip
        grip_detected = bool(stalled or grip_bit)
        if canceled:
            raise ArmCanceled("그리퍼 동작이 사용자 요청으로 취소되었습니다.")
        return GripFeedback(
            width_mm=w_mm,
            grip_detected=grip_detected,
            reached_goal=reached,
            stalled=stalled,
            canceled=False,
            effort_n=float(res.effort),
            source="rg2_action",
        )

    def cancel(self) -> None:
        with self._lock:
            gh = self._active_gh
        if gh is not None:
            gh.cancel_goal_async()

    def get_width_mm(self) -> Optional[float]:
        with self._lock:
            return self._last_width_mm

    def is_holding(self) -> bool:
        with self._lock:
            return self._last_grip


class RG2LegacyAdapter:
    """무수정 `rg2_gripper.RG2Gripper`(`SetCommand` + `/onrobot_joint_states`) 호환 어댑터."""

    def __init__(self, rg2_gripper):
        self.gripper = rg2_gripper

    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback:
        if cancel_event is not None and cancel_event.is_set():
            raise ArmCanceled("그리퍼 동작 시작 전 사용자 취소 요청이 감지되었습니다.")
        w_mm = self.gripper.move_to_width(width_mm, wait=wait, timeout=timeout)
        holding = self.gripper.is_holding()
        reached = w_mm is not None and abs(w_mm - float(width_mm)) <= 4.0
        return GripFeedback(
            width_mm=w_mm,
            grip_detected=holding,
            reached_goal=reached,
            stalled=holding and not reached,
            effort_n=float(force_n),
            source="rg2_legacy_service",
        )

    def cancel(self) -> None:
        pass

    def get_width_mm(self) -> Optional[float]:
        return self.gripper.get_width_mm()

    def is_holding(self) -> bool:
        return bool(self.gripper.is_holding())


def create_rg2_adapter(
    node,
    *,
    action_name: str = "/onrobot/gripper_cmd",
    status_topic: str = "/onrobot/status",
    spin_fn: Optional[Callable[[float], None]] = None,
    callback_group=None,
    probe_timeout_s: float = 1.0,
) -> GripperBackend:
    """`/onrobot/gripper_cmd` 액션 서버가 있으면 fork 어댑터, 없으면 레거시 래퍼 자동 선택."""
    action_adapter = RG2ActionAdapter(
        node,
        action_name=action_name,
        status_topic=status_topic,
        spin_fn=spin_fn,
        callback_group=callback_group,
    )
    if action_adapter.wait_for_server(timeout_sec=probe_timeout_s):
        return action_adapter
    from rg2_gripper import RG2Gripper

    legacy = RG2Gripper(node, spin_fn=spin_fn)
    return RG2LegacyAdapter(legacy)


# ---------------------------------------------------------------------------
# 정리 트레이 슬롯 관리자 (`TIDY`)
# ---------------------------------------------------------------------------

class TidySlotManager:
    """정리 트레이(`tidy_tray`) 슬롯 점유 상태를 관리합니다."""

    def __init__(self, slots: Sequence[Sequence[float]]):
        self._slots: List[List[float]] = [[float(v) for v in s[:6]] for s in slots]
        self._occupied: List[Optional[str]] = [None] * len(self._slots)

    @property
    def capacity(self) -> int:
        return len(self._slots)

    def available_indices(self) -> List[int]:
        return [i for i, occ in enumerate(self._occupied) if occ is None]

    def acquire(self, item_name: str = "object", slot_index: Optional[int] = None) -> Tuple[int, List[float]]:
        if not self._slots:
            raise TaskExecutionError(
                "NO_TIDY_SLOTS",
                "config/zones.yaml에 tidy_tray 슬롯이 정의되어 있지 않습니다.",
            )
        if slot_index is not None:
            idx = int(slot_index)
            if not (0 <= idx < len(self._slots)):
                raise TaskExecutionError(
                    "INVALID_SLOT", f"유효하지 않은 정리 슬롯 인덱스입니다: {idx}"
                )
            if self._occupied[idx] is not None:
                raise TaskExecutionError(
                    "SLOT_OCCUPIED",
                    f"정리 슬롯 {idx}번은 이미 '{self._occupied[idx]}'(으)로 차 있습니다.",
                )
            return idx, list(self._slots[idx])

        for idx, occ in enumerate(self._occupied):
            if occ is None:
                return idx, list(self._slots[idx])
        raise TaskExecutionError(
            "TRAY_FULL",
            "정리 트레이의 모든 슬롯이 가득 찼습니다.",
            recovery_hint="트레이를 비우거나 슬롯 상태를 초기화하세요.",
        )

    def mark_occupied(self, idx: int, item_name: str) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = str(item_name)

    def release(self, idx: int) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = None

    def reset(self) -> None:
        self._occupied = [None] * len(self._slots)

    def snapshot(self) -> List[Optional[str]]:
        return list(self._occupied)


# ---------------------------------------------------------------------------
# 기하 / 계획 계산 헬퍼 (순수 파이썬)
# ---------------------------------------------------------------------------

def apply_keep_level_pose(
    target_pose: Sequence[float],
    cur_pose: Sequence[float],
    delivery_yaw_offset_deg: float = 0.0,
) -> List[float]:
    """`keep_level=True`일 때 툴 Z축이 베이스 수직 아래(`ry=180 deg`)를 유지하도록 클램프.

    불변식: 두산 ZYZ 오일러 `[rx, ry, rz]`에서 `ry=180.0`이면 회전 행렬의 `(2,2)` 성분이
    `cos(180°)=-1`이 되어 툴이 기울지 않고 수직 아래를 향합니다.
    """
    out = [float(v) for v in target_pose[:6]]
    out[3] = float(cur_pose[3])
    out[4] = 180.0
    out[5] = float(cur_pose[5]) + float(delivery_yaw_offset_deg)
    return out


def compute_pick_plan(
    target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    hand_eye_matrix: Optional[np.ndarray] = None,
    jitter: Optional[ExecutionJitter] = None,
    verify_table_z: bool = False,
) -> Dict[str, Any]:
    """`GraspTarget`으로부터 안전 검증된 파지 웨이포인트 계획을 산출합니다."""
    if not target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 불가 타깃입니다: {target.reason or 'grasp_ok=False'}",
        )

    if target.base_mm is not None:
        spot = np.asarray(target.base_mm[:3], dtype=np.float64)
    elif target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "camera_mm만 주어졌으나 Hand-Eye 행렬(T_gripper2camera.npy)을 찾을 수 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "GraspTarget에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    height = float(target.height_mm)
    width = float(target.width_mm)
    side_mm = float(target.side_mm)
    floor_z = float(zone_config.floor_z_mm)

    if verify_table_z:
        table_z = float(spot[2]) - height
        longer = floor_z - table_z
        if not (-15.0 < longer < 70.0):
            raise TaskExecutionError(
                "FLOOR_Z_MISMATCH",
                f"FLOOR_Z({floor_z:.1f})가 카메라 기준 작업대 높이({table_z:.1f})와 크게 다릅니다.",
            )

    if height < zone_config.min_object_height_mm:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"물체가 너무 낮아 안전 파지가 어렵습니다 (height={height:.1f} mm < {zone_config.min_object_height_mm:.1f} mm).",
        )
    if not (5.0 < width < zone_config.max_grasp_width_mm):
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 가능한 폭 범위를 벗어났습니다 (width={width:.1f} mm, 허용 5~{zone_config.max_grasp_width_mm:.1f} mm).",
        )

    tip_above_table = max(height - zone_config.grip_depth_mm, zone_config.floor_gap_mm)
    if side_mm > tip_above_table - 3.0 and side_mm > 5.0:
        raise TaskExecutionError(
            "OBSTACLE_BLOCKED",
            f"손가락 진입 경로에 인접 장애물이 감지되었습니다 (side_mm={side_mm:.1f} mm).",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    x, y = float(spot[0]), float(spot[1])
    grip_z = max(floor_z + tip_above_table, bounds.min_z_mm)

    # 실행 시점 다양화(Jitter / DART 복구 궤적): 사후 노이즈 대신 실제 실행 웨이포인트에 적용
    clearance = float(constraints.approach_clearance_mm)
    dart_dx = 0.0
    dart_dy = 0.0
    if jitter is not None and jitter.enabled:
        rng = random.Random(jitter.seed)
        if jitter.approach_clearance_delta_mm > 0.0:
            clearance = max(
                30.0,
                clearance + rng.uniform(-jitter.approach_clearance_delta_mm, jitter.approach_clearance_delta_mm),
            )
        if jitter.dart_offset_xy_mm > 0.0:
            dart_dx = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)
            dart_dy = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)

    above_z = min(floor_z + height + clearance, bounds.max_z_mm)
    lift_z = min(max(grip_z + float(constraints.lift_mm), above_z), bounds.max_z_mm)
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    if not bounds.contains_xyz(x, y, grip_z):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"파지 목표 좌표가 작업 영역 밖입니다: X={x:.1f}, Y={y:.1f}, Z={grip_z:.1f}",
        )

    # 수직 하강 파지 기본 자세: ry=180 (수직 아래), rz에 타깃 회전각 반영
    rx = float(cur_pose[3])
    ry = 180.0
    rz = float(cur_pose[5]) + float(target.angle_deg)
    turn = [rx, ry, rz]

    # DART 오프셋 경유점이 작업 영역 안에 들어올 때만 활성화
    dart_pose = None
    if (abs(dart_dx) > 1e-3 or abs(dart_dy) > 1e-3) and bounds.contains_xyz(x + dart_dx, y + dart_dy, above_z):
        dart_pose = [x + dart_dx, y + dart_dy, above_z] + turn

    return {
        "spot_mm": [x, y, float(spot[2])],
        "tip_above_table_mm": tip_above_table,
        "up": [float(cur_pose[0]), float(cur_pose[1]), travel_z, float(cur_pose[3]), float(cur_pose[4]), float(cur_pose[5])],
        "over": [x, y, travel_z] + turn,
        "dart_above": dart_pose,
        "above": [x, y, above_z] + turn,
        "grip": [x, y, grip_z] + turn,
        "lift": [x, y, lift_z] + turn,
        "open_width_mm": min(MAX_WIDTH_MM, max(width + 30.0, 80.0)),
    }


def compute_place_on_object_pose(
    held_target: GraspTarget,
    secondary_target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    tip_above_table_mm: float,
    hand_eye_matrix: Optional[np.ndarray] = None,
) -> List[float]:
    """2차 대상 물체 상면 위에 들고 있는 물체를 올려놓기 위한 6D 목표 포즈 계산."""
    if not secondary_target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"2차 배치 대상이 유효하지 않습니다: {secondary_target.reason or 'grasp_ok=False'}",
        )
    if secondary_target.base_mm is not None:
        spot = np.asarray(secondary_target.base_mm[:3], dtype=np.float64)
    elif secondary_target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "secondary_target에 camera_mm만 주어졌으나 Hand-Eye 행렬이 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(secondary_target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "secondary_target에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    z_top = float(zone_config.floor_z_mm) + float(secondary_target.height_mm)
    # 불변식: 파지 시 물체 바닥은 TCP보다 `tip_above_table_mm` 아래에 위치하므로
    #        2차 물체 상면 `z_top`에 바닥이 닿을 때 TCP Z = z_top + tip_above_table_mm
    z_place = max(
        z_top + max(float(tip_above_table_mm), float(zone_config.floor_gap_mm)),
        bounds.min_z_mm,
    )
    if not bounds.contains_xyz(float(spot[0]), float(spot[1]), z_place):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"2차 물체 상면 배치 좌표가 작업 영역 밖입니다: X={spot[0]:.1f}, Y={spot[1]:.1f}, Z={z_place:.1f}",
        )
    return [
        float(spot[0]),
        float(spot[1]),
        z_place,
        float(cur_pose[3]),
        180.0,
        float(cur_pose[5]) + float(constraints.delivery_yaw_offset_deg),
    ]


# ---------------------------------------------------------------------------
# SkillRegistry & Wave 1~3 카탈로그
# ---------------------------------------------------------------------------

SkillHandler = Callable[["TaskExecutor", TaskCommand, "_RunContext"], str]


class SkillRegistry:
    """넓은 태스크 카탈로그를 미리 등록하고 Wave 1~3을 단계적으로 채우는 레지스트리."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Optional[SkillHandler]] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._aliases: Dict[str, str] = {}

    def register(
        self,
        action: str,
        handler: Optional[SkillHandler],
        *,
        wave: int,
        description: str = "",
        aliases: Sequence[str] = (),
    ) -> None:
        key = action.strip().upper()
        self._handlers[key] = handler
        self._meta[key] = {
            "action": key,
            "wave": int(wave),
            "implemented": handler is not None,
            "description": description,
            "aliases": [a.strip().upper() for a in aliases],
        }
        for alias in aliases:
            self._aliases[alias.strip().upper()] = key

    def resolve_name(self, action: str) -> str:
        key = action.strip().upper()
        return self._aliases.get(key, key)

    def get(self, action: str) -> Tuple[str, Optional[SkillHandler], bool]:
        """`(canonical_name, handler_or_none, exists_in_catalog)` 반환."""
        canonical = self.resolve_name(action)
        if canonical not in self._handlers:
            return canonical, None, False
        return canonical, self._handlers[canonical], True

    def list_skills(self) -> List[Dict[str, Any]]:
        return [dict(v) for v in self._meta.values()]


@dataclass
class _RunContext:
    task_id: str
    action: str
    constraints: Constraints
    cancel_event: Optional[threading.Event]
    confirm_event: Optional[threading.Event]
    recorder: Optional[EpisodeRecorderProtocol]
    phase: TaskPhase = TaskPhase.PRECHECK
    holding_object: bool = False
    step_history: List[StepOutcome] = field(default_factory=list)
    tip_above_table_mm: float = 8.0


# ---------------------------------------------------------------------------
# TaskExecutor (`ArmStep` / `GripStep` 단일 실행 엔진 + Fail-Hold 안전 복구)
# ---------------------------------------------------------------------------

class TaskExecutor:
    """`ArmStep` + `GripStep` 기반 Wave 1 로봇팔 태스크 실행기."""

    def __init__(
        self,
        arm: ArmBackend,
        gripper: GripperBackend,
        *,
        zone_config: Optional[ZoneConfig] = None,
        registry: Optional[SkillRegistry] = None,
        event_callback: Optional[Callable[[ExecutionEvent], None]] = None,
        hand_eye_matrix: Optional[np.ndarray] = None,
    ):
        self.arm = arm
        self.gripper = gripper
        self.zone_config = zone_config if zone_config is not None else load_zone_config()
        self.registry = registry if registry is not None else build_default_registry()
        self.event_callback = event_callback
        self._hand_eye_matrix = hand_eye_matrix
        self.tidy_slots = TidySlotManager(self.zone_config.tidy_slots)
        self._holding_object: bool = False

    @property
    def holding_object(self) -> bool:
        return self._holding_object

    def _load_hand_eye(self) -> Optional[np.ndarray]:
        if self._hand_eye_matrix is not None:
            return self._hand_eye_matrix
        p = self.zone_config.resolve_hand_eye_path()
        if p is not None and p.is_file():
            self._hand_eye_matrix = np.load(p)
            return self._hand_eye_matrix
        return None

    def _emit_event(
        self,
        ctx: _RunContext,
        phase: TaskPhase,
        event: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        ctx.phase = phase
        ev = ExecutionEvent(
            timestamp=time.time(),
            task_id=ctx.task_id,
            action=ctx.action,
            phase=phase,
            event=event,
            holding_object=ctx.holding_object,
            detail=detail or {},
        )
        if self.event_callback is not None:
            self.event_callback(ev)
        if ctx.recorder is not None:
            ctx.recorder.record_task_event(ev.to_dict())

    def _safe_stop_arm(self) -> None:
        try:
            self.arm.stop(stop_mode=2, timeout=2.0)
        except Exception:
            self.arm.moving = False

    # ----- 통일 프리미티브 실행: ArmStep -----

    def execute_arm_step(
        self,
        step: ArmStep,
        *,
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> StepOutcome:
        """단일 `ArmStep(Generator + Controller + Termination + Constraints)` 실행 루프."""
        if step.controller != ControllerType.POSITION:
            raise TaskExecutionError(
                "NOT_IMPLEMENTED",
                f"ControllerType.{step.controller.value}는 2·3차 확장 예약 항목입니다.",
            )

        constraints = step.constraints
        bounds = constraints.workspace_bounds or self.zone_config.bounds
        step.termination.reset()

        start_pose: Optional[List[float]] = None
        goal_pose: Optional[List[float]] = None
        start_joints: Optional[List[float]] = None
        goal_joints: Optional[List[float]] = None
        cmd_summary = step.describe()
        ref = 0

        if isinstance(step.generator, TargetPose):
            ref = step.generator.ref
            start_pose = self.arm.get_pose(ref=ref)
            raw_goal = (
                [start_pose[i] + step.generator.pose_mm[i] for i in range(6)]
                if step.generator.relative
                else list(step.generator.pose_mm)
            )
            if constraints.keep_level:
                raw_goal = apply_keep_level_pose(
                    raw_goal, start_pose, delivery_yaw_offset_deg=0.0
                )
            if ref == 0 and not bounds.contains_xyz(raw_goal[0], raw_goal[1], raw_goal[2]):
                raise TaskExecutionError(
                    "OUT_OF_WORKSPACE",
                    f"ArmStep({step.label}) 목표가 작업 영역 밖입니다: "
                    f"({raw_goal[0]:.1f}, {raw_goal[1]:.1f}, {raw_goal[2]:.1f})",
                )
            goal_pose = raw_goal
            vel = step.generator.vel_mm_s or constraints.travel_speed_mm_s
            far_mm = math.dist(start_pose[:3], goal_pose[:3])
            default_limit = far_mm / max(1.0, vel) * 2.5 + 15.0
            cmd_summary["resolved_goal_pose"] = list(goal_pose)
            cmd_summary["resolved_vel_mm_s"] = vel
        elif isinstance(step.generator, TargetJoints):
            start_joints = self.arm.get_joints()
            goal_joints = (
                [start_joints[i] + step.generator.joints_deg[i] for i in range(6)]
                if step.generator.relative
                else list(step.generator.joints_deg)
            )
            vel_j = step.generator.vel_deg_s or constraints.joint_speed_deg_s
            max_deg = joint_gap(start_joints, goal_joints)
            default_limit = max_deg / max(1.0, vel_j) * 2.5 + 15.0
            cmd_summary["resolved_goal_joints"] = list(goal_joints)
            cmd_summary["resolved_vel_deg_s"] = vel_j
        elif isinstance(step.generator, HoldCurrent):
            start_pose = self.arm.get_pose(ref=0)
            default_limit = max(1.0, float(constraints.handover_timeout_s) + 5.0)
        else:
            raise TaskExecutionError(
                "NOT_IMPLEMENTED",
                f"지원하지 않는 Generator입니다: {type(step.generator).__name__}",
            )

        if recorder is not None:
            recorder.record_primitive_cmd(cmd_summary)

        base_force = np.asarray(self.arm.get_tool_force(ref=ref), dtype=np.float64)
        safety_limit = float(constraints.safety_max_force_n)
        limit_s = float(step.timeout_s) if step.timeout_s is not None else default_limit
        max_delta_seen = 0.0

        # 명령 송출 (`HoldCurrent`는 변위 0 유지이므로 이동 명령 생략)
        if isinstance(step.generator, TargetPose):
            assert goal_pose is not None
            vel = step.generator.vel_mm_s or constraints.travel_speed_mm_s
            self.arm.send_move_line(
                goal_pose,
                vel,
                vel,
                rot_vel=step.generator.rot_vel_deg_s,
                rot_acc=step.generator.rot_vel_deg_s,
                ref=ref,
                mode=0,
            )
        elif isinstance(step.generator, TargetJoints):
            assert goal_joints is not None
            vel_j = step.generator.vel_deg_s or constraints.joint_speed_deg_s
            self.arm.send_move_joint(goal_joints, vel_j, vel_j, mode=0)

        begin = quiet_since = time.monotonic()
        deadline = begin + limit_s
        last_pose = start_pose
        last_joints = start_joints
        is_hold = isinstance(step.generator, HoldCurrent)

        try:
            while True:
                self.arm.spin_once(step.poll_dt_s)
                now = time.monotonic()

                # 1) 사용자 취소 최우선 확인
                if cancel_event is not None and cancel_event.is_set():
                    self._safe_stop_arm()
                    raise ArmCanceled(f"ArmStep({step.label}) 실행 중 사용자 취소 요청이 접수되었습니다.")

                # 2) 로봇 제어기 상태 이상 확인
                state = self.arm.get_robot_state()
                if state not in (1, 2):
                    self._safe_stop_arm()
                    sname = ROBOT_STATE_NAMES.get(state, str(state))
                    raise ArmError(f"로봇이 비정상 상태입니다 (state={state}/{sname}).")

                # 3) 하드 안전 외력 상한 (비상 정지) — 정상 종료 ForceExceed보다 항상 먼저 평가!
                cur_force = np.asarray(self.arm.get_tool_force(ref=ref), dtype=np.float64)
                delta_norm = force_delta_norm(cur_force, base_force)
                if delta_norm > max_delta_seen:
                    max_delta_seen = delta_norm
                if hasattr(self.arm, "update_force_delta"):
                    self.arm.update_force_delta(delta_norm)
                if safety_limit > 0.0 and delta_norm > safety_limit:
                    self._safe_stop_arm()
                    raise ArmForceExceeded(
                        delta_norm,
                        safety_limit,
                        f"안전 외력 상한 초과로 비상 정지했습니다 ({delta_norm:.1f} N > {safety_limit:.1f} N).",
                    )

                # 4) 현재 위치 / 정지 안정화 시간 갱신
                here_pose: Optional[List[float]] = None
                here_joints: Optional[List[float]] = None
                busy = False
                if isinstance(step.generator, TargetPose):
                    here_pose = self.arm.get_pose(ref=ref)
                    busy = self.arm.is_motion_busy()
                    d_step, r_step = pose_gap(here_pose, last_pose or here_pose)
                    if busy or d_step > 0.2 or r_step > 0.2:
                        quiet_since = now
                        last_pose = here_pose
                elif isinstance(step.generator, TargetJoints):
                    here_joints = self.arm.get_joints()
                    busy = self.arm.is_joint_motion_busy()
                    if busy or joint_gap(here_joints, last_joints or here_joints) > 0.15:
                        quiet_since = now
                        last_joints = here_joints
                else:
                    here_pose = self.arm.get_pose(ref=0)

                obs = StepObservation(
                    now_s=now,
                    elapsed_s=now - begin,
                    quiet_s=now - quiet_since,
                    pose=here_pose,
                    goal_pose=goal_pose,
                    joints=here_joints,
                    goal_joints=goal_joints,
                    force=cur_force,
                    base_force=base_force,
                    busy=busy,
                    robot_state=state,
                )

                # 5) 정상 종료 조건 평가 (`ReachPose`, `ForceExceed`, `ExternalSignal`, `Timeout`, `AnyOf`)
                reason = step.termination.check(obs)
                if reason is not None:
                    # ForceExceed나 ExternalSignal 등 이동 중 조기 정상 완료 시 깔끔히 감속 정지
                    if not is_hold and not reason.startswith("Reach"):
                        self._safe_stop_arm()
                    self.arm.moving = False
                    return StepOutcome(
                        step_type="ArmStep",
                        label=step.label,
                        terminated_by=reason,
                        duration_s=now - begin,
                        final_pose=here_pose,
                        final_joints=here_joints,
                        max_force_delta_n=max_delta_seen,
                        command_summary=cmd_summary,
                    )

                # 6) 목표 미도달 조기 정지(Short-stop) 감지 (`HoldCurrent` 제외)
                if not is_hold and not busy and (now - quiet_since >= 0.45) and (now - begin >= 0.35):
                    if goal_pose is not None and here_pose is not None:
                        left_mm, left_deg = pose_gap(here_pose, goal_pose)
                        self._safe_stop_arm()
                        raise ArmError(
                            f"ArmStep({step.label})이 목표까지 {left_mm:.1f} mm, {left_deg:.1f}도 남기고 멈췄습니다."
                        )
                    if goal_joints is not None and here_joints is not None:
                        left_deg = joint_gap(here_joints, goal_joints)
                        self._safe_stop_arm()
                        raise ArmError(
                            f"ArmStep({step.label})이 목표 관절각까지 {left_deg:.1f}도 남기고 멈췄습니다."
                        )

                # 7) 안전 시간 초과
                if now > deadline:
                    self._safe_stop_arm()
                    raise ArmError(f"ArmStep({step.label}) 실행 시간이 초과되었습니다 ({limit_s:.1f} s).")
        finally:
            self.arm.moving = False

    # ----- 통일 프리미티브 실행: GripStep -----

    def execute_grip_step(
        self,
        step: GripStep,
        *,
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> StepOutcome:
        """단일 `GripStep(width_mm, force_n, expect_object)` 실행 + 사후 조건 검증."""
        cmd_summary = step.describe()
        if recorder is not None:
            recorder.record_primitive_cmd(cmd_summary)

        begin = time.monotonic()
        fb = self.gripper.move_to_width(
            step.width_mm,
            step.force_n,
            wait=True,
            cancel_event=cancel_event,
            timeout=step.timeout_s,
        )
        duration = time.monotonic() - begin

        if step.expect_object is True and not fb.grip_detected:
            raise GraspMissedError(
                f"GripStep({step.label}) 완료 후 물체가 감지되지 않았습니다 "
                f"(width={fb.width_mm}, force={step.force_n:.1f} N)."
            )

        return StepOutcome(
            step_type="GripStep",
            label=step.label,
            terminated_by="GripStalled" if fb.stalled else "GripReached",
            duration_s=duration,
            final_width_mm=fb.width_mm,
            grip_detected=fb.grip_detected,
            command_summary=cmd_summary,
        )

    # ----- 공통 파지 서브루틴 (`pick`) -----

    def _execute_pick(self, command: TaskCommand, ctx: _RunContext) -> Dict[str, Any]:
        if command.target is None:
            raise TaskExecutionError("INVALID_TARGET", f"{ctx.action} 태스크에는 target이 필요합니다.")

        self._emit_event(ctx, TaskPhase.PRECHECK, "plan_pick", {"target": command.target.name})
        cur_pose = self.arm.get_pose(ref=0)
        plan = compute_pick_plan(
            command.target,
            cur_pose,
            self.zone_config,
            ctx.constraints,
            hand_eye_matrix=self._load_hand_eye(),
            jitter=command.execution_jitter,
        )
        ctx.tip_above_table_mm = float(plan["tip_above_table_mm"])

        # 파지 전 그리퍼 열기
        self._emit_event(ctx, TaskPhase.APPROACH, "pre_open_gripper")
        ctx.step_history.append(
            self.execute_grip_step(
                GripStep(
                    width_mm=plan["open_width_mm"],
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label="pre_open",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 접근 이동 (수직 상승 → 상공 이동 → [선택 DART 오프셋 경유] → 목표 상공)
        self._emit_event(ctx, TaskPhase.APPROACH, "move_to_approach", {"spot_mm": plan["spot_mm"]})
        travel_c = ctx.constraints.copy_with(keep_level=False)
        for lbl, pose in (
            ("pick_up", plan["up"]),
            ("pick_over", plan["over"]),
            *([] if plan["dart_above"] is None else [("pick_dart_offset", plan["dart_above"])]),
            ("pick_above", plan["above"]),
        ):
            ctx.step_history.append(
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                        termination=ReachPose(),
                        constraints=travel_c,
                        label=lbl,
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )

        # 하강 (저속 + 비상 외력 감시)
        self._emit_event(ctx, TaskPhase.DESCEND, "descend_to_grasp")
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(plan["grip"], vel_mm_s=ctx.constraints.descend_speed_mm_s),
                    termination=ReachPose(),
                    constraints=travel_c,
                    label="pick_descend",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 파지 (`expect_object=True`, 실패 시 옵션 재시도 또는 안전 상승 후 GRASP_MISSED)
        self._emit_event(ctx, TaskPhase.GRASP, "close_gripper", {"force_n": ctx.constraints.grip_force_n})
        try:
            ctx.step_history.append(
                self.execute_grip_step(
                    GripStep(
                        width_mm=0.0,
                        force_n=ctx.constraints.grip_force_n,
                        expect_object=True,
                        label="pick_grasp",
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )
        except GraspMissedError:
            # 빈손 확정: 그리퍼 열고 안전 높이 복귀
            ctx.holding_object = False
            self._holding_object = False
            try:
                self.execute_grip_step(
                    GripStep(width_mm=MAX_WIDTH_MM, force_n=ctx.constraints.grip_force_n, label="missed_reopen"),
                    recorder=ctx.recorder,
                )
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(plan["above"], vel_mm_s=ctx.constraints.descend_speed_mm_s),
                        termination=ReachPose(),
                        constraints=travel_c,
                        label="missed_retreat",
                    ),
                    recorder=ctx.recorder,
                )
            except Exception:
                pass
            raise

        ctx.holding_object = True
        self._holding_object = True

        # 들어올리기 (컵 등 keep_level 반영)
        self._emit_event(ctx, TaskPhase.LIFT, "lift_object")
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(plan["lift"], vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=ctx.constraints,
                    label="pick_lift",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        return plan

    def _resolve_destination_pose(
        self, dest: DestinationSpec, default_zone: str
    ) -> List[float]:
        if dest.base_pose_mm is not None:
            if len(dest.base_pose_mm) != 6:
                raise TaskExecutionError("INVALID_DESTINATION", "destination.base_pose_mm는 6D 좌표여야 합니다.")
            return list(dest.base_pose_mm)
        zone_name = dest.zone or default_zone
        if zone_name not in self.zone_config.zones:
            raise TaskExecutionError(
                "UNKNOWN_ZONE",
                f"알 수 없는 구역명입니다: '{zone_name}' (등록 구역: {sorted(self.zone_config.zones)})",
            )
        return list(self.zone_config.zones[zone_name])

    def _execute_place_at_pose(
        self,
        dest_pose: List[float],
        ctx: _RunContext,
        *,
        step_prefix: str = "place",
    ) -> StepOutcome:
        """물체를 들고 있는 상태에서 지정 6D 포즈로 이동 → 소프트 터치 하강 → 해제 → 상승."""
        bounds = ctx.constraints.workspace_bounds or self.zone_config.bounds
        if not bounds.contains_xyz(dest_pose[0], dest_pose[1], dest_pose[2]):
            raise TaskExecutionError(
                "OUT_OF_WORKSPACE",
                f"배치 목적지가 작업 영역 밖입니다: ({dest_pose[0]:.1f}, {dest_pose[1]:.1f}, {dest_pose[2]:.1f})",
            )

        above_z = min(dest_pose[2] + float(ctx.constraints.approach_clearance_mm), bounds.max_z_mm)
        above_pose = [dest_pose[0], dest_pose[1], above_z, dest_pose[3], dest_pose[4], dest_pose[5]]

        # 1) 상공 이동
        self._emit_event(ctx, TaskPhase.TRANSPORT, f"{step_prefix}_transport", {"above_pose": above_pose})
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(above_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=ctx.constraints,
                    label=f"{step_prefix}_above",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 2) 소프트 터치 복합 종료 하강 (`ReachPose` OR `ForceExceed("z", touch_force_n)`)
        #    참고: 실기 제어기 반력 부호에 무관하게 Z축 접촉을 안전 감지하기 위해 축 절대값 `"z"` 사용
        self._emit_event(ctx, TaskPhase.DELIVER, f"{step_prefix}_descend_soft_touch")
        descend_outcome = self.execute_arm_step(
            ArmStep(
                generator=TargetPose(dest_pose, vel_mm_s=ctx.constraints.descend_speed_mm_s),
                termination=AnyOf(
                    ReachPose(),
                    ForceExceed("z", ctx.constraints.touch_force_n),
                ),
                constraints=ctx.constraints,
                label=f"{step_prefix}_descend",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
        ctx.step_history.append(descend_outcome)

        # 3) 그리퍼 해제
        self._emit_event(
            ctx,
            TaskPhase.RELEASE,
            f"{step_prefix}_release",
            {"descend_terminated_by": descend_outcome.terminated_by},
        )
        ctx.step_history.append(
            self.execute_grip_step(
                GripStep(
                    width_mm=MAX_WIDTH_MM,
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label=f"{step_prefix}_open",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        ctx.holding_object = False
        self._holding_object = False

        # 4) 수직 안전 후퇴
        self._emit_event(ctx, TaskPhase.RETREAT, f"{step_prefix}_retreat")
        retreat_c = ctx.constraints.copy_with(keep_level=False)
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(above_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=retreat_c,
                    label=f"{step_prefix}_retreat",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        return descend_outcome

    # ----- 메인 태스크 실행 진입점 -----

    def run(
        self,
        command: TaskCommand,
        *,
        cancel_event: Optional[threading.Event] = None,
        confirm_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
        check_ready: bool = False,
        bag_path: Optional[str] = None,
    ) -> TaskResult:
        """`TaskCommand`를 실행하고 항상 구조화된 `TaskResult`를 반환합니다."""
        started = time.monotonic()
        canonical_action, handler, exists = self.registry.get(command.action)

        overrides: Dict[str, Any] = {}
        if isinstance(command.constraints, Constraints):
            resolved_constraints = command.constraints.copy_with(
                workspace_bounds=command.constraints.workspace_bounds or self.zone_config.bounds
            )
        else:
            if isinstance(command.constraints, dict):
                overrides.update(command.constraints)
            if command.grip_force_n is not None:
                overrides["grip_force_n"] = command.grip_force_n
            if command.speed_mm_s is not None:
                overrides["travel_speed_mm_s"] = command.speed_mm_s
            resolved_constraints = resolve_constraints(
                label=command.target.name if command.target is not None else "",
                zone_config=self.zone_config,
                recommended_force_n=(
                    command.target.recommended_force_n if command.target is not None else None
                ),
                overrides=overrides,
            )

        ctx = _RunContext(
            task_id=command.task_id,
            action=canonical_action,
            constraints=resolved_constraints,
            cancel_event=cancel_event,
            confirm_event=confirm_event,
            recorder=recorder,
            holding_object=self._holding_object,
        )

        # 에피소드 맥락 기록 (VLM/IL 학습용 원본 발화 · 시선 · 타깃 · 제약 보존)
        if recorder is not None:
            recorder.record_episode_context(
                {
                    "task_id": command.task_id,
                    "action": canonical_action,
                    "raw_utterance": command.raw_utterance,
                    "dialogue_history": list(command.dialogue_history),
                    "gaze_context": dict(command.gaze_context),
                    "target": command.target.to_dict() if command.target is not None else None,
                    "secondary_target": (
                        command.secondary_target.to_dict()
                        if command.secondary_target is not None
                        else None
                    ),
                    "destination": command.destination.to_dict(),
                    "constraints": resolved_constraints.to_dict(),
                    "release_mode": command.release_mode,
                    "execution_jitter": command.execution_jitter.to_dict(),
                    "environment": command.environment,
                }
            )

        if not exists or handler is None:
            status = TaskStatus.NOT_IMPLEMENTED if exists else TaskStatus.FAILED
            err = "NOT_IMPLEMENTED" if exists else "UNKNOWN_ACTION"
            msg = (
                f"'{canonical_action}' 태스크는 카탈로그에 예약되어 있으나 아직 미구현입니다."
                if exists
                else f"등록되지 않은 태스크입니다: '{command.action}'"
            )
            self._emit_event(ctx, TaskPhase.PRECHECK, "task_rejected", {"error_code": err})
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=status,
                phase=TaskPhase.PRECHECK,
                holding_object=ctx.holding_object,
                error_code=err,
                message=msg,
                duration_s=time.monotonic() - started,
                bag_path=bag_path,
            )

        try:
            if check_ready:
                self._emit_event(ctx, TaskPhase.PRECHECK, "check_ready")
                try:
                    self.arm.check_ready(expected_tcp=self.zone_config.default_tcp_name)
                except ArmError as exc:
                    raise TaskExecutionError("NOT_READY", str(exc)) from exc

            self._emit_event(ctx, TaskPhase.PRECHECK, "task_start")
            done_msg = handler(self, command, ctx)
            self._emit_event(ctx, ctx.phase, "task_succeeded", {"message": done_msg})
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.SUCCEEDED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="",
                message=done_msg,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmCanceled as exc:
            # Fail-Hold 불변식: 중단 시 팔은 이미 정지, 그리퍼는 열지 않고 파지 상태 유지!
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "CANCELED")
            self._emit_event(
                ctx,
                ctx.phase,
                "task_canceled",
                {"error_code": "CANCELED", "fail_hold": ctx.holding_object, "message": str(exc)},
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.CANCELED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="CANCELED",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmForceExceeded as exc:
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "FORCE_EXCEEDED")
            self._emit_event(
                ctx,
                ctx.phase,
                "task_failed",
                {"error_code": "FORCE_EXCEEDED", "delta_n": exc.delta_n, "limit_n": exc.limit_n},
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="FORCE_EXCEEDED",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except TaskExecutionError as exc:
            hint = exc.recovery_hint or self._build_recovery_hint(
                ctx.phase, ctx.holding_object, exc.error_code
            )
            self._emit_event(
                ctx,
                ctx.phase,
                "task_failed",
                {"error_code": exc.error_code, "message": str(exc)},
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code=exc.error_code,
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except GripperError as exc:
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "GRIPPER_ERROR")
            self._emit_event(
                ctx, ctx.phase, "task_failed", {"error_code": "GRIPPER_ERROR", "message": str(exc)}
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="GRIPPER_ERROR",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmError as exc:
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "ARM_ERROR")
            self._emit_event(
                ctx, ctx.phase, "task_failed", {"error_code": "ARM_ERROR", "message": str(exc)}
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="ARM_ERROR",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

    @staticmethod
    def _build_recovery_hint(phase: TaskPhase, holding_object: bool, error_code: str) -> str:
        if holding_object:
            return (
                f"[Fail-Hold] {phase.value} 단계에서 중단({error_code})되어 물체를 계속 잡고 있습니다. "
                "사용자 확인 후 recover_place_down()(안전 구역 배치) 또는 recover_release()(현재 위치 해제)를 호출하세요."
            )
        return (
            f"{phase.value} 단계에서 중단({error_code})되었습니다. "
            "주변 안전 확인 후 RETURN_LOOKOUT으로 관찰 자세에 복귀하세요."
        )

    # ----- Fail-Hold 복구 헬퍼 (사용자 확인 후 호출) -----

    def recover_release(
        self,
        *,
        task_id: str = "recover-release",
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> TaskResult:
        """Fail-Hold 상태에서 사용자 확인을 받아 현재 위치에서 그리퍼를 엽니다."""
        started = time.monotonic()
        constraints = resolve_constraints(zone_config=self.zone_config)
        ctx = _RunContext(
            task_id=task_id,
            action="RECOVER_RELEASE",
            constraints=constraints,
            cancel_event=cancel_event,
            confirm_event=None,
            recorder=recorder,
            phase=TaskPhase.RECOVER,
            holding_object=self._holding_object,
        )
        try:
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_release_start")
            ctx.step_history.append(
                self.execute_grip_step(
                    GripStep(width_mm=MAX_WIDTH_MM, force_n=constraints.grip_force_n, label="recover_open"),
                    cancel_event=cancel_event,
                    recorder=recorder,
                )
            )
            ctx.holding_object = False
            self._holding_object = False
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_release_done")
            return TaskResult(
                task_id=task_id,
                action="RECOVER_RELEASE",
                status=TaskStatus.SUCCEEDED,
                phase=TaskPhase.RECOVER,
                holding_object=False,
                message="현재 위치에서 안전하게 그리퍼를 열었습니다.",
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task_id,
                action="RECOVER_RELEASE",
                status=TaskStatus.FAILED,
                phase=TaskPhase.RECOVER,
                holding_object=ctx.holding_object,
                error_code="RECOVER_ERROR",
                message=str(exc),
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )

    def recover_place_down(
        self,
        *,
        zone: str = "safe_drop",
        task_id: str = "recover-place-down",
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> TaskResult:
        """Fail-Hold 상태에서 들고 있는 물체를 안전 구역(`safe_drop`)에 내려놓습니다."""
        started = time.monotonic()
        constraints = resolve_constraints(zone_config=self.zone_config)
        ctx = _RunContext(
            task_id=task_id,
            action="RECOVER_PLACE_DOWN",
            constraints=constraints,
            cancel_event=cancel_event,
            confirm_event=None,
            recorder=recorder,
            phase=TaskPhase.RECOVER,
            holding_object=self._holding_object,
        )
        try:
            dest_pose = self._resolve_destination_pose(DestinationSpec(zone=zone), "safe_drop")
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_place_down_start", {"zone": zone})
            self._execute_place_at_pose(dest_pose, ctx, step_prefix="recover")
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_place_down_done")
            return TaskResult(
                task_id=task_id,
                action="RECOVER_PLACE_DOWN",
                status=TaskStatus.SUCCEEDED,
                phase=TaskPhase.RETREAT,
                holding_object=False,
                message=f"안전 구역('{zone}')에 물체를 내려놓고 복귀했습니다.",
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task_id,
                action="RECOVER_PLACE_DOWN",
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="RECOVER_ERROR",
                message=str(exc),
                recovery_hint=self._build_recovery_hint(ctx.phase, ctx.holding_object, "RECOVER_ERROR"),
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )


# ---------------------------------------------------------------------------
# Wave 1 태스크 레시피 구현
# ---------------------------------------------------------------------------

def _skill_handover(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`HANDOVER`: pick → 전달 구역 이동 → 하이브리드 HoldCurrent(당김 OR 확인) → 해제 → 후퇴."""
    executor._execute_pick(command, ctx)

    dest_pose = executor._resolve_destination_pose(command.destination, "user_handover")
    if ctx.constraints.keep_level:
        cur = executor.arm.get_pose(ref=0)
        dest_pose = apply_keep_level_pose(
            dest_pose, cur, delivery_yaw_offset_deg=ctx.constraints.delivery_yaw_offset_deg
        )

    executor._emit_event(ctx, TaskPhase.TRANSPORT, "move_to_handover", {"dest_pose": dest_pose})
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(dest_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=ctx.constraints,
                label="handover_transport",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 하이브리드 해제 대기 (`ArmStep(HoldCurrent, ...)`)
    mode = command.release_mode
    executor._emit_event(ctx, TaskPhase.DELIVER, "await_handover_release", {"release_mode": mode})
    release_reason = "immediate"

    if mode != "immediate":
        terms: List[Termination] = []
        if mode in ("hybrid", "force_pull"):
            terms.append(ForceExceed("norm", ctx.constraints.pull_threshold_n))
        if mode in ("hybrid", "confirm") and ctx.confirm_event is not None:
            terms.append(ExternalSignal(ctx.confirm_event, name="user_confirm"))
        if mode == "confirm" and ctx.confirm_event is None:
            raise TaskExecutionError(
                "MISSING_CONFIRM_SIGNAL",
                "release_mode='confirm'이지만 confirm_event가 제공되지 않았습니다.",
            )
        terms.append(Timeout(ctx.constraints.handover_timeout_s))

        hold_outcome = executor.execute_arm_step(
            ArmStep(
                generator=HoldCurrent(),
                termination=AnyOf(*terms),
                constraints=ctx.constraints,
                label="handover_hold_wait",
                timeout_s=ctx.constraints.handover_timeout_s + 2.0,
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
        ctx.step_history.append(hold_outcome)
        release_reason = hold_outcome.terminated_by

        # 불변식: 대기 타임아웃만 발생했다면 절대 물체를 놓지 않고 Fail-Hold로 안전 종료!
        if release_reason.startswith("Timeout("):
            raise TaskExecutionError(
                "HANDOVER_TIMEOUT",
                f"핸드오버 수령 대기 시간이 초과되었습니다 ({ctx.constraints.handover_timeout_s:.1f} s).",
                recovery_hint=(
                    "[Fail-Hold] 물체를 계속 잡고 있습니다. "
                    "다시 전달을 시도하거나 안전 구역에 내려놓으세요."
                ),
            )

    # 그리퍼 해제
    executor._emit_event(ctx, TaskPhase.RELEASE, "handover_release", {"trigger": release_reason})
    ctx.step_history.append(
        executor.execute_grip_step(
            GripStep(
                width_mm=MAX_WIDTH_MM,
                force_n=ctx.constraints.grip_force_n,
                expect_object=None,
                label="handover_open",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    ctx.holding_object = False
    executor._holding_object = False

    # 안전 후퇴 (사용자 방향에서 약간 뒤·위로 물러남)
    executor._emit_event(ctx, TaskPhase.RETREAT, "handover_retreat")
    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    cur = executor.arm.get_pose(ref=0)
    retreat_pose = [
        max(bounds.area_x_mm[0] + 10.0, cur[0] - 60.0),
        cur[1],
        min(bounds.max_z_mm, cur[2] + 40.0),
        cur[3],
        cur[4],
        cur[5],
    ]
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(retreat_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=ctx.constraints.copy_with(keep_level=False),
                label="handover_retreat",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return f"물체 전달 완료 (해제 트리거: {release_reason})"


def _skill_place_at(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PLACE_AT`: pick → 목적지 상공 → 소프트 터치 하강 → 해제 → 상승."""
    executor._execute_pick(command, ctx)
    dest_pose = executor._resolve_destination_pose(command.destination, "place_default")
    descend = executor._execute_place_at_pose(dest_pose, ctx, step_prefix="place_at")
    return f"지정 위치 배치 완료 (하강 종료: {descend.terminated_by})"


def _skill_place_on_object(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PLACE_ON_OBJECT` (`PLACE_ON`): pick → 2차 대상 물체 상면 정렬 → 소프트 터치 하강 → 해제 → 상승."""
    if command.secondary_target is None:
        # 2차 대상 없이 destination만 주어진 경우 PLACE_AT로 위임 가능
        if command.destination.zone is not None or command.destination.base_pose_mm is not None:
            return _skill_place_at(executor, command, ctx)
        raise TaskExecutionError(
            "INVALID_TARGET",
            "PLACE_ON_OBJECT에는 2차 배치 대상(secondary_target) 또는 destination이 필요합니다.",
        )

    executor._execute_pick(command, ctx)
    cur = executor.arm.get_pose(ref=0)
    assert command.target is not None
    on_top_pose = compute_place_on_object_pose(
        command.target,
        command.secondary_target,
        cur,
        executor.zone_config,
        ctx.constraints,
        tip_above_table_mm=ctx.tip_above_table_mm,
        hand_eye_matrix=executor._load_hand_eye(),
    )
    descend = executor._execute_place_at_pose(on_top_pose, ctx, step_prefix="place_on")
    return (
        f"'{command.secondary_target.name}' 위에 '{command.target.name}' 배치 완료 "
        f"(하강 종료: {descend.terminated_by})"
    )


def _skill_tidy(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`TIDY` (Wave 1 단건): 정리 트레이 빈 슬롯 할당 → pick → PLACE_AT → 슬롯 점유 갱신."""
    item_name = command.target.name if command.target is not None else "object"
    slot_idx, slot_pose = executor.tidy_slots.acquire(
        item_name=item_name, slot_index=command.destination.slot_index
    )
    executor._execute_pick(command, ctx)
    descend = executor._execute_place_at_pose(slot_pose, ctx, step_prefix=f"tidy_slot{slot_idx}")
    executor.tidy_slots.mark_occupied(slot_idx, item_name)
    return f"정리 트레이 슬롯 #{slot_idx} 배치 완료 (하강 종료: {descend.terminated_by})"


def _skill_return_lookout(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`RETURN_LOOKOUT`: 관찰 자세(`lookout_joints_deg`)로 관절 복귀."""
    executor._emit_event(ctx, TaskPhase.RETREAT, "move_to_lookout")
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetJoints(
                    executor.zone_config.lookout_joints_deg,
                    vel_deg_s=ctx.constraints.joint_speed_deg_s,
                ),
                termination=ReachPose(),
                constraints=ctx.constraints,
                label="return_lookout",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return "관찰 자세(lookout) 복귀 완료"


def build_default_registry() -> SkillRegistry:
    """Wave 1 구현 + Wave 2·3 예약 카탈로그가 모두 등록된 기본 `SkillRegistry`."""
    reg = SkillRegistry()
    # Wave 1 (1차 구현)
    reg.register("HANDOVER", _skill_handover, wave=1, description="물체를 파지해 사용자에게 하이브리드 전달")
    reg.register("PLACE_AT", _skill_place_at, wave=1, description="지정 구역/좌표에 소프트 터치 배치")
    reg.register(
        "PLACE_ON_OBJECT",
        _skill_place_on_object,
        wave=1,
        description="2차 대상 물체 상면에 소프트 터치 올려놓기",
        aliases=("PLACE_ON",),
    )
    reg.register("TIDY", _skill_tidy, wave=1, description="정리 트레이 빈 슬롯에 순차 정리")
    reg.register("RETURN_LOOKOUT", _skill_return_lookout, wave=1, description="관찰 자세 복귀")

    # Wave 2 (확장 예약 — 비파지/준접촉 스킬)
    reg.register("PUSH_SLIDE", None, wave=2, description="얇거나 파지 불가한 물체 밀기/끌어오기")
    reg.register("PRESS", None, wave=2, description="버튼·스위치 외력 기반 누르기")
    reg.register("POUR_TILT", None, wave=2, description="파지 후 기울여 따르기")

    # Wave 3 (학습 정책 교체 예약)
    reg.register("INSERT", None, wave=3, description="접촉 정밀 삽입 (IL / Residual RL)")
    return reg


# ---------------------------------------------------------------------------
# 순수 파이썬 내장 자가 검증 (`python3 robot_tasks.py --self-test`)
# ---------------------------------------------------------------------------

class _FakeArmBackend:
    """ROS 없이 `TaskExecutor` 단위 검증을 위한 결정적 경량 Arm 백엔드."""

    def __init__(self) -> None:
        self.pose = [400.0, 0.0, 320.0, 0.0, 180.0, 0.0]
        self.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        self.force = np.zeros(3, dtype=np.float64)
        self.robot_state = 1
        self.moving = False
        self.stop_calls = 0
        self._target_pose: Optional[List[float]] = None
        self._target_joints: Optional[List[float]] = None
        self._speed = 80.0
        self.on_tick: Optional[Callable[[], None]] = None

    def spin_once(self, timeout_sec: float = 0.02) -> None:
        dt = min(0.05, max(0.01, timeout_sec))
        if self._target_pose is not None:
            dx = [self._target_pose[i] - self.pose[i] for i in range(3)]
            dist = math.hypot(dx[0], dx[1], dx[2])
            step = self._speed * dt * 4.0  # 빠른 오프라인 검증용
            if dist <= step or dist < 1e-6:
                self.pose = list(self._target_pose)
                self._target_pose = None
                self.robot_state = 1
            else:
                s = step / dist
                for i in range(3):
                    self.pose[i] += dx[i] * s
                for i in range(3, 6):
                    self.pose[i] += (self._target_pose[i] - self.pose[i]) * min(1.0, s * 2.0)
                self.robot_state = 2
        elif self._target_joints is not None:
            dj = [self._target_joints[i] - self.joints[i] for i in range(6)]
            md = max(abs(v) for v in dj)
            step = self._speed * dt * 4.0
            if md <= step or md < 1e-6:
                self.joints = list(self._target_joints)
                self._target_joints = None
                self.robot_state = 1
            else:
                s = step / md
                for i in range(6):
                    self.joints[i] += dj[i] * s
                self.robot_state = 2
        if self.on_tick is not None:
            self.on_tick()
        time.sleep(0.002)

    def get_pose(self, ref: int = 0, timeout: float = 3.0) -> List[float]:
        return list(self.pose)

    def get_joints(self, timeout: float = 3.0) -> List[float]:
        return list(self.joints)

    def get_tool_force(self, ref: int = 0, timeout: float = 3.0) -> np.ndarray:
        return self.force.copy()

    def get_robot_state(self, timeout: float = 3.0) -> int:
        return self.robot_state

    def is_motion_busy(self) -> bool:
        return self._target_pose is not None

    def is_joint_motion_busy(self) -> bool:
        return self._target_joints is not None

    def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0) -> None:
        self._target_pose = [float(v) for v in target[:6]]
        self._target_joints = None
        self._speed = max(5.0, float(vel))
        self.robot_state = 2
        self.moving = True

    def send_move_joint(self, target_j6, vel=30.0, acc=None, *, mode=0) -> None:
        self._target_joints = [float(v) for v in target_j6[:6]]
        self._target_pose = None
        self._speed = max(5.0, float(vel))
        self.robot_state = 2
        self.moving = True

    def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None:
        self._target_pose = None
        self._target_joints = None
        self.robot_state = 1
        self.moving = False
        self.stop_calls += 1

    def check_ready(self, **kwargs) -> dict:
        return {"tcp": "GripperDA_v2", "mode": 1, "state": 1}


class _FakeGripperBackend:
    """ROS 없이 `TaskExecutor` 단위 검증을 위한 경량 RG2 백엔드."""

    def __init__(self, virtual_object_mm: Optional[float] = 45.0) -> None:
        self.width_mm: float = MAX_WIDTH_MM
        self.holding: bool = False
        self.virtual_object_mm = virtual_object_mm
        self.last_force_n: float = 15.0

    def move_to_width(self, width_mm, force_n=15.0, *, wait=True, cancel_event=None, timeout=8.0) -> GripFeedback:
        if cancel_event is not None and cancel_event.is_set():
            raise ArmCanceled("그리퍼 취소")
        self.last_force_n = float(force_n)
        target_w = float(width_mm)
        if self.virtual_object_mm is not None and target_w < self.virtual_object_mm <= self.width_mm:
            self.width_mm = self.virtual_object_mm
            self.holding = True
            return GripFeedback(self.width_mm, True, False, True, effort_n=self.last_force_n, source="fake")
        self.width_mm = target_w
        self.holding = False
        return GripFeedback(self.width_mm, False, True, False, effort_n=self.last_force_n, source="fake")

    def cancel(self) -> None:
        pass

    def get_width_mm(self) -> Optional[float]:
        return self.width_mm

    def is_holding(self) -> bool:
        return self.holding


def _self_test() -> None:
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    executor = TaskExecutor(arm, grip, zone_config=cfg)

    # 1) HANDOVER + confirm 시그널 + cup keep_level 자동 적용 검증
    confirm = threading.Event()
    cup = GraspTarget(
        name="cup", base_mm=[380.0, 50.0, 180.0], height_mm=90.0, width_mm=60.0, angle_deg=10.0
    )

    def _fire_confirm_on_deliver(ev: ExecutionEvent) -> None:
        if ev.event == "await_handover_release":
            confirm.set()

    executor.event_callback = _fire_confirm_on_deliver
    res = executor.run(
        TaskCommand(task_id="st-1", action="HANDOVER", target=cup, raw_utterance="컵 가져다 줘"),
        confirm_event=confirm,
    )
    assert res.status == TaskStatus.SUCCEEDED and not res.holding_object, res
    # cup → keep_level=True 적용되어 handover_transport의 ry가 180.0 유지
    transport = [s for s in res.step_history if s.label == "handover_transport"][0]
    assert math.isclose(transport.command_summary["resolved_goal_pose"][4], 180.0), transport
    assert math.isclose(grip.last_force_n, 12.0), grip.last_force_n

    # 2) Wave 2 미구현 태스크 NOT_IMPLEMENTED 반환 검증
    res_ni = executor.run(TaskCommand(task_id="st-2", action="PRESS"))
    assert res_ni.status == TaskStatus.NOT_IMPLEMENTED and res_ni.error_code == "NOT_IMPLEMENTED"

    print("robot_tasks.py pure self-test OK (HANDOVER keep_level/confirm + NOT_IMPLEMENTED)")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("사용법: python3 robot_tasks.py --self-test")
