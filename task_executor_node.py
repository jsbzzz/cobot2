#!/usr/bin/env python3
"""Part 2(`/selected_object`) · Part 4(`TaskCommand`) ↔ Part 3(`TaskExecutor`) ROS 2 통합 실행 노드.

인터페이스 계약 (`docs/package_structure.md` 준수):
  구독 토픽:
    - `/selected_object`       (`std_msgs/msg/String`, JSON `GraspTarget`)
    - `/cobot2/task_command`   (`std_msgs/msg/String`, JSON `TaskCommand`)
    - `/cobot2/task_cancel`    (`std_msgs/msg/Empty`) — 즉시 `arm.stop()` + Fail-Hold
    - `/cobot2/handover_confirm` (`std_msgs/msg/Empty`) — `HANDOVER` 수령 확인 시그널
  발행 토픽:
    - `/cobot2/task_event`     (`std_msgs/msg/String`, JSON `ExecutionEvent`)
    - `/cobot2/task_result`    (`std_msgs/msg/String`, JSON `TaskResult`)
  제공 서비스 (`std_srvs/srv/Trigger`):
    - `/cobot2/cancel_task`        — 진행 중인 태스크 즉시 취소 (Fail-Hold)
    - `/cobot2/confirm_handover`   — `HANDOVER` 수령 확인 발송
    - `/cobot2/recover_place_down` — Fail-Hold 상태에서 `safe_drop` 구역에 안전 배치
    - `/cobot2/recover_release`    — Fail-Hold 상태에서 현재 위치 그리퍼 해제
    - `/cobot2/reset_tidy_slots`   — 정리 트레이 슬롯 점유 상태 초기화
    - `/cobot2/get_status`         — 현재 노드/로봇/그리퍼 상태 JSON 조회

사용 예:
  # 1) 헤드리스 ROS 2 토픽/서비스 통합 자가 검증 (합동 Mock)
  python3 task_executor_node.py --self-test

  # 2) 합동 Mock 내장 실행 (다른 터미널에서 ros2 topic pub / ros2 service call로 테스트)
  python3 task_executor_node.py --mock

  # 3) m0609_rg2_bringup mode:=virtual 연동 (RViz 3D 경로 리허설)
  python3 task_executor_node.py --ros-args -p environment:=virtual -p virtual_assume_grasp:=true

  # 4) 실기 브링업 연동 (MCAP 녹화 포함)
  python3 task_executor_node.py --ros-args -p environment:=real -p check_ready_before_task:=true -p record_bag:=true
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

from bag_recorder import BagRecorder, PROFILE_DEBUG, make_episode_dir
from m0609_arm import M0609Arm
from robot_tasks import (
    ExecutionEvent,
    GraspTarget,
    TaskCommand,
    TaskExecutor,
    TaskPhase,
    TaskResult,
    TaskStatus,
    create_rg2_adapter,
    load_zone_config,
)


def _configure_local_dds() -> None:
    local_xml = Path(__file__).resolve().parent / "config" / "cyclonedds" / "cyclonedds.xml"
    if local_xml.is_file():
        os.environ["CYCLONEDDS_URI"] = f"file://{local_xml}"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def _create_executor_node(
    *,
    arm_override=None,
    gripper_override=None,
    param_overrides: Optional[Dict[str, Any]] = None,
):
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from std_msgs.msg import Empty, String
    from std_srvs.srv import Trigger

    class TaskExecutorNode(Node):
        def __init__(self):
            overrides = [
                Parameter(k, value=v) for k, v in (param_overrides or {}).items()
            ]
            super().__init__("cobot2_task_executor", parameter_overrides=overrides)
            self.cb_group = ReentrantCallbackGroup()

            self.declare_parameter("namespace", "/dsr01")
            self.declare_parameter("controller", "dsr_controller2")
            self.declare_parameter("rg2_action_name", "/onrobot/gripper_cmd")
            self.declare_parameter("zones_config", "")
            self.declare_parameter("selected_object_topic", "/selected_object")
            self.declare_parameter("task_command_topic", "/cobot2/task_command")
            self.declare_parameter("task_event_topic", "/cobot2/task_event")
            self.declare_parameter("task_result_topic", "/cobot2/task_result")
            self.declare_parameter("environment", "real")
            self.declare_parameter("use_rt_topics", True)
            self.declare_parameter("virtual_assume_grasp", False)
            self.declare_parameter("check_ready_before_task", False)
            self.declare_parameter("target_max_age_s", 10.0)
            self.declare_parameter("record_bag", False)
            self.declare_parameter("bag_profile", PROFILE_DEBUG)
            self.declare_parameter("bag_dir", "results/bags")
            self.declare_parameter("rg2_probe_timeout_s", 1.0)

            ns = str(self.get_parameter("namespace").value)
            ctrl = str(self.get_parameter("controller").value)
            act_name = str(self.get_parameter("rg2_action_name").value)
            zones_path = str(self.get_parameter("zones_config").value).strip()
            self.environment = str(self.get_parameter("environment").value)
            use_rt = bool(self.get_parameter("use_rt_topics").value)
            virtual_assume_grasp = bool(self.get_parameter("virtual_assume_grasp").value)
            self.check_ready_before_task = bool(self.get_parameter("check_ready_before_task").value)
            self.target_max_age_s = float(self.get_parameter("target_max_age_s").value)
            self.record_bag = bool(self.get_parameter("record_bag").value)
            self.bag_profile = str(self.get_parameter("bag_profile").value)
            self.bag_dir = str(self.get_parameter("bag_dir").value)
            probe_s = float(self.get_parameter("rg2_probe_timeout_s").value)

            self.zone_config = load_zone_config(zones_path if zones_path else None)
            self.arm = arm_override if arm_override is not None else M0609Arm(
                self,
                namespace=ns,
                controller=ctrl,
                use_rt_topics=use_rt,
                spin_fn=time.sleep,
                callback_group=self.cb_group,
            )
            self.gripper = gripper_override if gripper_override is not None else create_rg2_adapter(
                self,
                action_name=act_name,
                spin_fn=time.sleep,
                callback_group=self.cb_group,
                probe_timeout_s=probe_s,
                virtual_assume_grasp=virtual_assume_grasp,
            )

            self._lock = threading.Lock()
            self._busy = False
            self._active_task_id: Optional[str] = None
            self._cancel_event = threading.Event()
            self._confirm_event = threading.Event()
            self._latest_target: Optional[GraspTarget] = None
            self._latest_target_mono: float = 0.0
            self._last_result: Optional[dict] = None

            sel_topic = str(self.get_parameter("selected_object_topic").value)
            cmd_topic = str(self.get_parameter("task_command_topic").value)
            ev_topic = str(self.get_parameter("task_event_topic").value)
            res_topic = str(self.get_parameter("task_result_topic").value)

            self.event_pub = self.create_publisher(String, ev_topic, 20)
            self.result_pub = self.create_publisher(String, res_topic, 10)

            self.executor_engine = TaskExecutor(
                self.arm,
                self.gripper,
                zone_config=self.zone_config,
                event_callback=self._on_exec_event,
            )

            self.create_subscription(
                String, sel_topic, self._on_selected_object, 10, callback_group=self.cb_group
            )
            self.create_subscription(
                String, cmd_topic, self._on_task_command, 10, callback_group=self.cb_group
            )
            self.create_subscription(
                Empty, "/cobot2/task_cancel", self._on_cancel_msg, 10, callback_group=self.cb_group
            )
            self.create_subscription(
                Empty,
                "/cobot2/handover_confirm",
                self._on_confirm_msg,
                10,
                callback_group=self.cb_group,
            )

            self.create_service(
                Trigger, "/cobot2/cancel_task", self._srv_cancel, callback_group=self.cb_group
            )
            self.create_service(
                Trigger, "/cobot2/confirm_handover", self._srv_confirm, callback_group=self.cb_group
            )
            self.create_service(
                Trigger,
                "/cobot2/recover_place_down",
                self._srv_recover_place_down,
                callback_group=self.cb_group,
            )
            self.create_service(
                Trigger,
                "/cobot2/recover_release",
                self._srv_recover_release,
                callback_group=self.cb_group,
            )
            self.create_service(
                Trigger,
                "/cobot2/reset_tidy_slots",
                self._srv_reset_tidy_slots,
                callback_group=self.cb_group,
            )
            self.create_service(
                Trigger, "/cobot2/get_status", self._srv_get_status, callback_group=self.cb_group
            )

            self.get_logger().info(
                f"cobot2_task_executor ready | env={self.environment} "
                f"virtual_assume_grasp={virtual_assume_grasp} "
                f"record_bag={self.record_bag}({self.bag_profile}) "
                f"gripper={type(self.gripper).__name__}"
            )

        def _publish_json(self, pub, payload: Dict[str, Any]) -> None:
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False, default=str)
            pub.publish(msg)

        def _on_exec_event(self, ev: ExecutionEvent) -> None:
            self._publish_json(self.event_pub, ev.to_dict())

        def _on_selected_object(self, msg) -> None:
            try:
                data = json.loads(msg.data)
                target = GraspTarget.from_dict(data)
            except Exception as exc:
                self.get_logger().warning(f"/selected_object JSON 파싱 실패: {exc}")
                return
            with self._lock:
                self._latest_target = target
                self._latest_target_mono = time.monotonic()

        def _on_cancel_msg(self, _msg) -> None:
            self._trigger_cancel()

        def _on_confirm_msg(self, _msg) -> None:
            self._confirm_event.set()
            self.get_logger().info("핸드오버 확인 시그널(/cobot2/handover_confirm) 수신")

        def _trigger_cancel(self) -> bool:
            with self._lock:
                active = self._busy
            self._cancel_event.set()
            self.get_logger().warning(f"태스크 취소 요청 접수 (busy={active})")
            return active

        def _on_task_command(self, msg) -> None:
            try:
                raw = json.loads(msg.data)
                cmd = TaskCommand.from_dict(raw)
            except Exception as exc:
                err_res = TaskResult(
                    task_id="invalid",
                    action="UNKNOWN",
                    status=TaskStatus.FAILED,
                    phase=TaskPhase.PRECHECK,
                    holding_object=self.executor_engine.holding_object,
                    error_code="INVALID_COMMAND",
                    message=f"TaskCommand JSON 파싱 실패: {exc}",
                )
                self._publish_json(self.result_pub, err_res.to_dict())
                return

            if not raw.get("environment"):
                cmd.environment = self.environment

            with self._lock:
                if self._busy:
                    busy_res = TaskResult(
                        task_id=cmd.task_id,
                        action=cmd.action,
                        status=TaskStatus.FAILED,
                        phase=TaskPhase.PRECHECK,
                        holding_object=self.executor_engine.holding_object,
                        error_code="BUSY",
                        message=f"이미 다른 태스크({self._active_task_id})가 실행 중입니다.",
                    )
                    self._publish_json(self.result_pub, busy_res.to_dict())
                    return

                # target이 생략되었고 RETURN_LOOKOUT이 아니면 최신 /selected_object 캐시 바인딩
                if cmd.target is None and cmd.action != "RETURN_LOOKOUT":
                    age = time.monotonic() - self._latest_target_mono
                    if self._latest_target is not None and age <= self.target_max_age_s:
                        cmd.target = self._latest_target

                self._busy = True
                self._active_task_id = cmd.task_id
                self._cancel_event.clear()
                self._confirm_event.clear()

            threading.Thread(target=self._run_worker, args=(cmd,), daemon=True).start()

        def _run_worker(self, cmd: TaskCommand) -> None:
            rec: Optional[BagRecorder] = None
            bag_path: Optional[str] = None
            try:
                if self.record_bag:
                    ep_dir = make_episode_dir(self.bag_dir, cmd.task_id)
                    # task_event는 본 노드가 발행하므로 publish_internal=False로 중복 발행 방지
                    rec = BagRecorder(
                        self,
                        ep_dir,
                        profile=self.bag_profile,
                        publish_internal=False,
                        callback_group=self.cb_group,
                    )
                    bag_path = str(ep_dir)

                result = self.executor_engine.run(
                    cmd,
                    cancel_event=self._cancel_event,
                    confirm_event=self._confirm_event,
                    recorder=rec,
                    check_ready=self.check_ready_before_task,
                    bag_path=bag_path,
                )
            except Exception as exc:
                result = TaskResult(
                    task_id=cmd.task_id,
                    action=cmd.action,
                    status=TaskStatus.FAILED,
                    phase=TaskPhase.PRECHECK,
                    holding_object=self.executor_engine.holding_object,
                    error_code="INTERNAL_ERROR",
                    message=f"예기치 않은 노드 오류: {exc}",
                    bag_path=bag_path,
                )
            finally:
                if rec is not None:
                    rec.close()
                with self._lock:
                    self._last_result = result.to_dict()
                    self._busy = False
                    self._active_task_id = None
                self._publish_json(self.result_pub, result.to_dict())
                self.get_logger().info(
                    f"Task done [{result.task_id}] {result.action} -> {result.status.value} "
                    f"(phase={result.phase.value}, holding={result.holding_object}, "
                    f"err={result.error_code!r}, flags={result.stop_flags})"
                )

        # ----- 서비스 콜백 -----

        def _srv_cancel(self, _req, res):
            was_busy = self._trigger_cancel()
            res.success = True
            res.message = "실행 중인 태스크에 취소 요청을 보냈습니다." if was_busy else "실행 중인 태스크가 없습니다."
            return res

        def _srv_confirm(self, _req, res):
            self._confirm_event.set()
            res.success = True
            res.message = "핸드오버 확인 시그널을 보냈습니다."
            return res

        def _srv_recover_place_down(self, _req, res):
            with self._lock:
                if self._busy:
                    res.success = False
                    res.message = "태스크 실행 중에는 복구를 시작할 수 없습니다. 먼저 취소하세요."
                    return res
                self._busy = True
                self._active_task_id = "recover-place-down"
                self._cancel_event.clear()
            try:
                out = self.executor_engine.recover_place_down(
                    zone="safe_drop", cancel_event=self._cancel_event
                )
                with self._lock:
                    self._last_result = out.to_dict()
                self._publish_json(self.result_pub, out.to_dict())
                res.success = out.status == TaskStatus.SUCCEEDED
                res.message = out.message
                return res
            finally:
                with self._lock:
                    self._busy = False
                    self._active_task_id = None

        def _srv_recover_release(self, _req, res):
            with self._lock:
                if self._busy:
                    res.success = False
                    res.message = "태스크 실행 중에는 복구를 시작할 수 없습니다. 먼저 취소하세요."
                    return res
                self._busy = True
                self._active_task_id = "recover-release"
                self._cancel_event.clear()
            try:
                out = self.executor_engine.recover_release(cancel_event=self._cancel_event)
                with self._lock:
                    self._last_result = out.to_dict()
                self._publish_json(self.result_pub, out.to_dict())
                res.success = out.status == TaskStatus.SUCCEEDED
                res.message = out.message
                return res
            finally:
                with self._lock:
                    self._busy = False
                    self._active_task_id = None

        def _srv_reset_tidy_slots(self, _req, res):
            self.executor_engine.tidy_slots.reset()
            res.success = True
            res.message = f"정리 슬롯 {self.executor_engine.tidy_slots.capacity}개를 초기화했습니다."
            return res

        def _srv_get_status(self, _req, res):
            diag = self.arm.get_diagnostics()
            with self._lock:
                snapshot = {
                    "busy": self._busy,
                    "active_task_id": self._active_task_id,
                    "holding_object": self.executor_engine.holding_object,
                    "environment": self.environment,
                    "arm_source": diag.get("source"),
                    "arm_pose": diag.get("pose"),
                    "gripper_width_mm": self.gripper.get_width_mm(),
                    "gripper_holding": self.gripper.is_holding(),
                    "tidy_slots": self.executor_engine.tidy_slots.snapshot(),
                    "latest_target": (
                        self._latest_target.name if self._latest_target is not None else None
                    ),
                    "last_result_status": (
                        self._last_result.get("status") if self._last_result else None
                    ),
                }
            res.success = True
            res.message = json.dumps(snapshot, ensure_ascii=False)
            return res

    return TaskExecutorNode()


# ---------------------------------------------------------------------------
# 헤드리스 ROS 2 노드 통합 자가 검증 (`python3 task_executor_node.py --self-test`)
# ---------------------------------------------------------------------------

def run_node_self_test(bag_root: Optional[Path] = None) -> Dict[str, Any]:
    """합동 Mock 위에서 `task_executor_node`의 토픽/서비스 계약 왕복을 검증합니다."""
    _configure_local_dds()
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import Empty, String
    from std_srvs.srv import Trigger
    from test_robot_tasks import _make_combined_mock_nodes

    owns_init = not rclpy.ok()
    if owns_init:
        rclpy.init()

    dsr_mock, rg2_mock = _make_combined_mock_nodes()
    rg2_mock.gripper.set_virtual_object_mm(55.0)
    tmp_ctx = tempfile.TemporaryDirectory() if bag_root is None else None
    root_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(bag_root)

    driver_node = rclpy.create_node("cobot2_node_self_test_driver")
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(dsr_mock)
    ex.add_node(rg2_mock)
    ex.add_node(driver_node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    exec_node = _create_executor_node(
        param_overrides={
            "environment": "mock",
            "record_bag": True,
            "bag_profile": PROFILE_DEBUG,
            "bag_dir": str(root_dir),
            "rg2_probe_timeout_s": 2.0,
        }
    )
    ex.add_node(exec_node)

    results: List[dict] = []
    events: List[dict] = []

    try:
        sel_pub = driver_node.create_publisher(String, "/selected_object", 10)
        cmd_pub = driver_node.create_publisher(String, "/cobot2/task_command", 10)
        cancel_pub = driver_node.create_publisher(Empty, "/cobot2/task_cancel", 10)
        confirm_pub = driver_node.create_publisher(Empty, "/cobot2/handover_confirm", 10)
        driver_node.create_subscription(
            String, "/cobot2/task_result", lambda m: results.append(json.loads(m.data)), 10
        )
        driver_node.create_subscription(
            String, "/cobot2/task_event", lambda m: events.append(json.loads(m.data)), 50
        )

        status_cli = driver_node.create_client(Trigger, "/cobot2/get_status")
        recover_cli = driver_node.create_client(Trigger, "/cobot2/recover_place_down")
        assert status_cli.wait_for_service(timeout_sec=3.0)
        assert recover_cli.wait_for_service(timeout_sec=3.0)
        time.sleep(0.25)

        def _wait_result(prev_len: int, timeout: float = 25.0) -> dict:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if len(results) > prev_len:
                    return results[-1]
                time.sleep(0.05)
            raise AssertionError("task_result timeout")

        # 1) /selected_object 캐시 발행 -> target 생략된 HANDOVER 명령 + /cobot2/handover_confirm
        sel_msg = String()
        sel_msg.data = json.dumps(
            {
                "grasp_ok": True,
                "name": "cup",
                "base_mm": [380.0, 50.0, 189.0],
                "height_mm": 90.0,
                "width_mm": 60.0,
                "angle_deg": 0.0,
            }
        )
        sel_pub.publish(sel_msg)
        time.sleep(0.15)

        prev_n = len(results)
        cmd_msg = String()
        cmd_msg.data = json.dumps(
            {
                "task_id": "node-ho-1",
                "action": "HANDOVER",
                "release_mode": "confirm",
                "raw_utterance": "컵 가져다 줘",
                "constraints": {"travel_speed_mm_s": 180.0, "descend_speed_mm_s": 120.0},
            }
        )
        cmd_pub.publish(cmd_msg)

        # DELIVER 대기 진입 감지 후 /cobot2/handover_confirm 발행
        t0 = time.monotonic()
        while not any(e.get("event") == "await_handover_release" for e in events):
            if time.monotonic() - t0 > 15.0:
                raise AssertionError("await_handover_release event not received")
            time.sleep(0.05)
        confirm_pub.publish(Empty())

        r1 = _wait_result(prev_n)
        assert r1["status"] == "SUCCEEDED" and r1["holding_object"] is False, r1
        assert r1.get("bag_path") and Path(r1["bag_path"]).is_dir(), r1

        # 2) PLACE_AT 실행 도중 /cobot2/task_cancel 토픽으로 중단 -> Fail-Hold -> /cobot2/recover_place_down
        events.clear()
        prev_n = len(results)
        cmd2 = String()
        cmd2.data = json.dumps(
            {
                "task_id": "node-cancel-2",
                "action": "PLACE_AT",
                "constraints": {"travel_speed_mm_s": 80.0, "descend_speed_mm_s": 120.0},
            }
        )
        cmd_pub.publish(cmd2)

        t0 = time.monotonic()
        while not any(e.get("phase") == "TRANSPORT" for e in events):
            if time.monotonic() - t0 > 15.0:
                raise AssertionError("TRANSPORT event not received")
            time.sleep(0.03)
        cancel_pub.publish(Empty())

        r2 = _wait_result(prev_n)
        assert r2["status"] == "CANCELED" and r2["holding_object"] is True, r2
        assert "CANCELED" in r2["stop_flags"], r2

        # get_status 확인
        sf = status_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not sf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        st = json.loads(sf.result().message)
        assert st["holding_object"] is True and st["busy"] is False, st

        # recover_place_down 서비스로 안전 복구
        rf = recover_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not rf.done() and time.monotonic() - t0 < 20.0:
            time.sleep(0.05)
        assert rf.result().success is True, rf.result()

        return {
            "handover_via_topic": r1["status"],
            "cancel_via_topic_fail_hold": r2["status"],
            "recover_service": rf.result().success,
            "bag_recorded": bool(r1.get("bag_path")),
        }
    finally:
        ex.shutdown()
        for n in (exec_node, dsr_mock, rg2_mock, driver_node):
            n.destroy_node()
        if owns_init:
            rclpy.try_shutdown()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 Part 3 ROS 2 태스크 실행 노드")
    parser.add_argument("--mock", action="store_true", help="합동 Mock(M0609 + RG2 Fork) 내장 실행")
    parser.add_argument("--self-test", action="store_true", help="헤드리스 토픽/서비스 계약 왕복 검증")
    args, ros_args = parser.parse_known_args()

    if args.self_test:
        summary = run_node_self_test()
        print("TASK EXECUTOR NODE SELF-TEST PASSED!")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.mock:
        _configure_local_dds()

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=ros_args)
    dsr_mock = rg2_mock = None
    ex = MultiThreadedExecutor(num_threads=8)
    if args.mock:
        from test_robot_tasks import _make_combined_mock_nodes

        dsr_mock, rg2_mock = _make_combined_mock_nodes()
        ex.add_node(dsr_mock)
        ex.add_node(rg2_mock)

    spin_th = threading.Thread(target=ex.spin, daemon=True)
    spin_th.start()

    overrides = {"environment": "mock", "rg2_probe_timeout_s": 2.0} if args.mock else None
    exec_node = _create_executor_node(param_overrides=overrides)
    ex.add_node(exec_node)

    try:
        while rclpy.ok():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        exec_node.destroy_node()
        if dsr_mock is not None:
            dsr_mock.destroy_node()
        if rg2_mock is not None:
            rg2_mock.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
