"""HMI용 스레드 안전 ROS 2 통신 브리지 (하드웨어 직접 import 없음 — 로컬/원격 PC 공통)."""

from __future__ import annotations

from collections import deque
import json
import math
import queue
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from robot_tasks import GraspTarget


class HmiRosBridge:
    """표준 ROS 2 토픽·서비스만으로 `grasp_estimator_node` 및 `task_executor_node`와 연동."""

    def __init__(
        self,
        *,
        rgb_topic: str = "/camera/color/image_raw",
        grasp_overlay_topic: str = "/cobot2/grasp_overlay",
        seg_overlay_topic: str = "/seg/overlay",
    ) -> None:
        from cv_bridge import CvBridge
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import Empty, Float64MultiArray, String
        from std_srvs.srv import Trigger

        self._rclpy = rclpy
        self._Empty = Empty
        self._String = String
        self._Trigger = Trigger
        self._bridge = CvBridge()

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("cobot2_hmi_console")
        self.lock = threading.Lock()

        # 영상 버퍼
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_grasp_overlay: Optional[np.ndarray] = None
        self.latest_seg_overlay: Optional[np.ndarray] = None
        self._rgb_times: Deque[float] = deque(maxlen=25)
        self._overlay_times: Deque[float] = deque(maxlen=25)

        # 인식 · 텔레메트리 · 외력 시계열 (최근 12초 @ ~50-125Hz -> 600샘플)
        self.primary_target: Optional[GraspTarget] = None
        self.secondary_target: Optional[GraspTarget] = None
        self.latest_telemetry: Dict[str, Any] = {}
        self.force_history: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=400)
        self.peak_force_n: float = 0.0
        self.latest_force_n: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_point_query_cb: Dict[str, Any] = {}

        # 구조화 로그 큐: (category, message)
        self.log_q: "queue.Queue[Tuple[str, str]]" = queue.Queue()
        self._seq = 0

        # 퍼블리셔
        self.grasp_req_pub = self.node.create_publisher(String, "/cobot2/grasp_request", 10)
        self.task_cmd_pub = self.node.create_publisher(String, "/cobot2/task_command", 10)
        self.manual_cmd_pub = self.node.create_publisher(String, "/cobot2/manual_command", 10)
        self.runtime_cfg_pub = self.node.create_publisher(String, "/cobot2/runtime_config_cmd", 10)
        self.cancel_pub = self.node.create_publisher(Empty, "/cobot2/task_cancel", 10)
        self.confirm_pub = self.node.create_publisher(Empty, "/cobot2/handover_confirm", 10)

        # 서비스 클라이언트
        self.srv_recover_place = self.node.create_client(Trigger, "/cobot2/recover_place_down")
        self.srv_recover_rel = self.node.create_client(Trigger, "/cobot2/recover_release")
        self.srv_reset_tidy = self.node.create_client(Trigger, "/cobot2/reset_tidy_slots")
        self.srv_tare_ft = self.node.create_client(Trigger, "/sim/tare_ft")

        # 구독자
        self.node.create_subscription(Image, rgb_topic, self._on_rgb, qos_profile_sensor_data)
        self.node.create_subscription(Image, grasp_overlay_topic, self._on_grasp_overlay, qos_profile_sensor_data)
        self.node.create_subscription(Image, seg_overlay_topic, self._on_seg_overlay, qos_profile_sensor_data)
        self.node.create_subscription(String, "/selected_object", self._on_selected_object, 10)
        self.node.create_subscription(String, "/cobot2/secondary_target", self._on_secondary_target, 10)
        self.node.create_subscription(String, "/cobot2/point_query_result", self._on_point_query, 10)
        self.node.create_subscription(String, "/cobot2/telemetry", self._on_telemetry, 10)
        self.node.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_rt_force, 20)
        self.node.create_subscription(String, "/cobot2/task_event", self._on_task_event, 20)
        self.node.create_subscription(String, "/cobot2/task_result", self._on_task_result, 10)
        self.node.create_subscription(String, "/cobot2/manual_result", self._on_manual_result, 10)
        self.node.create_subscription(String, "/sim/button_events", self._on_button_event, 10)

        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    def log(self, category: str, text: str) -> None:
        self.log_q.put((category.upper(), f"[{time.strftime('%H:%M:%S')}] {text}"))

    def next_id(self, prefix: str = "hmi") -> str:
        self._seq += 1
        return f"{prefix}-{int(time.time())}-{self._seq}"

    # ----- 구독 콜백 -----

    def _on_rgb(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_rgb = rgb
            self._rgb_times.append(time.monotonic())

    def _on_grasp_overlay(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_grasp_overlay = rgb
            self._overlay_times.append(time.monotonic())

    def _on_seg_overlay(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_seg_overlay = rgb

    def _on_selected_object(self, msg) -> None:
        try:
            gt = GraspTarget.from_dict(json.loads(msg.data))
        except Exception:
            return
        with self.lock:
            self.primary_target = gt
        if gt.grasp_ok:
            self.log(
                "PERCEPT",
                f"주 타깃 [{gt.source}] {gt.name} | base={gt.base_mm} | "
                f"W={gt.width_mm} H={gt.height_mm} yaw={gt.angle_deg:+.1f}° side={gt.side_mm}mm",
            )
        else:
            self.log("WARN", f"타깃 추정 실패({gt.name}): {gt.reason}")

    def _on_secondary_target(self, msg) -> None:
        try:
            gt = GraspTarget.from_dict(json.loads(msg.data))
        except Exception:
            return
        with self.lock:
            self.secondary_target = gt
        if gt.grasp_ok:
            self.log("PERCEPT", f"2차/목표 지점 [{gt.source}] {gt.name} | base={gt.base_mm} H={gt.height_mm}mm")

    def _on_point_query(self, msg) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        req_id = str(d.get("request_id", ""))
        cb = None
        with self.lock:
            cb = self._last_point_query_cb.pop(req_id, None)
        if cb is not None:
            cb(d)

    def _on_telemetry(self, msg) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        with self.lock:
            self.latest_telemetry = d
            # RT 외력 토픽이 없는 환경(Mock 등)에서는 텔레메트리 외력으로 그래프 보충
            if not self.force_history and isinstance(d.get("force_n"), list) and len(d["force_n"]) >= 3:
                fx, fy, fz = float(d["force_n"][0]), float(d["force_n"][1]), float(d["force_n"][2])
                fn = math.sqrt(fx * fx + fy * fy + fz * fz)
                self.latest_force_n = (fx, fy, fz, fn)
                self.force_history.append((time.monotonic(), fx, fy, fz, fn))

    def _on_rt_force(self, msg) -> None:
        if len(msg.data) < 3:
            return
        fx, fy, fz = float(msg.data[0]), float(msg.data[1]), float(msg.data[2])
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        now = time.monotonic()
        with self.lock:
            self.latest_force_n = (fx, fy, fz, fn)
            if fn > self.peak_force_n:
                self.peak_force_n = fn
            # 과밀 누적 방지 (~35 Hz로 시계열 저장 -> 11초 창 표시)
            if not self.force_history or (now - self.force_history[-1][0]) >= 0.028:
                self.force_history.append((now, fx, fy, fz, fn))

    def _on_task_event(self, msg) -> None:
        try:
            ev = json.loads(msg.data)
        except Exception:
            return
        phase = ev.get("phase", "")
        event = ev.get("event", "")
        detail = ev.get("detail") or {}
        cat = "FORCE" if "force" in str(event).lower() else "PHASE"
        suffix = f" {detail}" if detail else ""
        self.log(cat, f"[{phase}] {event}{suffix}")

    def _on_task_result(self, msg) -> None:
        try:
            r = json.loads(msg.data)
        except Exception:
            return
        st = str(r.get("status", ""))
        cat = "OK" if st == "SUCCEEDED" else ("WARN" if st == "CANCELED" else "ERROR")
        flags = r.get("stop_flags") or []
        flag_txt = f" flags={flags}" if flags else ""
        self.log(
            cat,
            f"TASK {r.get('action')} -> {st} ({r.get('duration_s', 0.0):.1f}s) | "
            f"{r.get('message', '')}{flag_txt}",
        )
        if r.get("holding_object") and st != "SUCCEEDED" and r.get("recovery_hint"):
            self.log("WARN", str(r["recovery_hint"]))

    def _on_manual_result(self, msg) -> None:
        try:
            r = json.loads(msg.data)
        except Exception:
            return
        cat = "MANUAL" if r.get("ok") else "ERROR"
        self.log(cat, f"[수동:{r.get('kind')}] {r.get('message', '')}")

    def _on_button_event(self, msg) -> None:
        try:
            b = json.loads(msg.data)
        except Exception:
            return
        state = "눌림(ON)" if b.get("pressed") else "해제(OFF)"
        self.log(
            "BUTTON",
            f"물리 스위치 '{b.get('button')}' {state} | 깊이={b.get('depth_mm')} mm (누적 {b.get('press_count')}회)",
        )

    # ----- 발행 / 호출 헬퍼 -----

    def _pub_json(self, pub, payload: Dict[str, Any]) -> None:
        m = self._String()
        m.data = json.dumps(payload, ensure_ascii=False)
        pub.publish(m)

    def send_grasp_click(
        self,
        u: int,
        v: int,
        *,
        slot: str = "primary",
        label: str = "object",
        drag_uv: Optional[Tuple[int, int]] = None,
        drag_defines_span: bool = True,
        override_yaw_deg: Optional[float] = None,
        override_width_mm: Optional[float] = None,
        override_grasp_z_mm: Optional[float] = None,
        pin_click_center: bool = False,
    ) -> None:
        payload: Dict[str, Any] = {
            "kind": "pick_click",
            "u": int(u),
            "v": int(v),
            "slot": slot,
            "label": label,
            "drag_defines_span": bool(drag_defines_span),
            "pin_click_center": bool(pin_click_center),
        }
        if drag_uv is not None:
            payload["drag_u"] = int(drag_uv[0])
            payload["drag_v"] = int(drag_uv[1])
        if override_yaw_deg is not None:
            payload["override_yaw_deg"] = float(override_yaw_deg)
        if override_width_mm is not None:
            payload["override_width_mm"] = float(override_width_mm)
        if override_grasp_z_mm is not None:
            payload["override_grasp_z_mm"] = float(override_grasp_z_mm)
        self._pub_json(self.grasp_req_pub, payload)

    def send_manual_target(self, target: GraspTarget, slot: str = "primary") -> None:
        self._pub_json(
            self.grasp_req_pub,
            {"kind": "manual_target", "slot": slot, "target": target.to_dict()},
        )

    def query_pixel_3d(self, u: int, v: int, callback) -> None:
        req_id = self.next_id("qpt")
        with self.lock:
            self._last_point_query_cb[req_id] = callback
        self._pub_json(
            self.grasp_req_pub,
            {"kind": "query_point", "request_id": req_id, "u": int(u), "v": int(v)},
        )

    def send_task_command(self, cmd_dict: Dict[str, Any]) -> None:
        self._pub_json(self.task_cmd_pub, cmd_dict)

    def send_manual_command(self, payload: Dict[str, Any]) -> None:
        if "request_id" not in payload:
            payload = dict(payload, request_id=self.next_id("man"))
        self._pub_json(self.manual_cmd_pub, payload)

    def send_runtime_config(self, cfg_dict: Dict[str, Any]) -> None:
        self._pub_json(self.runtime_cfg_pub, cfg_dict)
        self.log("INFO", f"런타임 제약 설정 전송: {cfg_dict}")

    def send_stop(self) -> None:
        self.cancel_pub.publish(self._Empty())
        self.send_manual_command({"kind": "stop"})
        self.log("WARN", "비상 정지(STOP / Fail-Hold) 신호 전송!")

    def send_confirm(self) -> None:
        self.confirm_pub.publish(self._Empty())
        self.log("OK", "핸드오버 수령 확인(Confirm) 신호 전송")

    def call_trigger_async(self, client, title: str) -> None:
        def _worker():
            if not client.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", f"{title}: 서비스가 응답하지 않습니다.")
                return
            fut = client.call_async(self._Trigger.Request())
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 20.0:
                time.sleep(0.05)
            if fut.done() and fut.result() is not None:
                res = fut.result()
                self.log("OK" if res.success else "ERROR", f"{title}: {res.message}")
            else:
                self.log("ERROR", f"{title}: 시간 초과")

        threading.Thread(target=_worker, daemon=True).start()

    def reset_peak_force(self) -> None:
        with self.lock:
            self.peak_force_n = 0.0

    def get_camera_fps(self) -> Tuple[float, float]:
        def _fps(ts: Deque[float]) -> float:
            if len(ts) < 2:
                return 0.0
            span = ts[-1] - ts[0]
            return (len(ts) - 1) / span if span > 1e-3 else 0.0

        with self.lock:
            return _fps(self._rgb_times), _fps(self._overlay_times)

    def shutdown(self) -> None:
        try:
            self._executor.shutdown()
            self.node.destroy_node()
            self._rclpy.try_shutdown()
        except Exception:
            pass
