#!/usr/bin/env python3
"""End-to-end verification of cobot2 full stack drop-in on Isaac Sim 5.1.0 (assistive_room).

Verifies WITHOUT touching cobot2_perception/cobot2_control/cobot2_sim code:
  1. Sensors (/camera/*, /tf, /dsr01/joint_states, /rt_topic/*, /onrobot/status)
  2. GT-free EstimateGrasp.srv via cobot2_perception (click pixel projected from wrist camera)
  3. 2-Step Closed-Loop PLACE_AT via cobot2_control ExecuteTask action + physical RG2 stall grasp
  4. Saves individual full-res snapshots & quantitative JSON metrics to runs/phase1_v2_e2e/
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
from cobot2_msgs.action import ExecuteTask
from cobot2_msgs.msg import ArmTelemetry, GraspTarget
from cobot2_msgs.srv import EstimateGrasp
from onrobot_rg_msgs.msg import OnRobotRGInput
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import Buffer, TransformListener


def _img_msg_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    if msg.encoding == "rgb8":
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgr8":
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
    return None


def _quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class IsaacE2EVerifier(Node):
    def __init__(self):
        super().__init__("cobot2_isaac_e2e_verifier")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.overview_bgr: Optional[np.ndarray] = None
        self.wrist_bgr: Optional[np.ndarray] = None
        self.overlay_bgr: Optional[np.ndarray] = None
        self.cam_info: Optional[CameraInfo] = None
        self.rt_posx: Optional[list[float]] = None
        self.rt_force: Optional[list[float]] = None
        self.rg2_status: Optional[OnRobotRGInput] = None
        self.telemetry: Optional[ArmTelemetry] = None
        self.object_poses: dict[str, list[float]] = {}

        self.create_subscription(Image, "/overview/image_raw", self._on_ov, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/cobot2/grasp_overlay", self._on_overlay, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, "/rt_topic/actual_tcp_position", self._on_posx, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(OnRobotRGInput, "/onrobot/status", self._on_rg2, 10)
        self.create_subscription(ArmTelemetry, "/cobot2/telemetry", self._on_tel, 10)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_obj, 10)

        self.est_cli = self.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        self.task_act = ActionClient(self, ExecuteTask, "/cobot2/execute_task")

    def _on_ov(self, msg: Image):
        self.overview_bgr = _img_msg_to_bgr(msg)

    def _on_wrist(self, msg: Image):
        self.wrist_bgr = _img_msg_to_bgr(msg)

    def _on_overlay(self, msg: Image):
        self.overlay_bgr = _img_msg_to_bgr(msg)

    def _on_info(self, msg: CameraInfo):
        self.cam_info = msg

    def _on_posx(self, msg: Float64MultiArray):
        if len(msg.data) >= 6:
            self.rt_posx = [float(v) for v in msg.data[:6]]

    def _on_force(self, msg: Float64MultiArray):
        if len(msg.data) >= 3:
            self.rt_force = [float(v) for v in msg.data[:6]]

    def _on_rg2(self, msg: OnRobotRGInput):
        self.rg2_status = msg

    def _on_tel(self, msg: ArmTelemetry):
        self.telemetry = msg

    def _on_obj(self, msg: String):
        try:
            self.object_poses = json.loads(msg.data)
        except Exception:
            pass

    def spin_for(self, seconds: float) -> None:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def project_base_to_pixel(self, xyz_base_m: list[float]) -> Optional[tuple[float, float]]:
        if self.cam_info is None:
            return None
        cam_frame = self.cam_info.header.frame_id or "camera_color_optical_frame"
        tf = self.tf_buffer.lookup_transform(
            cam_frame,
            "base_link",
            rclpy.time.Time(),
            timeout=Duration(seconds=1.0),
        )
        t = tf.transform.translation
        q = tf.transform.rotation
        R = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
        p_cam = R @ np.array(xyz_base_m, dtype=np.float64) + np.array([t.x, t.y, t.z], dtype=np.float64)
        if p_cam[2] <= 0.05:
            return None
        fx, fy, cx, cy = self.cam_info.k[0], self.cam_info.k[4], self.cam_info.k[2], self.cam_info.k[5]
        u = fx * (p_cam[0] / p_cam[2]) + cx
        v = fy * (p_cam[1] / p_cam[2]) + cy
        return float(u), float(v)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-object", default="cup", help="Object name in assistive_room to click-project")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1_v2_e2e"))
    parser.add_argument("--run-task", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = IsaacE2EVerifier()

    # 1) Wait for full stack readiness
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20.0:
        rclpy.spin_once(node, timeout_sec=0.05)
        if (
            node.overview_bgr is not None
            and node.wrist_bgr is not None
            and node.cam_info is not None
            and node.rt_posx is not None
            and node.rg2_status is not None
            and node.object_poses
        ):
            break

    metrics: dict = {
        "target_object": args.target_object,
        "ready": {
            "overview_rgb": node.overview_bgr is not None,
            "wrist_rgb": node.wrist_bgr is not None,
            "camera_info": node.cam_info is not None,
            "rt_posx": node.rt_posx,
            "rt_force": node.rt_force,
            "rg2_width_mm": round(float(node.rg2_status.ggwd) * 0.1, 1) if node.rg2_status else None,
            "telemetry_received": node.telemetry is not None,
            "objects_count": len(node.object_poses),
        },
    }
    print("[1/4] STACK_READY:", json.dumps(metrics["ready"]), flush=True)

    if node.overview_bgr is not None:
        cv2.imwrite(str(out_dir / "overview_before.png"), node.overview_bgr)
    if node.wrist_bgr is not None:
        cv2.imwrite(str(out_dir / "wrist_before.png"), node.wrist_bgr)

    if not node.est_cli.wait_for_service(timeout_sec=10.0):
        print("[ERROR] /cobot2/estimate_grasp service unavailable", flush=True)
        return 1
    if not node.task_act.wait_for_server(timeout_sec=10.0):
        print("[ERROR] /cobot2/execute_task action server unavailable", flush=True)
        return 1

    # 2) Compute a synthetic user click pixel on the target object (only for simulating mouse click u,v)
    obj_before = dict(node.object_poses)
    if args.target_object not in obj_before:
        print(f"[ERROR] target '{args.target_object}' not in objects {list(obj_before.keys())}", flush=True)
        return 1
    click_xyz = list(obj_before[args.target_object])
    click_xyz[2] += 0.025  # aim near upper half of object as a human click would
    uv = node.project_base_to_pixel(click_xyz)
    if uv is None:
        print(f"[ERROR] Failed to project {args.target_object} {click_xyz} into wrist camera", flush=True)
        return 1
    print(f"[2/4] Simulated user click on '{args.target_object}' -> pixel (u={uv[0]:.1f}, v={uv[1]:.1f})", flush=True)

    # Call cobot2_perception/EstimateGrasp (GT-free RGB-D PCA)
    est_req = EstimateGrasp.Request()
    est_req.mode = "click"
    est_req.role = "primary"
    est_req.label = args.target_object
    est_req.u = int(round(uv[0]))
    est_req.v = int(round(uv[1]))
    fut = node.est_cli.call_async(est_req)
    while not fut.done():
        rclpy.spin_once(node, timeout_sec=0.05)
    est_res = fut.result()
    target: GraspTarget = est_res.target
    metrics["estimate_grasp"] = {
        "success": bool(est_res.success),
        "grasp_ok": bool(target.grasp_ok),
        "reason": target.reason,
        "message": est_res.message,
        "pos_base_m": [round(target.grasp_pose.pose.position.x, 4),
                       round(target.grasp_pose.pose.position.y, 4),
                       round(target.grasp_pose.pose.position.z, 4)],
        "width_m": round(float(target.width_m), 4),
        "height_m": round(float(target.height_m), 4),
        "clearance_width_m": round(float(target.clearance_width_m), 4),
        "score": float(target.score),
        "source": target.source,
    }
    print("[2/4] ESTIMATE_GRASP:", json.dumps(metrics["estimate_grasp"]), flush=True)
    node.spin_for(0.5)
    if node.overlay_bgr is not None:
        cv2.imwrite(str(out_dir / "grasp_overlay.png"), node.overlay_bgr)

    if not est_res.success or not target.grasp_ok:
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return 2

    # 3) Execute 2-Step Closed-Loop PLACE_AT via cobot2_control ExecuteTask action
    rc = 0
    if args.run_task:
        goal_msg = ExecuteTask.Goal()
        goal_msg.goal.task_id = "isaac_e2e_place_at"
        goal_msg.goal.action = "PLACE_AT"
        goal_msg.goal.destination_zone = "place_default"
        goal_msg.goal.release_mode = "immediate"
        goal_msg.goal.grip_depth_m = 0.035
        goal_msg.goal.enable_closed_loop_refine = True
        goal_msg.goal.target = target

        print("[3/4] Sending ExecuteTask(PLACE_AT -> place_default, 2-Step Closed-Loop) to cobot2_control...", flush=True)
        send_fut = node.task_act.send_goal_async(goal_msg)
        while not send_fut.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        gh = send_fut.result()
        if not gh.accepted:
            print("[ERROR] ExecuteTask goal rejected!", flush=True)
            rc = 3
        else:
            res_fut = gh.get_result_async()
            t_start = time.monotonic()
            last_log_t = 0.0
            while not res_fut.done() and time.monotonic() - t_start < 90.0:
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic() - last_log_t >= 1.0:
                    last_log_t = time.monotonic()
                    f3 = [round(v, 2) for v in (node.rt_force[:3] if node.rt_force else [0, 0, 0])]
                    fn = math.sqrt(sum(v * v for v in f3))
                    gw = round(float(node.rg2_status.ggwd) * 0.1, 1) if node.rg2_status else -1.0
                    z_mm = round(node.rt_posx[2], 1) if node.rt_posx else -1.0
                    print(f"  [TRACE t={last_log_t-t_start:4.1f}s] z={z_mm}mm rg2={gw}mm F={f3} |F|={fn:.1f}N", flush=True)
            if not res_fut.done():
                print("[ERROR] ExecuteTask timed out after 90s", flush=True)
                rc = 4
            else:
                res = res_fut.result().result
                node.spin_for(0.8)
                obj_after = dict(node.object_poses)
                p_b = obj_before[args.target_object]
                p_a = obj_after.get(args.target_object, p_b)
                disp_mm = math.dist(p_b[:2], p_a[:2]) * 1000.0
                metrics["execute_task"] = {
                    "status": res.status,
                    "phase": res.phase,
                    "holding_object": bool(res.holding_object),
                    "error_code": res.error_code,
                    "message": res.message,
                    "target_before_m": p_b,
                    "target_after_m": p_a,
                    "xy_displacement_mm": round(disp_mm, 1),
                    "final_rt_posx": node.rt_posx,
                }
                print("[3/4] EXECUTE_TASK:", json.dumps(metrics["execute_task"]), flush=True)
                if res.status != "SUCCEEDED":
                    rc = 5

    # 4) Save post-execution snapshots & metrics
    if node.overview_bgr is not None:
        cv2.imwrite(str(out_dir / "overview_after.png"), node.overview_bgr)
    if node.wrist_bgr is not None:
        cv2.imwrite(str(out_dir / "wrist_after.png"), node.wrist_bgr)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[4/4] Artifacts saved under {out_dir}/", flush=True)

    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
