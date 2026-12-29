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
from cobot2_msgs.msg import ArmTelemetry, ButtonEvent, GraspTarget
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
        self.button_events: list[dict] = []

        self.create_subscription(Image, "/overview/image_raw", self._on_ov, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/cobot2/grasp_overlay", self._on_overlay, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, "/rt_topic/actual_tcp_position", self._on_posx, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(OnRobotRGInput, "/onrobot/status", self._on_rg2, 10)
        self.create_subscription(ArmTelemetry, "/cobot2/telemetry", self._on_tel, 10)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_obj, 10)
        self.create_subscription(ButtonEvent, "/sim/button_events", self._on_btn, 10)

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

    def _on_btn(self, msg: ButtonEvent):
        self.button_events.append({
            "name": str(msg.name),
            "pressed": bool(msg.pressed),
            "displacement_m": round(float(msg.displacement_m), 5),
        })

    def spin_for(self, seconds: float) -> None:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def project_base_to_pixel(self, xyz_base_m: list[float], timeout_s: float = 5.0) -> Optional[tuple[float, float]]:
        if self.cam_info is None:
            return None
        cam_frame = self.cam_info.header.frame_id or "camera_color_optical_frame"
        # Pump rclpy while waiting for /tf and /tf_static (TRANSIENT_LOCAL) on single-threaded executor
        deadline = time.monotonic() + float(timeout_s)
        while not self.tf_buffer.can_transform(cam_frame, "base_link", rclpy.time.Time()):
            if time.monotonic() >= deadline:
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        tf = self.tf_buffer.lookup_transform(
            cam_frame,
            "base_link",
            rclpy.time.Time(),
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
    parser.add_argument("--target-object", default="cup", help="Object or button name in scene")
    parser.add_argument("--action", choices=("PLACE_AT", "HANDOVER", "PRESS"), default="PLACE_AT")
    parser.add_argument("--release-mode", choices=("immediate", "force_pull", "confirm", "hybrid"), default="immediate")
    parser.add_argument("--button-xyz", type=float, nargs=3, default=None, help="Top XYZ [m] for --action PRESS")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1_v2_e2e"))
    parser.add_argument("--run-task", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zone", default="place_default", help="Destination zone in active zones YAML")
    parser.add_argument("--grip-depth-m", type=float, default=0.035, help="Grip depth below object top [m]")
    parser.add_argument(
        "--closed-loop-refine",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable pre-grasp RefineGrasp (set --no-closed-loop-refine for zones_real.yaml parity)",
    )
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

    cam_detail = None
    if node.cam_info is not None:
        cam_detail = {
            "width": int(node.cam_info.width),
            "height": int(node.cam_info.height),
            "frame_id": node.cam_info.header.frame_id,
            "fx": round(float(node.cam_info.k[0]), 2),
            "fy": round(float(node.cam_info.k[4]), 2),
            "cx": round(float(node.cam_info.k[2]), 2),
            "cy": round(float(node.cam_info.k[5]), 2),
        }
    metrics: dict = {
        "target_object": args.target_object,
        "params": {
            "zone": args.zone,
            "grip_depth_m": args.grip_depth_m,
            "closed_loop_refine": args.closed_loop_refine,
        },
        "ready": {
            "overview_rgb": node.overview_bgr is not None,
            "wrist_rgb": node.wrist_bgr is not None,
            "camera_info": node.cam_info is not None,
            "camera_info_detail": cam_detail,
            "rt_posx": node.rt_posx,
            "rt_force": node.rt_force,
            "rg2_width_mm": round(float(node.rg2_status.ggwd) * 0.1, 1) if node.rg2_status else None,
            "rg2_gwdf_est_mm": round(float(node.rg2_status.ggwd) * 0.1 - 10.0, 1) if node.rg2_status else None,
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

    # 2) Resolve target: EstimateGrasp (GT-free RGB-D) for pick tasks, or known top XYZ for PRESS button preview
    obj_before = dict(node.object_poses)
    if args.action == "PRESS":
        default_btns = {
            "call_button": [0.255, 0.245, 0.170],
            "lamp_switch": [0.255, 0.325, 0.170],
        }
        btn_xyz = args.button_xyz if args.button_xyz is not None else default_btns.get(args.target_object)
        if btn_xyz is None:
            print(f"[ERROR] Unknown button '{args.target_object}'; pass --button-xyz X Y Z", flush=True)
            return 1
        target = GraspTarget()
        target.grasp_ok = True
        target.name = args.target_object
        target.source = "press_button_preview"
        target.grasp_pose.header.frame_id = "base_link"
        target.grasp_pose.pose.position.x = float(btn_xyz[0])
        target.grasp_pose.pose.position.y = float(btn_xyz[1])
        target.grasp_pose.pose.position.z = float(btn_xyz[2])
        target.grasp_pose.pose.orientation.w = 1.0
        target.height_m = max(0.01, float(btn_xyz[2]) - 0.099)
        metrics["estimate_grasp"] = {
            "success": True,
            "grasp_ok": True,
            "source": target.source,
            "pos_base_m": [round(float(v), 4) for v in btn_xyz],
        }
        print(f"[2/4] PRESS target '{args.target_object}' top XYZ={btn_xyz}", flush=True)
    else:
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
        target = est_res.target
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

    # 3) Execute task via cobot2_control ExecuteTask action
    rc = 0
    if args.run_task:
        goal_msg = ExecuteTask.Goal()
        goal_msg.goal.task_id = f"isaac_e2e_{args.action.lower()}"
        goal_msg.goal.action = args.action
        goal_msg.goal.destination_zone = "user_handover" if args.action == "HANDOVER" else args.zone
        goal_msg.goal.release_mode = args.release_mode
        goal_msg.goal.grip_depth_m = float(args.grip_depth_m)
        goal_msg.goal.enable_closed_loop_refine = bool(args.closed_loop_refine) if args.action != "PRESS" else False
        goal_msg.goal.target = target

        refine_label = "2-Step Closed-Loop" if goal_msg.goal.enable_closed_loop_refine else "1-Step (no refine)"
        print(f"[3/4] Sending ExecuteTask({args.action} -> {goal_msg.goal.destination_zone}, {refine_label}, grip_depth={args.grip_depth_m:.3f}m) to cobot2_control...", flush=True)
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
            saved_mid_grasp = False
            while not res_fut.done() and time.monotonic() - t_start < 90.0:
                rclpy.spin_once(node, timeout_sec=0.05)
                if not saved_mid_grasp and (time.monotonic() - t_start) > 22.0 and node.rg2_status is not None:
                    gw_now = float(node.rg2_status.ggwd) * 0.1
                    z_now = node.rt_posx[2] if node.rt_posx else 999.0
                    if 25.0 < gw_now < 48.0 and z_now < 90.0:
                        if node.overview_bgr is not None:
                            cv2.imwrite(str(out_dir / "overview_mid_grasp.png"), node.overview_bgr)
                        if node.wrist_bgr is not None:
                            cv2.imwrite(str(out_dir / "wrist_mid_grasp.png"), node.wrist_bgr)
                        saved_mid_grasp = True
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
                p_b = obj_before.get(args.target_object)
                p_a = obj_after.get(args.target_object, p_b)
                disp_mm = math.dist(p_b[:2], p_a[:2]) * 1000.0 if (p_b and p_a) else 0.0
                metrics["execute_task"] = {
                    "status": res.status,
                    "phase": res.phase,
                    "holding_object": bool(res.holding_object),
                    "error_code": res.error_code,
                    "message": res.message,
                    "target_before_m": p_b,
                    "target_after_m": p_a,
                    "xy_displacement_mm": round(disp_mm, 1),
                    "button_events": list(node.button_events),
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
