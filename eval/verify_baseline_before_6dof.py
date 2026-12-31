#!/usr/bin/env python3
"""Reusable 4-case regression benchmark runner for `configs/scenes/baseline_before_6dof.yaml`.

Evaluates all 4 real-hardware baseline cases (`banana`, `large_marker`, `orange`, `hammer_proxy`)
against `/cobot2/estimate_grasp` (GT-free RGB-D estimation; object pose topic is used ONLY to
project a simulated human click pixel and compute ground-truth error metrics). Optionally runs
`ExecuteTask` per case with `--execute`.

Saves individual full-resolution PNGs per case plus `summary.json` under `--out-dir`.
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
from cobot2_msgs.srv import EstimateGrasp
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

BENCHMARK_CASES: tuple[dict, ...] = (
    {"case": "01_banana_on_box", "object": "banana", "action": "PLACE_AT", "zone": "place_default", "ref_width_mm": None, "ref_r_mm": 639.9, "click_dz_m": 0.015},
    {"case": "02_marker_on_floor", "object": "large_marker", "action": "PLACE_AT", "zone": "place_default", "ref_width_mm": 17.5, "ref_r_mm": 480.1, "click_dz_m": 0.008},
    {"case": "03_orange_on_floor_handover", "object": "orange", "action": "HANDOVER", "zone": "user_handover", "ref_width_mm": 75.0, "ref_r_mm": 302.7, "click_dz_m": 0.025},
    {"case": "04_hammer_next_to_driver", "object": "hammer_proxy", "action": "PLACE_AT", "zone": "place_default", "ref_width_mm": 26.0, "ref_r_mm": 510.0, "click_dz_m": 0.010},
)


def _img_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    row_step = int(getattr(msg, "step", 0) or (msg.width * 3))
    if msg.encoding not in ("rgb8", "bgr8") or row_step < msg.width * 3:
        return None
    raw2d = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, row_step)
    arr = raw2d[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else arr.copy()


def _quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class BaselineRegressionNode(Node):
    def __init__(self) -> None:
        super().__init__("cobot2_baseline_before_6dof_runner")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.overview_bgr: Optional[np.ndarray] = None
        self.wrist_bgr: Optional[np.ndarray] = None
        self.overlay_bgr: Optional[np.ndarray] = None
        self.cam_info: Optional[CameraInfo] = None
        self.object_poses: dict[str, list[float]] = {}

        self.create_subscription(Image, "/overview/image_raw", lambda m: setattr(self, "overview_bgr", _img_to_bgr(m)), qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", lambda m: setattr(self, "wrist_bgr", _img_to_bgr(m)), qos_profile_sensor_data)
        self.create_subscription(Image, "/cobot2/grasp_overlay", lambda m: setattr(self, "overlay_bgr", _img_to_bgr(m)), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: setattr(self, "cam_info", m), qos_profile_sensor_data)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_poses, 10)
        self.est_cli = self.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        self.task_act = ActionClient(self, ExecuteTask, "/cobot2/execute_task")

    def _on_poses(self, msg: String) -> None:
        try:
            self.object_poses = json.loads(msg.data)
        except Exception:
            pass

    def spin_for(self, s: float) -> None:
        end = time.monotonic() + float(s)
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def project(self, xyz_base_m: list[float], timeout_s: float = 5.0) -> Optional[tuple[float, float]]:
        if self.cam_info is None:
            return None
        frame = self.cam_info.header.frame_id or "d435i_optical_frame"
        deadline = time.monotonic() + timeout_s
        while not self.tf_buffer.can_transform(frame, "base_link", rclpy.time.Time()):
            if time.monotonic() >= deadline:
                return None
            rclpy.spin_once(self, timeout_sec=0.05)
        tf = self.tf_buffer.lookup_transform(frame, "base_link", rclpy.time.Time())
        t = tf.transform.translation
        q = tf.transform.rotation
        p = _quat_to_rotmat(q.x, q.y, q.z, q.w) @ np.asarray(xyz_base_m, dtype=np.float64) + np.array([t.x, t.y, t.z])
        if p[2] <= 0.05:
            return None
        k = self.cam_info.k
        u = k[0] * (p[0] / p[2]) + k[2]
        v = k[4] * (p[1] / p[2]) + k[5]
        return float(u), float(v)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/baseline_before_6dof_isaac"))
    parser.add_argument("--execute", action="store_true", help="Also run ExecuteTask for each graspable case")
    parser.add_argument("--grip-depth-m", type=float, default=0.012)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = BaselineRegressionNode()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20.0:
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.overview_bgr is not None and node.wrist_bgr is not None and node.cam_info is not None and node.object_poses:
            break
    if node.cam_info is None or not node.object_poses:
        print("[ERROR] Stack/sim topics unavailable", flush=True)
        return 1
    if not node.est_cli.wait_for_service(timeout_sec=10.0):
        print("[ERROR] /cobot2/estimate_grasp unavailable", flush=True)
        return 1

    if node.overview_bgr is not None:
        cv2.imwrite(str(out_dir / "overview_scene.png"), node.overview_bgr)
    if node.wrist_bgr is not None:
        cv2.imwrite(str(out_dir / "wrist_lookout.png"), node.wrist_bgr)

    results: list[dict] = []
    annotated = node.wrist_bgr.copy() if node.wrist_bgr is not None else None
    w_img, h_img = int(node.cam_info.width), int(node.cam_info.height)

    for spec in BENCHMARK_CASES:
        cname = spec["case"]
        obj = spec["object"]
        case_dir = out_dir / cname
        case_dir.mkdir(parents=True, exist_ok=True)
        rec: dict = {"case": cname, "object": obj, "ref_width_mm": spec["ref_width_mm"], "ref_r_mm": spec["ref_r_mm"]}

        if obj not in node.object_poses:
            rec["status"] = "MISSING_OBJECT"
            results.append(rec)
            print(f"[{cname}] MISSING_OBJECT ({obj})", flush=True)
            continue

        pos_gt = list(node.object_poses[obj])
        click_xyz = [pos_gt[0], pos_gt[1], pos_gt[2] + float(spec["click_dz_m"])]
        uv = node.project(click_xyz)
        rec["gt_pos_m"] = [round(v, 4) for v in pos_gt]
        rec["gt_radial_mm"] = round(math.hypot(pos_gt[0], pos_gt[1]) * 1000.0, 1)

        if uv is None:
            rec["status"] = "PROJECT_FAIL"
            results.append(rec)
            print(f"[{cname}] PROJECT_FAIL", flush=True)
            continue

        u, v = uv
        rec["click_uv"] = [round(u, 1), round(v, 1)]
        in_fov = (0.0 <= u < w_img) and (0.0 <= v < h_img)
        rec["in_lookout_fov"] = in_fov
        if annotated is not None and in_fov:
            cv2.circle(annotated, (int(round(u)), int(round(v))), 8, (0, 255, 0), 2)
            cv2.putText(annotated, cname, (int(round(u)) + 10, int(round(v)) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        if not in_fov:
            rec["status"] = "OUT_OF_LOOKOUT_FOV"
            results.append(rec)
            print(f"[{cname}] OUT_OF_LOOKOUT_FOV uv=({u:.1f},{v:.1f}) in {w_img}x{h_img} r={rec['gt_radial_mm']}mm", flush=True)
            continue

        req = EstimateGrasp.Request()
        req.mode = "click"
        req.role = "primary"
        req.label = obj
        req.u = int(round(u))
        req.v = int(round(v))
        node.overlay_bgr = None
        fut = node.est_cli.call_async(req)
        while not fut.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        res = fut.result()
        tgt = res.target
        est_pos = [round(tgt.grasp_pose.pose.position.x, 4), round(tgt.grasp_pose.pose.position.y, 4), round(tgt.grasp_pose.pose.position.z, 4)]
        est_r_mm = round(math.hypot(est_pos[0], est_pos[1]) * 1000.0, 1)
        est_w_mm = round(float(tgt.width_m) * 1000.0, 1)
        est_h_mm = round(float(tgt.height_m) * 1000.0, 1)
        rec.update({
            "status": "GRASP_OK" if (res.success and tgt.grasp_ok) else "ESTIMATE_REJECTED",
            "grasp_ok": bool(tgt.grasp_ok),
            "reason": str(tgt.reason),
            "source": str(tgt.source),
            "est_pos_base_m": est_pos,
            "est_radial_mm": est_r_mm,
            "est_width_mm": est_w_mm,
            "width_err_mm": round(est_w_mm - spec["ref_width_mm"], 1) if spec["ref_width_mm"] is not None else None,
            "est_height_mm": est_h_mm,
            "score": round(float(tgt.score), 1),
        })
        node.spin_for(0.4)
        if node.overlay_bgr is not None:
            cv2.imwrite(str(case_dir / "grasp_overlay.png"), node.overlay_bgr)
        print(f"[{cname}] {rec['status']} uv=({u:.0f},{v:.0f}) r={est_r_mm}mm W={est_w_mm}mm H={est_h_mm}mm reason={rec['reason']}", flush=True)

        if args.execute and res.success and tgt.grasp_ok and node.task_act.wait_for_server(timeout_sec=5.0):
            goal = ExecuteTask.Goal()
            goal.goal.task_id = f"reg_{cname}"
            goal.goal.action = spec["action"]
            goal.goal.destination_zone = spec["zone"]
            goal.goal.release_mode = "immediate"
            goal.goal.grip_depth_m = float(args.grip_depth_m)
            goal.goal.enable_closed_loop_refine = False
            goal.goal.target = tgt
            sf = node.task_act.send_goal_async(goal)
            while not sf.done():
                rclpy.spin_once(node, timeout_sec=0.05)
            gh = sf.result()
            if gh.accepted:
                rf = gh.get_result_async()
                while not rf.done():
                    rclpy.spin_once(node, timeout_sec=0.05)
                eres = rf.result().result
                rec["execute_status"] = str(eres.status)
                rec["execute_error"] = str(eres.error_code)
                rec["execute_phase"] = str(eres.phase)

        (case_dir / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results.append(rec)

    if annotated is not None:
        cv2.imwrite(str(out_dir / "wrist_lookout_clicks.png"), annotated)

    summary = {
        "scene": "configs/scenes/baseline_before_6dof.yaml",
        "camera": {"width": w_img, "height": h_img, "frame_id": node.cam_info.header.frame_id, "fx": round(float(node.cam_info.k[0]), 2)},
        "execute_enabled": bool(args.execute),
        "cases": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved regression artifacts -> {out_dir}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
