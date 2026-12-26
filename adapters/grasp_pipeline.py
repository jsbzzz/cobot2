"""Cut-Point B Grasp Pipeline: common_ros_ws seg/target_cloud -> pca_2d -> IsaacRobotDriver.

Runs under ROS 2 Jazzy system Python (3.12) with common_ros_ws sourced:
  source /opt/ros/jazzy/setup.bash
  source ~/workspace/common_ros_ws/install/setup.bash
  python3 adapters/grasp_pipeline.py --execute
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from adapters.isaac_robot_driver import IsaacRobotDriver, load_robot_config, rotmat_to_quat_xyzw
from pca_2d.grasp_2d_pca import Pca2DConfig, estimate_grasp_2d_pca, fuse_multiframe_pca

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROBOT_CFG = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i.yaml"
DEFAULT_URDF = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"


def _quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-8:
        return np.eye(3)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def cloud_msg_to_xyz(msg: PointCloud2) -> np.ndarray:
    """Decode sensor_msgs/PointCloud2 (x, y, z float32) into (N, 3) float64 array."""
    n = msg.width * msg.height
    if n == 0 or msg.point_step < 12:
        return np.zeros((0, 3), dtype=np.float64)
    raw = memoryview(msg.data)
    pts = []
    for i in range(n):
        x, y, z = struct.unpack_from("<fff", raw, i * msg.point_step)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


class GraspPipelineNode(Node):
    def __init__(
        self,
        robot_cfg: dict,
        floor_z_m: float,
        d_insert_m: float,
        cloud_topic: str,
        use_sim_time: bool = False,
    ):
        params = [Parameter("use_sim_time", Parameter.Type.BOOL, use_sim_time)]
        super().__init__("cobot2_grasp_pipeline", parameter_overrides=params)
        self.robot_cfg = robot_cfg
        self.base_frame = robot_cfg["robot"]["base_frame"]
        self.floor_z_m = float(floor_z_m)
        self._last_clock_ns = 0

        self.pca_cfg = Pca2DConfig(
            floor_z_m=self.floor_z_m,
            max_gripper_open_m=float(robot_cfg["gripper"]["max_grasp_width_m"]),
            d_insert_m=float(d_insert_m),
            finger_floor_clearance_m=float(robot_cfg["safety"]["floor_clearance_m"]),
            floor_point_margin_m=0.012,
            tool_convention=robot_cfg["robot"]["tool_convention"],
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        topics = robot_cfg["topics"]
        self.pose_pub = self.create_publisher(PoseStamped, topics["grasp_pose"], 10)
        self.meta_pub = self.create_publisher(String, topics["grasp_meta"], 10)
        self.sel_pub = self.create_publisher(String, topics["selected_object"], 10)

        self.estimates = []
        self.create_subscription(PointCloud2, cloud_topic, self._on_cloud, qos_profile_sensor_data)

    def _on_cloud(self, msg: PointCloud2) -> None:
        # Detect ROS clock rewind (e.g. Isaac Sim Stop -> Play with use_sim_time)
        now_ns = self.get_clock().now().nanoseconds
        if now_ns < self._last_clock_ns:
            self.get_logger().info("Clock jump detected -> clearing TF buffer and stale PCA estimates.")
            self.tf_buffer.clear()
            self.estimates.clear()
        self._last_clock_ns = now_ns

        pts_cam = cloud_msg_to_xyz(msg)
        if len(pts_cam) < self.pca_cfg.min_valid_points:
            return
        src_frame = msg.header.frame_id or self.robot_cfg["camera"]["frame_id"]
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                src_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.2),
            )
        except Exception as exc:
            self.get_logger().warn(f"TF lookup {self.base_frame} <- {src_frame} failed: {exc}", throttle_duration_sec=2.0)
            return

        t = tf.transform.translation
        q = tf.transform.rotation
        R = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
        t_vec = np.array([t.x, t.y, t.z], dtype=np.float64)
        pts_base = (pts_cam @ R.T) + t_vec

        res = estimate_grasp_2d_pca(pts_base, self.pca_cfg)
        if res is None:
            return
        self.estimates.append(res)
        is_valid = bool(res.within_gripper and res.is_stable)
        reason = "ok" if is_valid else ("width_exceeds_gripper" if not res.within_gripper else "unstable")

        # Publish PoseStamped + meta + cobot2-compatible JSON
        qx, qy, qz, qw = rotmat_to_quat_xyzw(res.R_tcp)
        ps = PoseStamped()
        ps.header.stamp = msg.header.stamp
        ps.header.frame_id = self.base_frame
        ps.pose.position.x = float(res.pos_m[0])
        ps.pose.position.y = float(res.pos_m[1])
        ps.pose.position.z = float(res.pos_m[2])
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        self.pose_pub.publish(ps)

        meta = {
            "method": "pca_2d",
            "pos_m": [round(float(v), 4) for v in res.pos_m],
            "width_m": round(float(res.width_minor_m), 4),
            "length_m": round(float(res.length_major_m), 4),
            "yaw_deg": round(float(res.yaw_deg), 2),
            "z_surface_m": round(float(res.z_surface_m), 4),
            "is_valid": is_valid,
            "reason": reason,
            "num_points": int(res.num_valid_pts),
        }
        self.meta_pub.publish(String(data=json.dumps(meta)))

        sel = {
            "name": "target",
            "stamp": time.time(),
            "visible": True,
            "base_mm": [round(float(v) * 1000.0, 1) for v in res.pos_m],
            "height_mm": round((float(res.z_surface_m) - self.floor_z_m) * 1000.0, 1),
            "width_mm": round(float(res.width_minor_m) * 1000.0, 1),
            "angle_deg": round(float(res.yaw_deg), 1),
            "is_valid": is_valid,
        }
        self.sel_pub.publish(String(data=json.dumps(sel)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CFG)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--cloud-topic", default="/seg/target_cloud")
    parser.add_argument("--floor-z", type=float, default=0.0)
    parser.add_argument("--d-insert", type=float, default=0.025, help="Insertion depth below surface [m]")
    parser.add_argument("--frames", type=int, default=3, help="Frames to fuse before pick")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--execute", action="store_true", help="Execute Pick & Lift on Isaac Sim")
    parser.add_argument("--dry-run", action="store_true", help="Run safety checks only without moving")
    parser.add_argument("--place-back", action=argparse.BooleanOptionalAction, default=True,
                        help="Place object back and open gripper after lift (matches cobot2/pick_lift.py)")
    parser.add_argument("--return-home", action=argparse.BooleanOptionalAction, default=True,
                        help="Return arm to home pose preset after sequence")
    parser.add_argument("--home-pose", default="tabletop_ready", help="Pose preset name for return-home")
    parser.add_argument("--use-sim-time", action="store_true", help="Follow /clock and clear TF on Stop->Play time jump")
    args = parser.parse_args()

    robot_cfg = load_robot_config(args.robot_config)
    rclpy.init()
    node = GraspPipelineNode(
        robot_cfg,
        args.floor_z,
        args.d_insert,
        args.cloud_topic,
        use_sim_time=args.use_sim_time,
    )
    driver = IsaacRobotDriver(node, robot_cfg, args.urdf)

    if not driver.wait_for_state(timeout_s=10.0):
        print("[ERROR] Timed out waiting for /dsr01/joint_states and /sim/gripper/width", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    t0 = time.monotonic()
    while time.monotonic() - t0 < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.05)
        if len(node.estimates) >= args.frames:
            break

    if not node.estimates:
        print(f"[ERROR] No valid PCA grasp estimates received from {args.cloud_topic}", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    fused = fuse_multiframe_pca(node.estimates[-args.frames:], node.pca_cfg)
    if fused is None:
        print("[ERROR] Multiframe PCA fusion failed", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    fused_valid = bool(fused.within_gripper and fused.is_stable)
    fused_reason = "ok" if fused_valid else ("width_exceeds_gripper" if not fused.within_gripper else "unstable")
    print(
        f"[FUSED] frames={min(len(node.estimates), args.frames)} valid={fused_valid} ({fused_reason}) "
        f"pos_m={np.round(fused.pos_m, 4)} width_mm={fused.width_minor_m*1000:.1f} "
        f"yaw_deg={fused.yaw_deg:.1f} z_surface_m={fused.z_surface_m:.3f}",
        flush=True,
    )

    rc = 0
    if args.execute or args.dry_run:
        if not fused_valid:
            print(f"[ABORT] Fused grasp invalid: {fused_reason}", flush=True)
            rc = 2
        else:
            result = driver.pick_and_lift(
                fused.pos_m,
                fused.R_tcp,
                fused.width_minor_m,
                floor_z_m=args.floor_z,
                dry_run=args.dry_run,
                place_back=args.place_back,
                return_home=args.return_home,
                home_pose=args.home_pose,
            )
            print(
                f"[PICK_RESULT] success={result.success} reason={result.reason} "
                f"final_width_mm={result.final_gripper_width_m*1000:.1f}",
                flush=True,
            )
            for name, p_before in result.objects_before.items():
                p_after = result.objects_after.get(name, p_before)
                dz = (p_after[2] - p_before[2]) * 1000.0
                print(f"  obj={name:12s} before={p_before} after={p_after} dz={dz:+.1f} mm", flush=True)
            if not result.success:
                rc = 3

    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
