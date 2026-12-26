"""ROS 2 Jazzy robot/gripper driver adapter for Isaac Sim M0609 + RG2.

Provides the same safety checks and Pick-and-Lift sequence as cobot2/pick_lift.py,
replacing Doosan dsr_msgs2 + OnRobot Modbus calls with Isaac Sim ROS 2 topics.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, String

from sim.kinematics import ARM_JOINTS, M0609Kinematics


def rotmat_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to (x, y, z, w) quaternion."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return float(x), float(y), float(z), float(w)


@dataclass
class PickResult:
    success: bool
    reason: str
    grasp_pos_m: list[float]
    final_gripper_width_m: float
    objects_before: dict[str, list[float]]
    objects_after: dict[str, list[float]]


class IsaacRobotDriver:
    """Controls Isaac Sim M0609 + RG2 over ROS 2 topics with cobot2 safety guards."""

    def __init__(self, node: Node, robot_cfg: dict[str, Any], urdf_path: str | Path):
        self.node = node
        self.cfg = robot_cfg
        self.topics = robot_cfg["topics"]
        self.safety = robot_cfg["safety"]
        self.gripper_cfg = robot_cfg["gripper"]
        self.kin = M0609Kinematics(urdf_path)

        self.joint_q_rad: np.ndarray | None = None
        self.gripper_width_m: float | None = None
        self.object_poses: dict[str, list[float]] = {}

        self.tcp_pub = node.create_publisher(PoseStamped, self.topics["sim_tcp_cmd"], 10)
        self.joint_pub = node.create_publisher(JointState, self.topics["sim_joint_cmd"], 10)
        self.gripper_pub = node.create_publisher(Float32, self.topics["sim_gripper_cmd"], 10)

        node.create_subscription(JointState, self.topics["joint_states"], self._on_joint_state, 10)
        node.create_subscription(Float32, self.topics["sim_gripper_width"], self._on_gripper_width, 10)
        node.create_subscription(String, "/sim/debug/object_poses", self._on_object_poses, 10)

    def _on_joint_state(self, msg: JointState) -> None:
        by_name = dict(zip(msg.name, msg.position))
        if all(j in by_name for j in ARM_JOINTS):
            self.joint_q_rad = np.array([float(by_name[j]) for j in ARM_JOINTS], dtype=np.float64)

    def _on_gripper_width(self, msg: Float32) -> None:
        self.gripper_width_m = float(msg.data)

    def _on_object_poses(self, msg: String) -> None:
        try:
            self.object_poses = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def spin_wait(self, seconds: float) -> None:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait_for_state(self, timeout_s: float = 10.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.joint_q_rad is not None and self.gripper_width_m is not None:
                return True
        return False

    def current_tcp_pos(self) -> np.ndarray | None:
        if self.joint_q_rad is None:
            return None
        return self.kin.fk_tcp(self.joint_q_rad)[:3, 3]

    def set_gripper_width(self, width_m: float, settle_s: float = 1.2) -> None:
        msg = Float32()
        msg.data = float(np.clip(width_m, 0.0, float(self.gripper_cfg["max_open_width_m"])))
        self.gripper_pub.publish(msg)
        self.spin_wait(settle_s)

    def move_tcp(
        self,
        pos_m: np.ndarray,
        R_tcp: np.ndarray,
        pos_tol_m: float = 0.015,
        timeout_s: float = 8.0,
    ) -> bool:
        p = np.asarray(pos_m, dtype=np.float64)
        qx, qy, qz, qw = rotmat_to_quat_xyzw(R_tcp)
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.cfg["robot"]["base_frame"]
        msg.pose.position.x = float(p[0])
        msg.pose.position.y = float(p[1])
        msg.pose.position.z = float(p[2])
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.tcp_pub.publish(msg)

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            cur = self.current_tcp_pos()
            if cur is not None and float(np.linalg.norm(cur - p)) <= pos_tol_m:
                self.spin_wait(0.3)
                return True
        return False

    def move_joints(
        self,
        q_rad: np.ndarray,
        joint_tol_rad: float = 0.035,
        timeout_s: float = 8.0,
    ) -> bool:
        target = np.asarray(q_rad, dtype=np.float64)
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(ARM_JOINTS)
        msg.position = [float(v) for v in target]
        self.joint_pub.publish(msg)

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.joint_q_rad is not None and float(np.max(np.abs(self.joint_q_rad - target))) <= joint_tol_rad:
                self.spin_wait(0.3)
                return True
        return False

    def return_home(self, pose_preset: str = "tabletop_ready") -> bool:
        poses = self.cfg["robot"]["poses_deg"]
        if pose_preset not in poses:
            self.node.get_logger().warn(f"Unknown pose preset '{pose_preset}'")
            return False
        q_home = np.array([math.radians(poses[pose_preset][j]) for j in ARM_JOINTS], dtype=np.float64)
        return self.move_joints(q_home)

    def check_safety(self, pos_m: np.ndarray, width_m: float, floor_z_m: float) -> tuple[bool, str]:
        x, y, z = float(pos_m[0]), float(pos_m[1]), float(pos_m[2])
        x_min, x_max = [float(v) for v in self.safety["workspace_x_m"]]
        y_min, y_max = [float(v) for v in self.safety["workspace_y_m"]]
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            return False, f"out_of_workspace: ({x:.3f}, {y:.3f}) not in X[{x_min},{x_max}], Y[{y_min},{y_max}]"
        max_w = float(self.gripper_cfg["max_grasp_width_m"])
        min_w = float(self.gripper_cfg["min_width_m"])
        if width_m < min_w or width_m > max_w:
            return False, f"width_out_of_range: {width_m*1000:.1f} mm (allowed {min_w*1000:.0f}~{max_w*1000:.0f} mm)"
        min_z = floor_z_m + float(self.safety["floor_clearance_m"])
        if z < min_z:
            return False, f"below_floor_clearance: z={z:.3f} m < {min_z:.3f} m"
        return True, "ok"

    def pick_and_lift(
        self,
        pos_m: np.ndarray,
        R_tcp: np.ndarray,
        width_m: float,
        floor_z_m: float = 0.0,
        dry_run: bool = False,
        place_back: bool = True,
        return_home: bool = True,
        home_pose: str = "tabletop_ready",
    ) -> PickResult:
        p = np.asarray(pos_m, dtype=np.float64).copy()
        min_z = floor_z_m + float(self.safety["floor_clearance_m"])
        p[2] = max(p[2], min_z)

        ok, reason = self.check_safety(p, width_m, floor_z_m)
        before = dict(self.object_poses)
        if not ok:
            return PickResult(False, reason, p.tolist(), float(self.gripper_width_m or 0.0), before, before)
        if dry_run:
            return PickResult(True, "dry_run_passed", p.tolist(), float(self.gripper_width_m or 0.0), before, before)

        approach_z = p[2] + float(self.safety["approach_clearance_m"])
        lift_z = p[2] + float(self.safety["lift_height_m"])
        open_w = min(float(self.gripper_cfg["max_open_width_m"]), width_m + 0.040)
        p_approach = np.array([p[0], p[1], approach_z])
        p_lift = np.array([p[0], p[1], lift_z])

        total_steps = 5 + (3 if place_back else 0) + (1 if return_home else 0)
        step = 1

        self.node.get_logger().info(f"[PICK] {step}/{total_steps} Open gripper -> {open_w*1000:.1f} mm")
        self.set_gripper_width(open_w, settle_s=0.8)
        step += 1

        self.node.get_logger().info(f"[PICK] {step}/{total_steps} Move approach -> {np.round(p_approach, 3)}")
        if not self.move_tcp(p_approach, R_tcp):
            return PickResult(False, "approach_timeout", p.tolist(), float(self.gripper_width_m or 0.0), before, dict(self.object_poses))
        step += 1

        self.node.get_logger().info(f"[PICK] {step}/{total_steps} Descend grasp -> {np.round(p, 3)}")
        if not self.move_tcp(p, R_tcp):
            return PickResult(False, "descend_timeout", p.tolist(), float(self.gripper_width_m or 0.0), before, dict(self.object_poses))
        step += 1

        self.node.get_logger().info(f"[PICK] {step}/{total_steps} Close gripper")
        self.set_gripper_width(0.0, settle_s=1.5)
        step += 1

        self.node.get_logger().info(f"[PICK] {step}/{total_steps} Lift -> {np.round(p_lift, 3)}")
        if not self.move_tcp(p_lift, R_tcp):
            return PickResult(False, "lift_timeout", p.tolist(), float(self.gripper_width_m or 0.0), before, dict(self.object_poses))
        step += 1

        # Snapshot object poses at the lifted apex (proves grasp/lift succeeded even if placed back)
        self.spin_wait(0.8)
        after_lift = dict(self.object_poses)
        held_w = float(self.gripper_width_m or 0.0)

        if place_back:
            self.node.get_logger().info(f"[PICK] {step}/{total_steps} Place back -> {np.round(p, 3)}")
            if not self.move_tcp(p, R_tcp):
                return PickResult(False, "place_back_timeout", p.tolist(), held_w, before, after_lift)
            step += 1

            self.node.get_logger().info(f"[PICK] {step}/{total_steps} Release gripper -> {open_w*1000:.1f} mm")
            self.set_gripper_width(open_w, settle_s=0.8)
            step += 1

            self.node.get_logger().info(f"[PICK] {step}/{total_steps} Retract -> {np.round(p_approach, 3)}")
            if not self.move_tcp(p_approach, R_tcp):
                return PickResult(False, "retract_timeout", p.tolist(), held_w, before, after_lift)
            step += 1

        if return_home:
            self.node.get_logger().info(f"[PICK] {step}/{total_steps} Return home -> {home_pose}")
            if not self.return_home(home_pose):
                return PickResult(False, "return_home_timeout", p.tolist(), held_w, before, after_lift)

        return PickResult(True, "completed", p.tolist(), held_w, before, after_lift)


def load_robot_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
