#!/usr/bin/env python3
"""Drop-in Doosan M0609 virtual controller (dsr_msgs2 + /rt_topic/*) for Isaac Sim 5.1.0.

Runs in ROS 2 Jazzy (Python 3.12) and translates the exact 10 dsr_msgs2 services and
4 /rt_topic/* streams expected by `cobot2_control/m0609_arm.py` into smooth 50 Hz
joint commands (`/sim/robot/joint_cmd`) consumed by Isaac Sim's SingleArticulation bridge.

Zero modifications to `cobot2_control`, `cobot2_perception`, or `cobot2_hmi` are required.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sim.kinematics import ARM_JOINTS, M0609Kinematics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"

DR_STATE_IDLE = 0
DR_STATE_BUSY = 2
ROBOT_MODE_AUTONOMOUS = 1
STATE_STANDBY = 1
STATE_MOVING = 2


def _wrap_deg(angle_deg: float) -> float:
    return float((float(angle_deg) + 180.0) % 360.0 - 180.0)


def doosan_zyz_to_matrix(pose_mm_deg: Sequence[float]) -> np.ndarray:
    """Convert Doosan `[x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]` (ZYZ) -> 4x4 SE(3) [m]."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("ZYZ", [float(v) for v in pose_mm_deg[3:6]], degrees=True).as_matrix()
    T[:3, 3] = np.array([float(v) * 0.001 for v in pose_mm_deg[:3]], dtype=np.float64)
    return T


def matrix_to_doosan_zyz(T_base_tcp: np.ndarray, cur_zyz_deg: Sequence[float] = (0.0, 180.0, 0.0)) -> List[float]:
    """Convert 4x4 SE(3) [m] -> gimbal-lock-safe Doosan `[x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]`."""
    R = np.asarray(T_base_tcp[:3, :3], dtype=np.float64)
    pos_mm = [float(T_base_tcp[i, 3]) * 1000.0 for i in range(3)]
    c_rx, c_ry, c_rz = float(cur_zyz_deg[0]), float(cur_zyz_deg[1]), float(cur_zyz_deg[2])
    r22 = max(-1.0, min(1.0, float(R[2, 2])))
    if 1.0 - r22 < 1e-6:
        s = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
        rx = _wrap_deg(c_rx)
        rz = _wrap_deg(s - rx)
        zyz = [rx, 0.0, rz]
    elif 1.0 + r22 < 1e-6:
        diff = math.degrees(math.atan2(-float(R[1, 0]), -float(R[0, 0])))
        rx = _wrap_deg(c_rx)
        rz = _wrap_deg(rx - diff)
        zyz = [rx, 180.0, rz]
    else:
        beta = math.degrees(math.acos(r22))
        alpha = math.degrees(math.atan2(float(R[1, 2]), float(R[0, 2])))
        gamma = math.degrees(math.atan2(float(R[2, 1]), -float(R[2, 0])))
        b1 = [_wrap_deg(alpha), beta, _wrap_deg(gamma)]
        b2 = [_wrap_deg(alpha + 180.0), -beta, _wrap_deg(gamma + 180.0)]
        d1 = sum(abs(_wrap_deg(a - b)) for a, b in zip(b1, (c_rx, c_ry, c_rz)))
        d2 = sum(abs(_wrap_deg(a - b)) for a, b in zip(b2, (c_rx, c_ry, c_rz)))
        zyz = b1 if d1 <= d2 else b2
    return pos_mm + zyz


def _trapezoid_profile(u: float, accel_frac: float = 0.12) -> float:
    """Smooth ramp-in / constant-velocity / ramp-out profile in [0, 1] without initial jerk spike."""
    a = min(0.45, max(0.02, float(accel_frac)))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    v = 1.0 / (1.0 - a)
    if u < a:
        return 0.5 * (v / a) * u * u
    if u > 1.0 - a:
        d = 1.0 - u
        return 1.0 - 0.5 * (v / a) * d * d
    return 0.5 * v * a + v * (u - a)


def plan_joint_trajectory(
    q_start_rad: np.ndarray,
    q_goal_rad: np.ndarray,
    vel_deg_s: float = 30.0,
    duration_s: float = 0.0,
    rate_hz: float = 50.0,
) -> List[np.ndarray]:
    """Generate smooth trapezoidal joint-space waypoints from q_start to q_goal [rad]."""
    q0 = np.asarray(q_start_rad, dtype=np.float64)
    q1 = np.asarray(q_goal_rad, dtype=np.float64)
    max_delta_deg = float(np.max(np.abs(np.degrees(q1 - q0))))
    if max_delta_deg < 1e-3:
        return [q1.copy()]
    spd = max(5.0, float(vel_deg_s))
    total_s = float(duration_s) if duration_s > 0.0 else max(0.20, max_delta_deg / spd)
    n_steps = max(2, int(math.ceil(total_s * rate_hz)))
    pts = []
    for k in range(1, n_steps + 1):
        s = _trapezoid_profile(k / n_steps)
        pts.append(q0 + s * (q1 - q0))
    return pts


def plan_cartesian_trajectory(
    kin: M0609Kinematics,
    q_start_rad: np.ndarray,
    T_goal: np.ndarray,
    vel_mm_s: float = 40.0,
    vel_deg_s: float = 30.0,
    duration_s: float = 0.0,
    rate_hz: float = 50.0,
) -> Optional[List[np.ndarray]]:
    """Generate straight-line SE(3) TCP trajectory solved continuously via seeded DLS IK."""
    T_start = kin.fk_tcp(q_start_rad)
    p0 = T_start[:3, 3]
    p1 = T_goal[:3, 3]
    R0 = T_start[:3, :3]
    R1 = T_goal[:3, :3]

    dist_mm = float(np.linalg.norm(p1 - p0)) * 1000.0
    dR = R0.T @ R1
    cos_val = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
    ang_deg = math.degrees(math.acos(cos_val))

    if dist_mm < 0.2 and ang_deg < 0.2:
        q_end, _, _, ok = kin.ik_tcp(p1, R1, q_start_rad)
        return [q_end] if ok else None

    v_lin = max(5.0, float(vel_mm_s))
    v_rot = max(5.0, float(vel_deg_s))
    total_s = float(duration_s) if duration_s > 0.0 else max(0.15, dist_mm / v_lin, ang_deg / v_rot)
    n_steps = max(2, int(math.ceil(total_s * rate_hz)))

    key_rots = Rotation.from_matrix([R0, R1])
    slerp = Slerp([0.0, 1.0], key_rots)

    waypoints: List[np.ndarray] = []
    q_seed = np.asarray(q_start_rad, dtype=np.float64).copy()
    for k in range(1, n_steps + 1):
        s = _trapezoid_profile(k / n_steps)
        p_k = p0 + s * (p1 - p0)
        R_k = slerp(s).as_matrix()
        tol_p = 2e-4 if k == n_steps else 1.5e-3
        tol_r = 1e-3 if k == n_steps else 8e-3
        iters = 300 if k == n_steps else 120
        q_sol, pe, re, ok = kin.ik_tcp(p_k, R_k, q_seed, max_iters=iters, pos_tol_m=tol_p, rot_tol_rad=tol_r)
        if not ok:
            # Never loosen the final waypoint past ReachPose (2.0 mm) tolerance.
            # Near wrist singularity (j5 ~ 0 deg), pick the lowest weighted wrist-jump solution
            # across higher damping (0.05 smooths J4/J6 whips) and small J5 seeds.
            retry_p = 8e-4 if k == n_steps else 3e-3
            retry_r = 3e-3 if k == n_steps else 1.5e-2
            wrist_w = np.array([1.0, 1.0, 1.0, 2.5, 1.5, 2.5], dtype=np.float64)
            cands: List[tuple[float, np.ndarray]] = []
            for damp in (0.05, 0.01):
                qc, _, _, okc = kin.ik_tcp(
                    p_k, R_k, q_seed, max_iters=400, pos_tol_m=retry_p, rot_tol_rad=retry_r, damping=damp
                )
                if okc:
                    cands.append((float(np.sum(wrist_w * np.abs(qc - q_seed))), qc))
            if abs(float(q_seed[4])) < math.radians(5.0):
                for j5_kick_deg in (-6.0, 6.0):
                    q_kick = q_seed.copy()
                    q_kick[4] = float(np.clip(q_kick[4] + math.radians(j5_kick_deg), kin.lower_limits[4], kin.upper_limits[4]))
                    qc, _, _, okc = kin.ik_tcp(
                        p_k, R_k, q_kick, max_iters=400, pos_tol_m=retry_p, rot_tol_rad=retry_r, damping=0.05
                    )
                    if okc:
                        cands.append((float(np.sum(wrist_w * np.abs(qc - q_seed))), qc))
            if not cands:
                return None
            cands.sort(key=lambda item: item[0])
            q_sol = cands[0][1]
        waypoints.append(q_sol)
        q_seed = q_sol
    return waypoints


def solve_ik_with_sol_space(
    kin: M0609Kinematics,
    pose_mm_deg: Sequence[float],
    *,
    sol_space: int = 2,
    ref: int = 0,
    q_cur_rad: Optional[np.ndarray] = None,
    pos_tol_m: float = 2.0e-3,
    rot_tol_rad: float = 1.0e-2,
) -> tuple[List[float], bool]:
    """Pure-Python M0609 IK solver implementing `dsr_msgs2/srv/Ikin` semantics.

    Returns `(conv_posj_deg[6], success)`. Different `sol_space` values select deterministic
    elbow/wrist seeds so callers (`solve_ik_deg`, `check_pose_reachable`) can search multiple
    valid branches while rejecting solutions beyond joint limits.
    """
    if int(ref) not in (0, 2):
        return [0.0] * 6, False
    T_goal = doosan_zyz_to_matrix(pose_mm_deg)
    p_des = T_goal[:3, 3]
    R_des = T_goal[:3, :3]

    nominal = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0]).astype(np.float64)
    q_cur = np.asarray(q_cur_rad, dtype=np.float64) if q_cur_rad is not None else nominal
    seed_table = {
        0: [q_cur, np.radians([0.0, 15.0, -80.0, 0.0, -105.0, 0.0])],
        1: [np.radians([0.0, 20.0, 65.0, 0.0, 95.0, 0.0]), q_cur],
        2: [nominal, q_cur],
        3: [np.radians([0.0, -10.0, 95.0, 0.0, 85.0, 0.0]), q_cur],
        4: [np.radians([0.0, 25.0, -65.0, 0.0, -95.0, 0.0]), q_cur],
    }
    seeds = seed_table.get(int(sol_space) % 5, [q_cur, nominal])

    wrist_w = np.array([1.0, 1.0, 1.0, 2.5, 1.5, 2.5], dtype=np.float64)
    best: Optional[tuple[float, np.ndarray]] = None
    for sd in seeds:
        for damp in (0.04, 0.01):
            q_sol, pe, re, ok = kin.ik_tcp(
                p_des, R_des, sd, max_iters=350, pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, damping=damp
            )
            if not ok or pe > pos_tol_m or re > rot_tol_rad:
                continue
            q_deg = np.degrees(q_sol)
            if abs(float(q_deg[2])) > 149.0 or np.any(q_sol < kin.lower_limits - 1e-4) or np.any(q_sol > kin.upper_limits + 1e-4):
                continue
            cost = float(np.sum(wrist_w * np.abs(q_sol - q_cur)))
            if best is None or cost < best[0]:
                best = (cost, q_deg)
    if best is None:
        return [0.0] * 6, False
    return [float(v) for v in best[1]], True


@dataclass
class _ActiveMotion:
    waypoints: List[np.ndarray]
    index: int = 0
    done_event: threading.Event = None

    def __post_init__(self):
        if self.done_event is None:
            self.done_event = threading.Event()


def main() -> None:
    import rclpy
    from dsr_msgs2.srv import (
        CheckMotion,
        GetCurrentPosj,
        GetCurrentPosx,
        GetCurrentTcp,
        GetRobotMode,
        GetRobotState,
        GetToolForce,
        Ikin,
        MoveJoint,
        MoveLine,
        MoveStop,
    )
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray, String

    class IsaacDsrControllerNode(Node):
        def __init__(self):
            super().__init__("isaac_dsr_controller")
            self.cb = ReentrantCallbackGroup()

            self.declare_parameter("urdf_path", str(DEFAULT_URDF))
            self.declare_parameter("tcp_name", "GripperDA_v2")
            self.declare_parameter("tcp_z_mm", 222.0)
            self.declare_parameter("namespace", "/dsr01")
            self.declare_parameter("controller", "dsr_controller2")
            self.declare_parameter("joint_states_topic", "/dsr01/joint_states")
            self.declare_parameter("joint_cmd_topic", "/sim/robot/joint_cmd")
            self.declare_parameter("rt_topic_prefix", "/rt_topic")
            self.declare_parameter("control_hz", 50.0)

            urdf_path = Path(str(self.get_parameter("urdf_path").value)).expanduser()
            self.tcp_name = str(self.get_parameter("tcp_name").value)
            tcp_z_m = float(self.get_parameter("tcp_z_mm").value) * 0.001
            ns = str(self.get_parameter("namespace").value).rstrip("/")
            ctrl = str(self.get_parameter("controller").value).strip("/")
            srv_prefix = f"{ns}/{ctrl}/" if ns else f"/{ctrl}/"
            rt_prefix = str(self.get_parameter("rt_topic_prefix").value).rstrip("/")
            self.control_hz = max(10.0, float(self.get_parameter("control_hz").value))

            self.kin = M0609Kinematics(urdf_path, tcp_z_offset_m=tcp_z_m, end_link="link_6")

            self.lock = threading.Lock()
            self.has_joints = False
            self.q_rad = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0]).astype(np.float64)
            self.last_pose_mm_deg: List[float] = matrix_to_doosan_zyz(self.kin.fk_tcp(self.q_rad))
            self.last_pose_t = time.monotonic()
            self.tcp_vel = [0.0] * 6
            self.external_force = [0.0] * 6
            self.motion: Optional[_ActiveMotion] = None
            self.settle_ticks = 0
            self.settle_ok_ticks = 0
            self.settle_int_err = np.zeros(6, dtype=np.float64)
            self.hold_q_cmd: Optional[np.ndarray] = None

            # Subscriptions from Isaac Sim & F/T bridge
            self.create_subscription(
                JointState,
                str(self.get_parameter("joint_states_topic").value),
                self._on_joint_states,
                10,
                callback_group=self.cb,
            )
            self.create_subscription(
                Float64MultiArray,
                f"{rt_prefix}/external_tcp_force",
                self._on_ext_force,
                10,
                callback_group=self.cb,
            )
            # Clear cached gravity-trim hold pose on sim scene reset so old episode pose never replays
            self.create_subscription(
                String,
                "/sim/reset_done",
                self._on_reset_done,
                10,
                callback_group=self.cb,
            )

            # Command publisher to Isaac Sim SingleArticulation bridge
            self.joint_cmd_pub = self.create_publisher(
                JointState, str(self.get_parameter("joint_cmd_topic").value), 10
            )

            # RT status topics consumed by cobot2_control/m0609_arm.py
            self.rt_posx_pub = self.create_publisher(Float64MultiArray, f"{rt_prefix}/actual_tcp_position", 10)
            self.rt_vel_pub = self.create_publisher(Float64MultiArray, f"{rt_prefix}/actual_tcp_velocity", 10)
            self.rt_posj_pub = self.create_publisher(Float64MultiArray, f"{rt_prefix}/actual_joint_position", 10)
            self.rt_state_pub = self.create_publisher(Float64MultiArray, f"{rt_prefix}/robot_state", 10)

            # 11 dsr_msgs2 services expected by m0609_arm.py (including motion/ikin for Phase 1/2 IK filtering)
            self.create_service(MoveLine, srv_prefix + "motion/move_line", self._cb_move_line, callback_group=self.cb)
            self.create_service(MoveJoint, srv_prefix + "motion/move_joint", self._cb_move_joint, callback_group=self.cb)
            self.create_service(MoveStop, srv_prefix + "motion/move_stop", self._cb_move_stop, callback_group=self.cb)
            self.create_service(CheckMotion, srv_prefix + "motion/check_motion", self._cb_check_motion, callback_group=self.cb)
            self.create_service(Ikin, srv_prefix + "motion/ikin", self._cb_ikin, callback_group=self.cb)
            self.create_service(GetCurrentPosx, srv_prefix + "aux_control/get_current_posx", self._cb_get_posx, callback_group=self.cb)
            self.create_service(GetCurrentPosj, srv_prefix + "aux_control/get_current_posj", self._cb_get_posj, callback_group=self.cb)
            self.create_service(GetToolForce, srv_prefix + "aux_control/get_tool_force", self._cb_get_force, callback_group=self.cb)
            self.create_service(GetCurrentTcp, srv_prefix + "tcp/get_current_tcp", self._cb_get_tcp, callback_group=self.cb)
            self.create_service(GetRobotMode, srv_prefix + "system/get_robot_mode", self._cb_get_mode, callback_group=self.cb)
            self.create_service(GetRobotState, srv_prefix + "system/get_robot_state", self._cb_get_state, callback_group=self.cb)

            self.create_timer(1.0 / self.control_hz, self._tick, callback_group=self.cb)
            self.get_logger().info(
                f"isaac_dsr_controller ready | prefix={srv_prefix} tcp={self.tcp_name} "
                f"(Z={tcp_z_m*1000:.1f}mm) @{self.control_hz:.0f}Hz"
            )

        def _on_joint_states(self, msg: JointState) -> None:
            by_name = dict(zip(msg.name, msg.position))
            if not all(j in by_name for j in ARM_JOINTS):
                return
            q_new = np.array([float(by_name[j]) for j in ARM_JOINTS], dtype=np.float64)
            now = time.monotonic()
            with self.lock:
                self.q_rad = q_new
                self.has_joints = True
                T = self.kin.fk_tcp(q_new)
                new_pose = matrix_to_doosan_zyz(T, cur_zyz_deg=self.last_pose_mm_deg[3:6])
                dt = now - self.last_pose_t
                if dt >= 0.005:
                    vel = [(new_pose[i] - self.last_pose_mm_deg[i]) / dt for i in range(3)]
                    for i in range(3, 6):
                        vel.append(_wrap_deg(new_pose[i] - self.last_pose_mm_deg[i]) / dt)
                    # Light EMA to prevent finite-difference jitter from falsely flagging busy
                    self.tcp_vel = [0.6 * self.tcp_vel[i] + 0.4 * vel[i] for i in range(6)]
                    self.last_pose_t = now
                self.last_pose_mm_deg = new_pose

        def _on_ext_force(self, msg: Float64MultiArray) -> None:
            if len(msg.data) >= 3:
                vals = [float(v) for v in msg.data[:6]]
                while len(vals) < 6:
                    vals.append(0.0)
                with self.lock:
                    self.external_force = vals

        def _on_reset_done(self, _msg: String) -> None:
            with self.lock:
                if self.motion is not None:
                    self.motion.done_event.set()
                    self.motion = None
                self.hold_q_cmd = None
                self.settle_ticks = 0
                self.settle_ok_ticks = 0
                self.settle_int_err[:] = 0.0
            self.get_logger().info("reset_done: cleared hold_q_cmd and settle state")

        def _publish_joint_cmd(self, q_rad: np.ndarray) -> None:
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(ARM_JOINTS)
            msg.position = [float(v) for v in q_rad]
            self.joint_cmd_pub.publish(msg)

        def _tick(self) -> None:
            cmd_to_send: Optional[np.ndarray] = None
            with self.lock:
                if self.motion is not None:
                    if self.motion.index < len(self.motion.waypoints):
                        cmd_to_send = self.motion.waypoints[self.motion.index]
                        self.motion.index += 1
                    else:
                        # Hold final waypoint with slow anti-windup integral trim so the delayed
                        # (170 ms) loop stays critically damped without ringing/overshooting.
                        q_goal = self.motion.waypoints[-1]
                        j_err = q_goal - self.q_rad
                        self.settle_int_err = np.clip(
                            self.settle_int_err + 0.005 * j_err,
                            -math.radians(1.5),
                            math.radians(1.5),
                        )
                        cmd_to_send = q_goal + self.settle_int_err
                        self.hold_q_cmd = cmd_to_send.copy()
                        err_deg = float(np.max(np.abs(np.degrees(j_err))))
                        p_goal = self.kin.fk_tcp(q_goal)[:3, 3]
                        p_cur = self.kin.fk_tcp(self.q_rad)[:3, 3]
                        pos_err_mm = float(np.linalg.norm(p_goal - p_cur)) * 1000.0
                        self.settle_ticks += 1
                        if err_deg <= 0.25 and pos_err_mm <= 1.2:
                            self.settle_ok_ticks += 1
                        else:
                            self.settle_ok_ticks = 0
                        # Require 0.30s consecutive settle (> 0.17s transport delay) before standby
                        if self.settle_ok_ticks >= 15 or self.settle_ticks >= int(self.control_hz * 12.0):
                            self.get_logger().info(
                                f"settle_done ticks={self.settle_ticks} ok={self.settle_ok_ticks} "
                                f"pos_err={pos_err_mm:.2f}mm err_deg={err_deg:.2f} "
                                f"trim_deg={np.round(np.degrees(self.settle_int_err), 2).tolist()}"
                            )
                            self.motion.done_event.set()
                            self.motion = None
                            self.settle_ticks = 0
                            self.settle_ok_ticks = 0
                            self.settle_int_err[:] = 0.0
                elif self.hold_q_cmd is not None:
                    cmd_to_send = self.hold_q_cmd
                is_busy = self.motion is not None
                pose = list(self.last_pose_mm_deg)
                if is_busy:
                    vel = list(self.tcp_vel)
                    # Prevent slow controlled descents (e.g. 15 mm/s startup) from tripping <1 mm/s idle heuristic
                    if math.hypot(vel[0], vel[1], vel[2]) < 2.0 and max(abs(v) for v in vel[3:6]) < 1.0:
                        vel[2] = 5.0
                else:
                    vel = [0.0] * 6
                posj_deg = [float(v) for v in np.degrees(self.q_rad)]
                state_val = float(STATE_MOVING if is_busy else STATE_STANDBY)

            if cmd_to_send is not None:
                self._publish_joint_cmd(cmd_to_send)

            self.rt_posx_pub.publish(Float64MultiArray(data=pose))
            self.rt_vel_pub.publish(Float64MultiArray(data=vel))
            self.rt_posj_pub.publish(Float64MultiArray(data=posj_deg))
            self.rt_state_pub.publish(Float64MultiArray(data=[state_val]))

        def _start_motion(self, waypoints: List[np.ndarray], sync_type: int) -> bool:
            ev = threading.Event()
            with self.lock:
                if self.motion is not None:
                    self.motion.done_event.set()
                self.motion = _ActiveMotion(waypoints=waypoints, index=0, done_event=ev)
                self.settle_ticks = 0
                self.settle_ok_ticks = 0
                self.settle_int_err[:] = 0.0
            if int(sync_type) == 0:
                ev.wait(timeout=max(5.0, len(waypoints) / self.control_hz + 5.0))
            return True

        def _cb_move_joint(self, req: MoveJoint.Request, res: MoveJoint.Response):
            with self.lock:
                q_cur = self.q_rad.copy()
            target_deg = np.array([float(v) for v in req.pos[:6]], dtype=np.float64)
            if int(req.mode) == 1:
                q_goal = q_cur + np.radians(target_deg)
            else:
                q_goal = np.radians(target_deg)
            q_goal = np.clip(q_goal, self.kin.lower_limits, self.kin.upper_limits)
            vel = float(req.vel) if float(req.vel) > 0.0 else 30.0
            wps = plan_joint_trajectory(q_cur, q_goal, vel_deg_s=vel, duration_s=float(req.time), rate_hz=self.control_hz)
            self._start_motion(wps, int(req.sync_type))
            res.success = True
            return res

        def _cb_move_line(self, req: MoveLine.Request, res: MoveLine.Response):
            with self.lock:
                q_cur = self.q_rad.copy()
                cur_pose = list(self.last_pose_mm_deg)
            pos_req = [float(v) for v in req.pos[:6]]
            T_cur = self.kin.fk_tcp(q_cur)

            if int(req.mode) == 1:  # RELATIVE
                if int(req.ref) == 1:  # DR_TOOL
                    T_delta = doosan_zyz_to_matrix(pos_req)
                    T_goal = T_cur @ T_delta
                else:  # DR_BASE relative offset
                    target_pose = [cur_pose[i] + pos_req[i] for i in range(6)]
                    T_goal = doosan_zyz_to_matrix(target_pose)
            else:  # ABSOLUTE
                T_goal = doosan_zyz_to_matrix(pos_req)

            v_lin = float(req.vel[0]) if len(req.vel) > 0 and float(req.vel[0]) > 0.0 else 40.0
            v_rot = float(req.vel[1]) if len(req.vel) > 1 and float(req.vel[1]) > 0.0 else 30.0
            wps = plan_cartesian_trajectory(
                self.kin,
                q_cur,
                T_goal,
                vel_mm_s=v_lin,
                vel_deg_s=v_rot,
                duration_s=float(req.time),
                rate_hz=self.control_hz,
            )
            if wps is None:
                self.get_logger().warn(f"MoveLine IK failed for target={np.round(pos_req, 1)}")
                res.success = False
                return res
            self._start_motion(wps, int(req.sync_type))
            res.success = True
            return res

        def _cb_move_stop(self, _req: MoveStop.Request, res: MoveStop.Response):
            with self.lock:
                if self.motion is not None:
                    self.motion.done_event.set()
                    self.motion = None
                q_hold = self.q_rad.copy()
                self.hold_q_cmd = q_hold.copy()
            self._publish_joint_cmd(q_hold)
            res.success = True
            return res

        def _cb_check_motion(self, _req: CheckMotion.Request, res: CheckMotion.Response):
            with self.lock:
                busy = self.motion is not None
            res.status = DR_STATE_BUSY if busy else DR_STATE_IDLE
            res.success = True
            return res

        def _cb_ikin(self, req: Ikin.Request, res: Ikin.Response):
            with self.lock:
                q_cur = self.q_rad.copy()
            conv_deg, ok = solve_ik_with_sol_space(
                self.kin,
                req.pos,
                sol_space=int(req.sol_space),
                ref=int(req.ref),
                q_cur_rad=q_cur,
            )
            res.conv_posj = conv_deg
            res.success = bool(ok)
            return res

        def _cb_get_posx(self, _req: GetCurrentPosx.Request, res: GetCurrentPosx.Response):
            with self.lock:
                pose = list(self.last_pose_mm_deg) + [0.0]  # 7th element = sol_space
            arr = Float64MultiArray(data=pose)
            res.task_pos_info = [arr]
            res.success = True
            return res

        def _cb_get_posj(self, _req: GetCurrentPosj.Request, res: GetCurrentPosj.Response):
            with self.lock:
                res.pos = [float(v) for v in np.degrees(self.q_rad)]
            res.success = True
            return res

        def _cb_get_force(self, _req: GetToolForce.Request, res: GetToolForce.Response):
            with self.lock:
                res.tool_force = list(self.external_force)
            res.success = True
            return res

        def _cb_get_tcp(self, _req: GetCurrentTcp.Request, res: GetCurrentTcp.Response):
            res.info = self.tcp_name
            res.success = True
            return res

        def _cb_get_mode(self, _req: GetRobotMode.Request, res: GetRobotMode.Response):
            res.robot_mode = ROBOT_MODE_AUTONOMOUS
            res.success = True
            return res

        def _cb_get_state(self, _req: GetRobotState.Request, res: GetRobotState.Response):
            with self.lock:
                busy = self.motion is not None
            res.robot_state = STATE_MOVING if busy else STATE_STANDBY
            res.success = True
            return res

    rclpy.init()
    node = IsaacDsrControllerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
