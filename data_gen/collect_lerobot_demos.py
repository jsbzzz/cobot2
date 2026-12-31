#!/usr/bin/env python3
"""Collect variable-goal task E2E episodes from cobot2 Expert on Isaac Sim (Stage A, pure ROS 2).

Zero torch/lerobot dependency: writes audited raw episodes as compressed `.npz` + `manifest.json`
under `runs/datasets/raw/<run_id>/`, plus per-episode individual audit PNGs under
`runs/dataset_audit/<run_id>/` and a full attempt ledger (`attempts.jsonl`, `summary.csv`) that
also serves as the `Before` algorithm baseline.

Convert raw episodes into native LeRobot v3 format using `~/venvs/vla_lab/bin/python`:
  ~/venvs/vla_lab/bin/python data_gen/convert_to_lerobot.py --raw-dir runs/datasets/raw/<run_id>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import rclpy
import yaml
from cobot2_msgs.action import ExecuteTask
from cobot2_msgs.msg import GraspTarget
from cobot2_msgs.srv import EstimateGrasp
from data_gen.grasp_expert_6dof import (
    ConeSampleConfig,
    OBJECT_GEOM_SPECS,
    pick_cone_6dof_grasp,
    sample_6dof_grasp,
    upright_side_dest_quat_xyzw,
)
from sim.kinematics import M0609Kinematics
from onrobot_rg_msgs.msg import OnRobotRGInput
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import Buffer, TransformListener

ARM_JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")

# Per-object grip depth defaults (m) grounded in physical heights on assistive_room_pbr.yaml
DEFAULT_GRIP_DEPTH_M: dict[str, float] = {
    "mug": 0.032,
    "banana": 0.008,
    "pudding_box": 0.012,
    "large_marker": 0.008,
    "tomato_soup_can": 0.030,
    "mustard_bottle": 0.040,
    "cracker_box": 0.045,
}


def _img_msg_to_rgb(msg: Image, size_wh: tuple[int, int]) -> Optional[np.ndarray]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    if msg.encoding == "rgb8":
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    elif msg.encoding == "bgr8":
        bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        return None
    tw, th = size_wh
    if rgb.shape[1] != tw or rgb.shape[0] != th:
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb.copy()


def _quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_mul_xyzw(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _zyz_deg_to_quat_xyzw(rz1_deg: float, ry_deg: float, rz2_deg: float) -> tuple[float, float, float, float]:
    """Intrinsic ZYZ Euler degrees -> (qx, qy, qz, qw), matching Doosan `doosan_pose_to_pos_quat`."""
    a, b, c = math.radians(rz1_deg) * 0.5, math.radians(ry_deg) * 0.5, math.radians(rz2_deg) * 0.5
    q1 = (0.0, 0.0, math.sin(a), math.cos(a))
    q2 = (0.0, math.sin(b), 0.0, math.cos(b))
    q3 = (0.0, 0.0, math.sin(c), math.cos(c))
    return _quat_mul_xyzw(_quat_mul_xyzw(q1, q2), q3)


class DemoCollectorNode(Node):
    def __init__(self, img_size_wh: tuple[int, int]):
        super().__init__("cobot2_demo_collector")
        self.img_size_wh = img_size_wh
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.wrist_rgb: Optional[np.ndarray] = None
        self.top_rgb: Optional[np.ndarray] = None
        self.cam_info: Optional[CameraInfo] = None
        self.arm_q_rad: Optional[np.ndarray] = None
        self.rg2_q_rad: float = 0.0
        self.rt_force: np.ndarray = np.zeros(3, dtype=np.float32)
        self.object_poses: dict[str, list[float]] = {}
        self.object_states: dict[str, dict[str, list[float]]] = {}
        self.reset_ack: Optional[dict[str, Any]] = None

        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/overview/image_raw", self._on_top, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(JointState, "/dsr01/joint_states", self._on_arm_js, 10)
        self.create_subscription(JointState, "/sim/rg2/joint_states", self._on_rg2_js, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_obj, 10)
        self.create_subscription(String, "/sim/debug/object_states", self._on_obj_states, 10)
        self.create_subscription(String, "/sim/reset_done", self._on_reset_done, 10)
        self.create_subscription(OnRobotRGInput, "/onrobot/status", lambda _m: None, 10)

        self.reset_pub = self.create_publisher(String, "/sim/reset_scene", 10)
        self.est_cli = self.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        self.task_act = ActionClient(self, ExecuteTask, "/cobot2/execute_task")

    def _on_wrist(self, msg: Image):
        arr = _img_msg_to_rgb(msg, self.img_size_wh)
        if arr is not None:
            self.wrist_rgb = arr

    def _on_top(self, msg: Image):
        arr = _img_msg_to_rgb(msg, self.img_size_wh)
        if arr is not None:
            self.top_rgb = arr

    def _on_info(self, msg: CameraInfo):
        self.cam_info = msg

    def _on_arm_js(self, msg: JointState):
        by_name = dict(zip(msg.name, msg.position))
        if all(j in by_name for j in ARM_JOINTS):
            self.arm_q_rad = np.array([float(by_name[j]) for j in ARM_JOINTS], dtype=np.float32)

    def _on_rg2_js(self, msg: JointState):
        if "rg2_finger_joint" in msg.name:
            idx = msg.name.index("rg2_finger_joint")
            if idx < len(msg.position):
                self.rg2_q_rad = float(msg.position[idx])

    def _on_force(self, msg: Float64MultiArray):
        if len(msg.data) >= 3:
            self.rt_force = np.array([float(v) for v in msg.data[:3]], dtype=np.float32)

    def _on_obj(self, msg: String):
        try:
            self.object_poses = json.loads(msg.data)
        except Exception:
            pass

    def _on_obj_states(self, msg: String):
        try:
            self.object_states = json.loads(msg.data)
        except Exception:
            pass

    def _on_reset_done(self, msg: String):
        try:
            self.reset_ack = json.loads(msg.data)
        except Exception:
            self.reset_ack = {"ok": True}

    def wait_ready(self, timeout_s: float = 20.0, need_estimator: bool = True) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if (
                self.wrist_rgb is not None
                and self.top_rgb is not None
                and self.cam_info is not None
                and self.arm_q_rad is not None
                and self.object_poses
                and (need_estimator or bool(self.object_states))
            ):
                break
        est_ok = (not need_estimator) or self.est_cli.wait_for_service(timeout_sec=10.0)
        if not (est_ok and self.task_act.wait_for_server(timeout_sec=10.0)):
            return False
        cam_frame = self.cam_info.header.frame_id or "d435i_optical_frame" if self.cam_info else "d435i_optical_frame"
        deadline = time.monotonic() + 5.0
        while not self.tf_buffer.can_transform(cam_frame, "base_link", rclpy.time.Time()):
            if time.monotonic() >= deadline:
                return False
            rclpy.spin_once(self, timeout_sec=0.05)
        return True

    def reset_scene(self, payload: dict[str, Any], timeout_s: float = 15.0) -> bool:
        req_id = f"rst_{time.monotonic_ns()}"
        payload = dict(payload)
        payload["request_id"] = req_id
        self.reset_ack = None
        self.reset_pub.publish(String(data=json.dumps(payload)))
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.reset_ack is not None and self.reset_ack.get("request_id") == req_id:
                if "objects" in self.reset_ack:
                    self.object_poses = dict(self.reset_ack["objects"])
                if "object_states" in self.reset_ack:
                    self.object_states = dict(self.reset_ack["object_states"])
                # Flush a couple of camera frames after teleport so images match new pose
                t_flush = time.monotonic() + 0.35
                while time.monotonic() < t_flush:
                    rclpy.spin_once(self, timeout_sec=0.05)
                return bool(self.reset_ack.get("ok", True))
        return False

    def project_base_to_pixel(self, xyz_base_m: list[float]) -> Optional[tuple[float, float]]:
        if self.cam_info is None:
            return None
        cam_frame = self.cam_info.header.frame_id or "d435i_optical_frame"
        tf = self.tf_buffer.lookup_transform(cam_frame, "base_link", rclpy.time.Time())
        t, q = tf.transform.translation, tf.transform.rotation
        R = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
        p_cam = R @ np.array(xyz_base_m, dtype=np.float64) + np.array([t.x, t.y, t.z], dtype=np.float64)
        if p_cam[2] <= 0.05:
            return None
        fx, fy, cx, cy = self.cam_info.k[0], self.cam_info.k[4], self.cam_info.k[2], self.cam_info.k[5]
        return float(fx * p_cam[0] / p_cam[2] + cx), float(fy * p_cam[1] / p_cam[2] + cy)

    def current_state7(self) -> np.ndarray:
        assert self.arm_q_rad is not None
        return np.concatenate([self.arm_q_rad, np.array([self.rg2_q_rad], dtype=np.float32)])


def _sample_episode_spec(
    rng: random.Random,
    task_kind: str,
    target_obj: str,
    floor_z_m: float,
    randomize_dr: bool,
) -> tuple[dict[str, Any], str, str, list[float], Optional[list[float]]]:
    """Return `(reset_payload, ros_action, instruction, env_state[4], dest_pose_xyz_yaw)`."""
    reset_payload: dict[str, Any] = {}
    if randomize_dr:
        reset_payload["dome_intensity"] = round(rng.uniform(680.0, 1050.0), 1)
        reset_payload["key_intensity"] = round(rng.uniform(1100.0, 1850.0), 1)
        reset_payload["objects"] = {
            target_obj: {
                "dx_m": round(rng.uniform(-0.025, 0.025), 4),
                "dy_m": round(rng.uniform(-0.025, 0.025), 4),
                "dyaw_deg": round(rng.uniform(-25.0, 25.0), 2),
            }
        }
    else:
        reset_payload["objects"] = {}

    if task_kind == "pick_and_handover":
        ux = 0.48 + (rng.uniform(-0.03, 0.03) if randomize_dr else 0.0)
        uy = 0.00 + (rng.uniform(-0.08, 0.08) if randomize_dr else 0.0)
        uz = 0.34
        uyaw = math.atan2(uy, max(0.1, ux))
        env_state = [round(ux, 4), round(uy, 4), round(uz, 4), round(uyaw, 4)]
        instr = f"pick up the {target_obj} and hand it over to the user"
        return reset_payload, "HANDOVER", instr, env_state, [ux, uy, uz, math.degrees(uyaw)]

    if task_kind == "clear_obstacle":
        dx = 0.40 + (rng.uniform(-0.03, 0.03) if randomize_dr else 0.0)
        side = rng.choice([-1.0, 1.0]) if randomize_dr else -1.0
        dy = side * 0.19
        dz = floor_z_m + 0.055
        env_state = [round(dx, 4), round(dy, 4), round(dz, 4), 0.0]
        direction = "right" if side < 0 else "left"
        instr = f"move obstacle {target_obj} aside to the {direction}"
        return reset_payload, "PLACE_AT", instr, env_state, [dx, dy, dz, 0.0]

    # Default: pick_and_place with variable destination inside safe tabletop bounds
    gx = 0.42 + (rng.uniform(-0.05, 0.05) if randomize_dr else 0.0)
    gy = -0.18 + (rng.uniform(-0.05, 0.05) if randomize_dr else 0.0)
    gz = floor_z_m + 0.055
    gyaw = rng.uniform(-0.4, 0.4) if randomize_dr else 0.0
    env_state = [round(gx, 4), round(gy, 4), round(gz, 4), round(gyaw, 4)]
    instr = f"pick up the {target_obj} and place it at the target position"
    return reset_payload, "PLACE_AT", instr, env_state, [gx, gy, gz, math.degrees(gyaw)]


def _build_set_reset_payload(
    rng: random.Random,
    set_spec: dict[str, dict[str, Any]],
    all_object_names: list[str],
    floor_z_m: float,
    drawer_top_z_m: float,
    randomize_dr: bool,
) -> dict[str, Any]:
    """Place active set objects with generous spacing and park inactive ones behind the robot."""
    payload: dict[str, Any] = {}
    if randomize_dr:
        payload["dome_intensity"] = round(rng.uniform(680.0, 1050.0), 1)
        payload["key_intensity"] = round(rng.uniform(1100.0, 1850.0), 1)
    objs: dict[str, dict[str, Any]] = {}
    park_idx = 0
    for name in all_object_names:
        if name in set_spec:
            entry = set_spec[name]
            sup_name = str(entry.get("support", "table"))
            sup_z = drawer_top_z_m if sup_name == "drawer" else floor_z_m
            tx, ty = float(entry["xy_m"][0]), float(entry["xy_m"][1])
            dx = rng.uniform(-0.015, 0.015) if randomize_dr else 0.0
            dy = rng.uniform(-0.015, 0.015) if randomize_dr else 0.0
            dyaw = rng.uniform(-18.0, 18.0) if randomize_dr else 0.0
            h_m = (OBJECT_GEOM_SPECS[name].height_mm * 0.001) if name in OBJECT_GEOM_SPECS else 0.08
            objs[name] = {
                "pos_m": [round(tx + dx, 4), round(ty + dy, 4), round(sup_z + h_m * 0.5 + 0.002, 4)],
                "dyaw_deg": round(dyaw, 2),
            }
        else:
            h_m = (OBJECT_GEOM_SPECS[name].height_mm * 0.001) if name in OBJECT_GEOM_SPECS else 0.08
            objs[name] = {
                "pos_m": [1.85, round(-0.70 + 0.35 * park_idx, 3), round(-0.60 + h_m * 0.5 + 0.002, 4)],
                "dyaw_deg": 0.0,
            }
            park_idx += 1
    payload["objects"] = objs
    return payload


def _task_one_hot(task_kind: str) -> list[float]:
    return [
        1.0 if task_kind == "pick_and_place" else 0.0,
        1.0 if task_kind == "pick_and_handover" else 0.0,
        1.0 if task_kind == "clear_obstacle" else 0.0,
    ]


def _quat_world_z_tilt_deg(q1_xyzw: list[float], q2_xyzw: list[float]) -> float:
    from scipy.spatial.transform import Rotation
    z1 = Rotation.from_quat(q1_xyzw).as_matrix()[:, 2]
    z2 = Rotation.from_quat(q2_xyzw).as_matrix()[:, 2]
    return math.degrees(math.acos(float(np.clip(np.dot(z1, z2), -1.0, 1.0))))


def _check_non_target_disturbance(
    states_before: dict[str, dict[str, list[float]]],
    states_after: dict[str, dict[str, list[float]]],
    target_obj: str,
) -> tuple[float, float, str]:
    """Return `(max_disp_mm, max_tilt_deg, worst_name)` across active non-target objects."""
    max_d = 0.0
    max_t = 0.0
    worst = ""
    for name, sb in states_before.items():
        if name == target_obj:
            continue
        pb = sb.get("pos_m", [])
        if len(pb) < 3 or float(pb[0]) > 1.2:
            # Skip objects parked out of view behind the back wall (X=1.85 m)
            continue
        sa = states_after.get(name)
        if sa is None or len(sa.get("pos_m", [])) < 3:
            continue
        pa = sa["pos_m"]
        d_mm = math.dist(pb[:2], pa[:2]) * 1000.0
        qb, qa = sb.get("quat_xyzw"), sa.get("quat_xyzw")
        t_deg = _quat_world_z_tilt_deg(qb, qa) if (qb and qa and len(qb) == 4 and len(qa) == 4) else 0.0
        if d_mm > max_d:
            max_d = d_mm
            worst = name
        if t_deg > max_t:
            max_t = t_deg
            if not worst:
                worst = name
    return max_d, max_t, worst


def _save_audit_png(path: Path, rgb: Optional[np.ndarray]) -> None:
    if rgb is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=time.strftime("pbr_e2e_%Y%m%d_%H%M%S"))
    parser.add_argument("--episodes", type=int, default=3, help="Target number of successful episodes to save")
    parser.add_argument("--max-attempts", type=int, default=0, help="0 = 2 * episodes")
    parser.add_argument("--objects", default="mug,pudding_box,large_marker")
    parser.add_argument("--tasks", default="pick_and_place", help="Comma-separated: pick_and_place,pick_and_handover,clear_obstacle")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--img-width", type=int, default=320)
    parser.add_argument("--img-height", type=int, default=240)
    parser.add_argument("--grasp-source", choices=("expert_6dof", "perception"), default="expert_6dof")
    parser.add_argument("--grasp-style", choices=("auto", "top", "oblique", "side"), default="auto")
    parser.add_argument(
        "--cone-mode",
        choices=("off", "camera_cone", "world_z_cone", "hybrid"),
        default="off",
        help="Optional uniform solid-angle 6-DoF cone sampling + support/neighbor/IK/|j5| filters",
    )
    parser.add_argument("--cone-half-angle-deg", type=float, default=22.0)
    parser.add_argument("--cone-samples", type=int, default=32)
    parser.add_argument("--cone-min-j5-deg", type=float, default=8.0)
    parser.add_argument("--cone-surface-anchor", choices=("object_frame", "none"), default="object_frame")
    parser.add_argument("--cone-approach-min-m", type=float, default=0.115)
    parser.add_argument("--cone-approach-max-m", type=float, default=0.155)
    parser.add_argument("--scene-config", type=Path, default=None, help="Optional scene YAML defining object_sets & drawer_top_z_m")
    parser.add_argument("--rotate-sets", action="store_true", help="Rotate through object_sets from --scene-config")
    parser.add_argument("--max-tilt-deg", type=float, default=26.0, help="Max 6-DoF approach tilt for expert_6dof")
    parser.add_argument("--azimuth-jitter-deg", type=float, default=8.0, help="Azimuth jitter (deg) for side/oblique 6-DoF sampling")
    parser.add_argument("--env-state-mode", choices=("v1_goal4", "v2_task_goal_target10"), default="v2_task_goal_target10")
    parser.add_argument("--max-other-disp-mm", type=float, default=25.0, help="Reject episode if any non-target object shifts more than this (mm)")
    parser.add_argument("--max-other-tilt-deg", type=float, default=15.0, help="Reject episode if any non-target object tilts more than this (deg)")
    parser.add_argument("--force-tilt-deg", type=float, default=None, help="Pin exact tilt angle (deg) for verification")
    parser.add_argument("--min-disp-mm", type=float, default=80.0, help="Min XY displacement for tabletop placement tasks")
    parser.add_argument("--max-goal-xy-err-mm", type=float, default=90.0, help="Max XY error to destination_pose for tabletop placement tasks")
    parser.add_argument("--min-handover-lift-mm", type=float, default=50.0, help="Min vertical lift during handover task")
    parser.add_argument("--floor-z-m", type=float, default=0.099)
    parser.add_argument("--safety-max-force-n", type=float, default=30.0, help="Sim ceiling accounting for 4-bar pinch LIFT reaction transient")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize-dr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baseline-only", action="store_true", help="Record metrics only under runs/baseline_algorithm/")
    parser.add_argument("--out-root", type=Path, default=Path("runs/datasets/raw"))
    parser.add_argument("--audit-root", type=Path, default=Path("runs/dataset_audit"))
    args = parser.parse_args()

    objects = [s.strip() for s in args.objects.split(",") if s.strip()]
    tasks = [s.strip() for s in args.tasks.split(",") if s.strip()]
    max_attempts = args.max_attempts if args.max_attempts > 0 else max(args.episodes * 2, args.episodes + 2)
    img_size_wh = (int(args.img_width), int(args.img_height))
    dt = 1.0 / max(1.0, float(args.fps))

    scene_sets: dict[str, dict[str, Any]] = {}
    all_scene_objects: list[str] = []
    drawer_top_z_m = args.floor_z_m
    drop_top_z_m = args.floor_z_m
    if args.scene_config is not None and args.scene_config.is_file():
        scfg = yaml.safe_load(args.scene_config.read_text(encoding="utf-8")) or {}
        drawer_top_z_m = float(scfg.get("scene", {}).get("drawer_top_z_m", args.floor_z_m))
        drop_top_z_m = float(scfg.get("scene", {}).get("drop_top_z_m", drawer_top_z_m))
        scene_sets = dict(scfg.get("object_sets", {}) or {})
        all_scene_objects = [str(o["name"]) for o in scfg.get("objects", []) if "name" in o]
    set_names = list(scene_sets.keys())

    raw_dir = (Path("runs/baseline_algorithm") / args.run_id) if args.baseline_only else (args.out_root / args.run_id)
    audit_dir = args.audit_root / args.run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    kin = None
    if args.cone_mode != "off":
        urdf_path = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
        kin = M0609Kinematics(urdf_path, tcp_z_offset_m=0.21043, end_link="link_6")
    rclpy.init()
    node = DemoCollectorNode(img_size_wh)
    if not node.wait_ready(need_estimator=(args.grasp_source == "perception")):
        print("[ERROR] Stack not ready (topics/services/TF unavailable).", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    saved = 0
    attempts = 0
    ledger_path = raw_dir / "attempts.jsonl"
    csv_path = raw_dir / "summary.csv"
    csv_rows: list[dict[str, Any]] = []

    print(
        f"[START] run_id={args.run_id} source={args.grasp_source} target_episodes={args.episodes} max_attempts={max_attempts} "
        f"objects={objects} tasks={tasks} fps={args.fps} size={img_size_wh} dr={args.randomize_dr} max_tilt={args.max_tilt_deg}",
        flush=True,
    )

    while saved < args.episodes and attempts < max_attempts:
        active_set_name = ""
        support_z_m = args.floor_z_m
        style_hint = "top"
        if args.rotate_sets and set_names:
            active_set_name = set_names[attempts % len(set_names)]
            active_set = scene_sets[active_set_name]
            set_objs = list(active_set.keys())
            target_obj = set_objs[(attempts // len(set_names)) % len(set_objs)]
            entry = active_set[target_obj]
            support_z_m = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else args.floor_z_m
            style_hint = str(entry.get("style", "top"))
            # Decorrelate task from scene_set (prevents gcd(len(sets), len(tasks)) spurious coupling)
            task_kind = tasks[(attempts + attempts // len(set_names)) % len(tasks)]
        else:
            target_obj = objects[attempts % len(objects)]
            task_kind = tasks[attempts % len(tasks)]
        eff_style = style_hint if args.grasp_style == "auto" else args.grasp_style
        attempts += 1
        reset_payload, ros_action, instruction, env_state, dest_xyz_yaw = _sample_episode_spec(
            rng, task_kind, target_obj, args.floor_z_m, args.randomize_dr
        )
        if active_set_name:
            reset_payload = _build_set_reset_payload(
                rng,
                scene_sets[active_set_name],
                all_scene_objects or list(node.object_poses.keys()),
                args.floor_z_m,
                drawer_top_z_m,
                args.randomize_dr,
            )
        # Compute IK-verified, spatially separated destinations per task & support height.
        if active_set_name and target_obj in OBJECT_GEOM_SPECS:
            spec_o = OBJECT_GEOM_SPECS[target_obj]
            on_drawer = (support_z_m > args.floor_z_m + 0.05)
            if task_kind == "pick_and_handover":
                ux = 0.46 + (rng.uniform(-0.02, 0.02) if args.randomize_dr else 0.0)
                uy = -0.04 + (rng.uniform(-0.05, 0.05) if args.randomize_dr else 0.0)
                uz = 0.44
                uyaw_deg = math.degrees(math.atan2(uy, max(0.15, ux)))
                dest_xyz_yaw = [ux, uy, uz, uyaw_deg]
                env_state = [round(ux, 4), round(uy, 4), round(uz, 4), round(math.radians(uyaw_deg), 4)]
            elif task_kind == "clear_obstacle":
                if on_drawer and eff_style in ("side", "oblique"):
                    tx = 0.44 + (rng.uniform(-0.02, 0.02) if args.randomize_dr else 0.0)
                    ty = -0.29 + (rng.uniform(-0.02, 0.02) if args.randomize_dr else 0.0)
                    tz = drop_top_z_m + max(0.032, spec_o.side_grasp_z_mm * 0.001) + 0.012
                    yaw_deg = 0.0
                else:
                    tx = 0.27 + (rng.uniform(-0.02, 0.02) if args.randomize_dr else 0.0)
                    ty = -0.12 + (rng.uniform(-0.02, 0.02) if args.randomize_dr else 0.0)
                    tz = args.floor_z_m + spec_o.grasp_z_above_floor_mm * 0.001 + 0.012
                    yaw_deg = rng.uniform(-20.0, 20.0) if args.randomize_dr else 0.0
                dest_xyz_yaw = [tx, ty, tz, yaw_deg]
                env_state = [round(tx, 4), round(ty, 4), round(tz, 4), round(math.radians(yaw_deg), 4)]
            elif ros_action == "PLACE_AT":
                if on_drawer and eff_style in ("side", "oblique"):
                    tx = 0.53 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
                    ty = -0.20 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
                    tz = drop_top_z_m + max(0.032, spec_o.side_grasp_z_mm * 0.001) + 0.012
                    yaw_deg = 0.0
                else:
                    tx = 0.27 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
                    ty = -0.22 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
                    tz = args.floor_z_m + spec_o.grasp_z_above_floor_mm * 0.001 + 0.012
                    yaw_deg = rng.uniform(-20.0, 20.0) if args.randomize_dr else 0.0
                dest_xyz_yaw = [tx, ty, tz, yaw_deg]
                env_state = [round(tx, 4), round(ty, 4), round(tz, 4), round(math.radians(yaw_deg), 4)]

        # 1) Fast PhysX reset
        if not node.reset_scene(reset_payload):
            print(f"[ATTEMPT {attempts}] RESET_TIMEOUT", flush=True)
            continue

        obj_before = dict(node.object_poses)
        states_before = {k: {"pos_m": list(v["pos_m"]), "quat_xyzw": list(v["quat_xyzw"])} for k, v in node.object_states.items()}
        if target_obj not in obj_before:
            print(f"[ATTEMPT {attempts}] SKIP missing object '{target_obj}'", flush=True)
            continue
        if args.env_state_mode == "v2_task_goal_target10":
            tb = obj_before[target_obj]
            env_state = _task_one_hot(task_kind) + list(env_state[:4]) + [
                round(float(tb[0]), 4),
                round(float(tb[1]), 4),
                round(float(tb[2]), 4),
            ]

        # 2) Compute GraspTarget (either privileged 6-DoF sim expert OR GT-free 4-DoF perception baseline)
        tilt_deg = 0.0
        if args.grasp_source == "expert_6dof":
            st_obj = node.object_states.get(target_obj)
            if st_obj is None or target_obj not in OBJECT_GEOM_SPECS:
                rec = {"attempt": attempts, "object": target_obj, "task": task_kind, "ok": False, "error": "NO_OBJ_STATE"}
                csv_rows.append(rec)
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[ATTEMPT {attempts}] {target_obj}/{task_kind} NO_OBJ_STATE", flush=True)
                continue
            if args.cone_mode != "off":
                cam_pos_m = None
                try:
                    cf = node.cam_info.header.frame_id if node.cam_info else "d435i_optical_frame"
                    if node.tf_buffer.can_transform("base_link", cf, rclpy.time.Time()):
                        t_c = node.tf_buffer.lookup_transform("base_link", cf, rclpy.time.Time()).transform.translation
                        cam_pos_m = (float(t_c.x), float(t_c.y), float(t_c.z))
                except Exception:
                    cam_pos_m = None
                neighbors = []
                for oname, ost in states_before.items():
                    if oname == target_obj:
                        continue
                    op = ost["pos_m"]
                    if op[0] > 1.2 or op[0] < 0.0:  # ignore parked staging objects (X=1.85 m)
                        continue
                    orad = 0.045
                    if oname in OBJECT_GEOM_SPECS:
                        ospec = OBJECT_GEOM_SPECS[oname]
                        orad = max(0.03, 0.5 * max(ospec.width_mm, ospec.side_width_mm) * 0.001)
                    neighbors.append((np.asarray(op, dtype=np.float64), orad))
                cone_cfg = ConeSampleConfig(
                    mode=args.cone_mode,
                    half_angle_deg=float(args.cone_half_angle_deg),
                    num_samples=int(args.cone_samples),
                    surface_anchor_mode=str(args.cone_surface_anchor),
                    min_j5_deg=float(args.cone_min_j5_deg),
                    approach_distance_range_m=(float(args.cone_approach_min_m), float(args.cone_approach_max_m)),
                )
                cand, rej, n_ok = pick_cone_6dof_grasp(
                    target_obj,
                    tuple(st_obj["pos_m"]),
                    tuple(st_obj["quat_xyzw"]),
                    cam_pos_m=cam_pos_m,
                    neighbor_obstacles=neighbors,
                    kin=kin,
                    q_seed_rad=node.arm_q_rad,
                    floor_z_m=args.floor_z_m,
                    support_z_m=support_z_m,
                    cfg=cone_cfg,
                    rng=rng,
                )
                if cand is None:
                    rec = {"attempt": attempts, "object": target_obj, "task": task_kind, "ok": False, "error": "NO_VALID_CONE_CAND", "rejects": rej}
                    csv_rows.append(rec)
                    with ledger_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[ATTEMPT {attempts}] {target_obj}/{task_kind} NO_VALID_CONE_CAND rejects={rej}", flush=True)
                    continue
                eff_style = f"cone_{cand.style}"
                print(
                    f"[CONE] {target_obj} ok={n_ok}/{args.cone_samples} picked={cand.style} "
                    f"tilt={cand.tilt_deg:.1f}deg score={cand.score:.1f} rejects={rej}",
                    flush=True,
                )
            else:
                cand = sample_6dof_grasp(
                    target_obj,
                    tuple(st_obj["pos_m"]),
                    tuple(st_obj["quat_xyzw"]),
                    floor_z_m=args.floor_z_m,
                    support_z_m=support_z_m,
                    style=eff_style,
                    max_tilt_deg=args.max_tilt_deg,
                    force_tilt_deg=args.force_tilt_deg,
                    azimuth_jitter_deg=args.azimuth_jitter_deg,
                    rng=rng,
                )
            tilt_deg = cand.tilt_deg
            target = GraspTarget()
            target.header.frame_id = "base_link"
            target.grasp_ok = True
            target.name = cand.label
            target.source = f"sim_expert_6dof_{cand.style}"
            target.grasp_pose.header.frame_id = "base_link"
            target.grasp_pose.pose.position.x = cand.pos_base_m[0]
            target.grasp_pose.pose.position.y = cand.pos_base_m[1]
            target.grasp_pose.pose.position.z = cand.pos_base_m[2]
            target.grasp_pose.pose.orientation.x = cand.quat_xyzw[0]
            target.grasp_pose.pose.orientation.y = cand.quat_xyzw[1]
            target.grasp_pose.pose.orientation.z = cand.quat_xyzw[2]
            target.grasp_pose.pose.orientation.w = cand.quat_xyzw[3]
            target.approach_distance_m = cand.approach_distance_m
            target.width_m = cand.width_m
            target.height_m = cand.height_m
            target.clearance_width_m = 0.0
            target.side_obstacle_m = 0.0
            target.has_grasp_z_override = True
            target.grasp_z_override_m = cand.grasp_z_m
            target.score = cand.score
            print(
                f"[EXPERT 6DOF] set={active_set_name or 'default'} {target_obj} style={cand.style} tilt={tilt_deg:.1f}deg "
                f"sup_z={support_z_m:.3f}m pos={tuple(round(v, 3) for v in cand.pos_base_m)} "
                f"gz={cand.grasp_z_m:.3f}m w={cand.width_m*1000:.1f}mm",
                flush=True,
            )
        else:
            click_xyz = list(obj_before[target_obj])
            uv = node.project_base_to_pixel(click_xyz)
            if uv is None or not (0 <= uv[0] < node.cam_info.width and 0 <= uv[1] < node.cam_info.height):
                rec = {"attempt": attempts, "object": target_obj, "task": task_kind, "ok": False, "error": "OUT_OF_VIEW", "uv": uv}
                csv_rows.append(rec)
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[ATTEMPT {attempts}] {target_obj}/{task_kind} OUT_OF_VIEW uv={uv}", flush=True)
                continue

            est_req = EstimateGrasp.Request()
            est_req.mode = "click"
            est_req.role = "primary"
            est_req.label = target_obj
            est_req.u = int(round(uv[0]))
            est_req.v = int(round(uv[1]))
            efut = node.est_cli.call_async(est_req)
            while not efut.done():
                rclpy.spin_once(node, timeout_sec=0.05)
            eres = efut.result()
            target = eres.target
            if not eres.success or not target.grasp_ok:
                rec = {"attempt": attempts, "object": target_obj, "task": task_kind, "ok": False, "error": "ESTIMATE_FAIL", "msg": eres.message}
                csv_rows.append(rec)
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[ATTEMPT {attempts}] {target_obj}/{task_kind} ESTIMATE_FAIL: {eres.message}", flush=True)
                continue

        # 3) Execute task and record 10 Hz synchronized frames
        goal_msg = ExecuteTask.Goal()
        goal_msg.goal.task_id = f"{args.run_id}_ep{attempts:04d}"
        goal_msg.goal.action = ros_action
        goal_msg.goal.release_mode = "immediate"
        goal_msg.goal.grip_depth_m = float(DEFAULT_GRIP_DEPTH_M.get(target_obj, 0.015))
        if args.safety_max_force_n > 0.0:
            goal_msg.goal.safety_max_force_n = float(args.safety_max_force_n)
        goal_msg.goal.enable_closed_loop_refine = False
        goal_msg.goal.target = target
        if dest_xyz_yaw is not None:
            goal_msg.goal.destination_zone = ""
            goal_msg.goal.has_destination_pose = True
            gp = goal_msg.goal.destination_pose
            gp.header.frame_id = "base_link"
            gp.pose.position.x = float(dest_xyz_yaw[0])
            gp.pose.position.y = float(dest_xyz_yaw[1])
            gp.pose.position.z = float(dest_xyz_yaw[2])
            if (
                (eff_style in ("side", "oblique") or (eff_style.startswith("cone_") and tilt_deg >= 38.0))
                and ros_action in ("PLACE_AT", "HANDOVER")
            ):
                if eff_style == "side":
                    dest_tilt = 88.0
                elif eff_style == "oblique":
                    dest_tilt = 52.0
                else:
                    dest_tilt = max(40.0, min(88.0, float(tilt_deg)))
                qx, qy, qz, qw = upright_side_dest_quat_xyzw((dest_xyz_yaw[0], dest_xyz_yaw[1]), tilt_deg=dest_tilt)
            else:
                ry_deg = 135.0 if ros_action == "HANDOVER" else 180.0
                qx, qy, qz, qw = _zyz_deg_to_quat_xyzw(0.0, ry_deg, float(dest_xyz_yaw[3]))
            gp.pose.orientation.x = qx
            gp.pose.orientation.y = qy
            gp.pose.orientation.z = qz
            gp.pose.orientation.w = qw
        elif ros_action == "HANDOVER":
            goal_msg.goal.destination_zone = "user_handover"

        phase_snaps: dict[str, np.ndarray] = {}

        def _on_fb(fb_msg):
            ph = str(getattr(fb_msg.feedback, "phase", "") or "").upper()
            if ph in ("DESCEND", "GRASP", "LIFT", "TRANSPORT") and ph not in phase_snaps and node.top_rgb is not None:
                phase_snaps[ph] = node.top_rgb.copy()

        sfut = node.task_act.send_goal_async(goal_msg, feedback_callback=_on_fb)
        while not sfut.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        gh = sfut.result()
        if not gh.accepted:
            print(f"[ATTEMPT {attempts}] GOAL_REJECTED", flush=True)
            continue

        rfut = gh.get_result_async()
        t_start = time.monotonic()
        next_sample = t_start
        wrist_frames: list[np.ndarray] = []
        top_frames: list[np.ndarray] = []
        states: list[np.ndarray] = []
        forces: list[np.ndarray] = []
        stamps: list[float] = []
        peak_force = 0.0
        max_obj_z_m = float(obj_before[target_obj][2])

        while not rfut.done() and (time.monotonic() - t_start) < 105.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            cur_p = node.object_poses.get(target_obj)
            if cur_p is not None and len(cur_p) >= 3 and float(cur_p[2]) > max_obj_z_m:
                max_obj_z_m = float(cur_p[2])
            now = time.monotonic()
            if now >= next_sample and node.wrist_rgb is not None and node.top_rgb is not None and node.arm_q_rad is not None:
                wrist_frames.append(node.wrist_rgb.copy())
                top_frames.append(node.top_rgb.copy())
                states.append(node.current_state7())
                forces.append(node.rt_force.copy())
                stamps.append(float(now - t_start))
                fn = float(np.linalg.norm(node.rt_force))
                if fn > peak_force:
                    peak_force = fn
                next_sample += dt

        elapsed = time.monotonic() - t_start
        if not rfut.done():
            # Cancel active goal before advancing so subsequent attempts are not GOAL_REJECTED
            try:
                cfut = gh.cancel_goal_async()
                t_c = time.monotonic() + 5.0
                while not cfut.done() and time.monotonic() < t_c:
                    rclpy.spin_once(node, timeout_sec=0.05)
                t_w = time.monotonic() + 5.0
                while not rfut.done() and time.monotonic() < t_w:
                    rclpy.spin_once(node, timeout_sec=0.05)
            except Exception:
                pass
            rec = {"attempt": attempts, "object": target_obj, "task": task_kind, "ok": False, "error": "TIMEOUT", "elapsed_s": round(elapsed, 2)}
            csv_rows.append(rec)
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[ATTEMPT {attempts}] TIMEOUT", flush=True)
            continue

        res = rfut.result().result
        # Flush 0.4 s for settled object pose
        t_flush = time.monotonic() + 0.4
        while time.monotonic() < t_flush:
            rclpy.spin_once(node, timeout_sec=0.04)
        obj_after = dict(node.object_poses)
        states_after = {k: {"pos_m": list(v["pos_m"]), "quat_xyzw": list(v["quat_xyzw"])} for k, v in node.object_states.items()}
        max_other_disp_mm, max_other_tilt_deg, worst_other = _check_non_target_disturbance(states_before, states_after, target_obj)
        other_collided = (max_other_disp_mm > float(args.max_other_disp_mm)) or (max_other_tilt_deg > float(args.max_other_tilt_deg))
        p_b = obj_before[target_obj]
        p_a = obj_after.get(target_obj, p_b)
        disp_mm = math.dist(p_b[:2], p_a[:2]) * 1000.0
        lift_dz_mm = (max_obj_z_m - float(p_b[2])) * 1000.0
        goal_xy_err_mm = (
            math.dist(p_a[:2], dest_xyz_yaw[:2]) * 1000.0
            if (dest_xyz_yaw is not None and task_kind in ("pick_and_place", "clear_obstacle"))
            else -1.0
        )
        if task_kind in ("pick_and_place", "clear_obstacle"):
            geom_ok = (disp_mm >= float(args.min_disp_mm)) and (
                goal_xy_err_mm < 0.0 or goal_xy_err_mm <= float(args.max_goal_xy_err_mm)
            )
            geom_err = "GOAL_MISS" if not geom_ok else ""
        else:
            geom_ok = (lift_dz_mm >= float(args.min_handover_lift_mm)) or (disp_mm >= float(args.min_disp_mm))
            geom_err = "NO_LIFT" if not geom_ok else ""
        if geom_ok and other_collided:
            geom_ok = False
            geom_err = f"COLLISION_OTHER({worst_other})"
        ep_ok = (res.status == "SUCCEEDED") and geom_ok and (len(states) >= 10)

        rec = {
            "attempt": attempts,
            "episode_saved": saved if ep_ok else -1,
            "scene_set": active_set_name,
            "grasp_source": args.grasp_source,
            "grasp_style": eff_style,
            "tilt_deg": tilt_deg,
            "object": target_obj,
            "task": task_kind,
            "instruction": instruction,
            "ok": ep_ok,
            "status": res.status,
            "error": res.error_code if res.status != "SUCCEEDED" else geom_err,
            "frames": len(states),
            "elapsed_s": round(elapsed, 2),
            "peak_force_n": round(peak_force, 2),
            "xy_disp_mm": round(disp_mm, 1),
            "lift_dz_mm": round(lift_dz_mm, 1),
            "goal_xy_err_mm": round(goal_xy_err_mm, 1) if goal_xy_err_mm >= 0.0 else None,
            "max_other_disp_mm": round(max_other_disp_mm, 1),
            "max_other_tilt_deg": round(max_other_tilt_deg, 1),
            "worst_other": worst_other,
            "env_state": env_state,
        }
        csv_rows.append(rec)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        gerr_s = f"{goal_xy_err_mm:.1f}mm" if goal_xy_err_mm >= 0.0 else "n/a"
        print(
            f"[ATTEMPT {attempts}] {'SAVE' if ep_ok else 'DROP'} {target_obj}/{task_kind} "
            f"tilt={tilt_deg:.1f}deg status={res.status} err={rec['error']} disp={disp_mm:.1f}mm "
            f"lift={lift_dz_mm:.1f}mm goal_err={gerr_s} peakF={peak_force:.1f}N frames={len(states)} t={elapsed:.1f}s",
            flush=True,
        )

        # Save per-attempt phase snapshots for direct visual inspection (even on DROP)
        snap_dir = audit_dir / (f"ep_{saved:04d}" if (ep_ok and not args.baseline_only) else f"drop_att{attempts:04d}_{target_obj}")
        for ph_name, img in phase_snaps.items():
            _save_audit_png(snap_dir / f"phase_{ph_name.lower()}_top.png", img)

        if ep_ok and not args.baseline_only:
            ep_tag = f"ep_{saved:04d}"
            state_arr = np.stack(states, axis=0).astype(np.float32)
            # Action[t] = next-step joint command state[t+1] (last frame repeats final state)
            action_arr = np.vstack([state_arr[1:], state_arr[-1:]]).astype(np.float32)
            env_arr = np.tile(np.asarray(env_state, dtype=np.float32), (len(states), 1))
            np.savez_compressed(
                raw_dir / f"{ep_tag}.npz",
                wrist_rgb=np.stack(wrist_frames, axis=0),
                top_rgb=np.stack(top_frames, axis=0),
                state=state_arr,
                action=action_arr,
                env_state=env_arr,
                ext_force=np.stack(forces, axis=0).astype(np.float32),
                timestamp=np.asarray(stamps, dtype=np.float32),
                task=np.asarray(instruction),
            )
            # Save individual full-res audit frames (never grid-merged)
            ep_audit = audit_dir / ep_tag
            mid_i = len(wrist_frames) // 2
            _save_audit_png(ep_audit / "start_wrist.png", wrist_frames[0])
            _save_audit_png(ep_audit / "start_top.png", top_frames[0])
            _save_audit_png(ep_audit / "mid_wrist.png", wrist_frames[mid_i])
            _save_audit_png(ep_audit / "mid_top.png", top_frames[mid_i])
            _save_audit_png(ep_audit / "end_top.png", top_frames[-1])
            saved += 1
        elif ep_ok and args.baseline_only:
            saved += 1
        elif top_frames:
            _save_audit_png(snap_dir / "end_top.png", top_frames[-1])

    if csv_rows:
        keys = sorted({k for r in csv_rows for k in r.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)

    manifest = {
        "run_id": args.run_id,
        "grasp_source": args.grasp_source,
        "fps": args.fps,
        "img_size_wh": list(img_size_wh),
        "state_names": [*ARM_JOINTS, "rg2_finger_joint"],
        "env_state_names": (
            ["t_pick_place", "t_handover", "t_clear", "goal_x_m", "goal_y_m", "goal_z_m", "goal_yaw_rad", "target_x_m", "target_y_m", "target_z_m"]
            if args.env_state_mode == "v2_task_goal_target10"
            else ["goal_x_m", "goal_y_m", "goal_z_m", "goal_yaw_rad"]
        ),
        "saved_episodes": saved,
        "total_attempts": attempts,
        "success_rate": round(saved / max(1, attempts), 4),
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[DONE]", json.dumps(manifest), flush=True)

    node.destroy_node()
    rclpy.shutdown()
    return 0 if saved > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
