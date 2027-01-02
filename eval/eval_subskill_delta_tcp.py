#!/usr/bin/env python3
"""Closed-loop Isaac Sim evaluator for `DESCEND→GRASP→LIFT` `delta_tcp` sub-skill policies.

Flow per episode:
  1) Reset scene (`assistive_room_drawer.yaml`), pick a valid 6-DoF cone candidate (`hybrid`, `22°`).
  2) Smoothly position the robot at `pre_grasp` via IK (`lookout → pre_grasp`, open RG2).
  3) Hand over control at 10 Hz to `eval/act_policy_http_server.py`, decoding `ΔTCP 6D + rg2`
     through the shared `DeltaTcpSafetyWrapper` (step/workspace clamps + adaptive DLS IK).
  4) Save individual full-res PNGs, animated wrist+overview GIFs, `trajectory.csv`, and `summary.json`.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Optional
import urllib.request

import cv2
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from tf2_ros import Buffer, TransformListener
import yaml

from data_gen.action_space import rotmat_to_zyz_rad
from data_gen.cgn_6dof_teacher import CgnFilterConfig, select_cgn_clean_plan
from data_gen.clean_6dof_teacher import (
    CleanTeacherConfig,
    optical_cam_up_z,
    pick_clean_6dof_plan,
    rg2_tip_below_tcp_m,
    rg2_width_to_q_rad,
)
from data_gen.delta_tcp_safety import DeltaTcpSafetyWrapper, ServoSafetyConfig
from data_gen.grasp_expert_6dof import OBJECT_GEOM_SPECS
from data_gen.target_vec import TargetNoiseConfig, compute_target_vec7, quat_xyzw_to_approach_axis
from sim.kinematics import M0609Kinematics

ARM_JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
RG2_JOINT_MULTIPLIERS: dict[str, float] = {
    "rg2_finger_joint": 1.0,
    "rg2_right_outer_knuckle_joint": -1.0,
    "rg2_left_inner_knuckle_joint": -1.0,
    "rg2_right_inner_knuckle_joint": -1.0,
    "rg2_left_inner_finger_joint": 1.0,
    "rg2_right_inner_finger_joint": 1.0,
}


def _http_json(url: str, payload: Optional[dict[str, Any]] = None, timeout_s: float = 10.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _encode_rgb_b64(rgb: np.ndarray) -> dict[str, Any]:
    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "data_b64": base64.b64encode(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).decode("ascii"),
    }


def _img_msg_to_rgb(msg: Image, size_wh: tuple[int, int]) -> Optional[np.ndarray]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    if msg.encoding == "rgb8":
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    elif msg.encoding == "bgr8":
        rgb = cv2.cvtColor(np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3), cv2.COLOR_BGR2RGB)
    else:
        return None
    tw, th = size_wh
    if rgb.shape[1] != tw or rgb.shape[0] != th:
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb.copy()


def _build_set_reset_payload(
    set_spec: dict[str, dict[str, Any]],
    all_object_names: list[str],
    floor_z_m: float,
    drawer_top_z_m: float,
) -> dict[str, Any]:
    objs: dict[str, dict[str, Any]] = {}
    park_idx = 0
    for name in all_object_names:
        if name in set_spec:
            entry = set_spec[name]
            sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
            tx, ty = float(entry["xy_m"][0]), float(entry["xy_m"][1])
            h_m = (OBJECT_GEOM_SPECS[name].height_mm * 0.001) if name in OBJECT_GEOM_SPECS else 0.08
            objs[name] = {
                "pos_m": [round(tx, 4), round(ty, 4), round(sup_z + h_m * 0.5 + 0.002, 4)],
                "dyaw_deg": 0.0,
            }
        else:
            h_m = (OBJECT_GEOM_SPECS[name].height_mm * 0.001) if name in OBJECT_GEOM_SPECS else 0.08
            # 2-column grid behind room_back_wall (X=1.35) inside room_floor ([-2.0, +2.0])
            col = park_idx % 2
            row = park_idx // 2
            objs[name] = {
                "pos_m": [round(1.56 + 0.28 * col, 3), round(-1.20 + 0.36 * row, 3), round(-0.60 + h_m * 0.5 + 0.002, 4)],
                "dyaw_deg": 0.0,
            }
            park_idx += 1
    return {"objects": objs}


class SubskillEvalNode(Node):
    def __init__(self, wrist_wh: tuple[int, int], top_wh: tuple[int, int]):
        super().__init__("subskill_delta_tcp_eval")
        self.wrist_wh = wrist_wh
        self.top_wh = top_wh
        self.wrist_rgb: Optional[np.ndarray] = None
        self.wrist_rgb_full: Optional[np.ndarray] = None
        self.wrist_depth_m: Optional[np.ndarray] = None
        self.cam_intrinsics: Optional[tuple[float, float, float, float]] = None
        self.cam_frame_id: str = ""
        self.top_rgb: Optional[np.ndarray] = None
        self.arm_q_rad: Optional[np.ndarray] = None
        self.rg2_q_rad: float = 0.0
        self.rt_force: np.ndarray = np.zeros(3, dtype=np.float32)
        self.object_poses: dict[str, list[float]] = {}
        self.object_states: dict[str, dict[str, list[float]]] = {}
        self.reset_ack: Optional[dict[str, Any]] = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_cam_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/overview/image_raw", self._on_top, qos_profile_sensor_data)
        self.create_subscription(JointState, "/dsr01/joint_states", self._on_arm_js, 10)
        self.create_subscription(JointState, "/sim/rg2/joint_states", self._on_rg2_js, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_obj, 10)
        self.create_subscription(String, "/sim/debug/object_states", self._on_obj_states, 10)
        self.create_subscription(String, "/sim/reset_done", self._on_reset_done, 10)

        self.arm_cmd_pub = self.create_publisher(JointState, "/sim/robot/joint_cmd", 10)
        self.rg2_pubs = {jn: self.create_publisher(Float64, f"/sim/rg2/{jn}/cmd_pos", 10) for jn in RG2_JOINT_MULTIPLIERS}
        self.reset_pub = self.create_publisher(String, "/sim/reset_scene", 10)

    def _on_wrist(self, msg: Image) -> None:
        if msg.data and msg.width > 0 and msg.height > 0:
            if msg.encoding == "rgb8":
                full = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
            elif msg.encoding == "bgr8":
                full = cv2.cvtColor(np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3), cv2.COLOR_BGR2RGB)
            else:
                full = None
            if full is not None:
                self.wrist_rgb_full = full
                tw, th = self.wrist_wh
                self.wrist_rgb = cv2.resize(full, (tw, th), interpolation=cv2.INTER_AREA) if (full.shape[1] != tw or full.shape[0] != th) else full

    def _on_depth(self, msg: Image) -> None:
        if not msg.data or msg.width == 0 or msg.height == 0:
            return
        enc = msg.encoding.lower()
        if enc == "32fc1":
            self.wrist_depth_m = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        elif enc in ("16uc1", "mono16"):
            self.wrist_depth_m = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 1e-3

    def _on_cam_info(self, msg: CameraInfo) -> None:
        if msg.k[0] > 1e-6 and msg.k[4] > 1e-6:
            self.cam_intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
            self.cam_frame_id = str(msg.header.frame_id or "").strip("/")

    def lookup_T_base_cam(self) -> Optional[np.ndarray]:
        src = self.cam_frame_id or "d435i_optical_frame"
        for tgt in ("base_link", "world"):
            for s in (src, "d435i_optical_frame", "camera_color_optical_frame"):
                try:
                    tf = self.tf_buffer.lookup_transform(tgt, s, rclpy.time.Time())
                    t = tf.transform.translation
                    q = tf.transform.rotation
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                    T[:3, 3] = [t.x, t.y, t.z]
                    return T
                except Exception:
                    continue
        return None

    def _on_top(self, msg: Image) -> None:
        arr = _img_msg_to_rgb(msg, self.top_wh)
        if arr is not None:
            self.top_rgb = arr

    def _on_arm_js(self, msg: JointState) -> None:
        by_name = dict(zip(msg.name, msg.position))
        if all(j in by_name for j in ARM_JOINTS):
            self.arm_q_rad = np.array([float(by_name[j]) for j in ARM_JOINTS], dtype=np.float32)

    def _on_rg2_js(self, msg: JointState) -> None:
        if "rg2_finger_joint" in msg.name:
            idx = msg.name.index("rg2_finger_joint")
            if idx < len(msg.position):
                self.rg2_q_rad = float(msg.position[idx])

    def _on_force(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 3:
            self.rt_force = np.array([float(v) for v in msg.data[:3]], dtype=np.float32)

    def _on_obj(self, msg: String) -> None:
        try:
            self.object_poses = json.loads(msg.data)
        except Exception:
            pass

    def _on_obj_states(self, msg: String) -> None:
        try:
            self.object_states = json.loads(msg.data)
        except Exception:
            pass

    def _on_reset_done(self, msg: String) -> None:
        try:
            self.reset_ack = json.loads(msg.data)
        except Exception:
            self.reset_ack = {"ok": True}

    def publish_cmd(self, q_rad: np.ndarray, rg2_rad: float) -> None:
        js = JointState()
        js.name = list(ARM_JOINTS)
        js.position = [float(v) for v in q_rad]
        self.arm_cmd_pub.publish(js)
        for jn, mult in RG2_JOINT_MULTIPLIERS.items():
            self.rg2_pubs[jn].publish(Float64(data=float(rg2_rad * mult)))

    def wait_ready(self, timeout_s: float = 25.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if (
                self.wrist_rgb is not None
                and self.top_rgb is not None
                and self.arm_q_rad is not None
                and self.object_states
            ):
                return True
        return False

    def reset_scene(self, payload: dict[str, Any], timeout_s: float = 15.0) -> bool:
        req_id = f"eval_{time.monotonic_ns()}"
        p = dict(payload)
        p["request_id"] = req_id
        self.reset_ack = None
        self.reset_pub.publish(String(data=json.dumps(p)))
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.reset_ack is not None and self.reset_ack.get("request_id") == req_id:
                if "objects" in self.reset_ack:
                    self.object_poses = dict(self.reset_ack["objects"])
                if "object_states" in self.reset_ack:
                    self.object_states = dict(self.reset_ack["object_states"])
                t_f = time.monotonic() + 0.5
                while time.monotonic() < t_f:
                    rclpy.spin_once(self, timeout_sec=0.05)
                return bool(self.reset_ack.get("ok", True))
        return False

    def move_j_smooth(self, q_goal: np.ndarray, rg2_rad: float, duration_s: float = 2.4, hz: float = 25.0) -> None:
        assert self.arm_q_rad is not None
        q_start = self.arm_q_rad.astype(np.float64).copy()
        q_end = np.asarray(q_goal, dtype=np.float64)
        n = max(1, int(round(duration_s * hz)))
        dt = 1.0 / hz
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n)
            q_k = (1.0 - s) * q_start + s * q_end
            self.publish_cmd(q_k, rg2_rad)
            t_end = time.monotonic() + dt
            while time.monotonic() < t_end:
                rclpy.spin_once(self, timeout_sec=0.01)
        # Hold briefly to settle physics
        t_h = time.monotonic() + 0.6
        while time.monotonic() < t_h:
            self.publish_cmd(q_end, rg2_rad)
            rclpy.spin_once(self, timeout_sec=0.02)


def _rg2_width_to_q_rad(width_mm: float) -> float:
    """Approximate open angle matching RG2 URDF geometry (~100 mm -> -0.5585 rad, ~0 mm -> 0.85 rad)."""
    w = max(0.0, min(100.0, float(width_mm)))
    # Linear fit between calibrated open (100.2 mm -> -0.5585) and close (1.2 mm -> 0.8497)
    frac = (w - 1.2) / (100.2 - 1.2)
    return float(0.8497 + frac * (-0.5585 - 0.8497))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-url", default="http://127.0.0.1:18765")
    parser.add_argument("--cgn-url", default="", help="Optional SAM2+Contact-GraspNet HTTP server URL (replaces GT cone planner)")
    parser.add_argument("--scene-config", type=Path, default=Path("configs/scenes/assistive_room_drawer.yaml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", default="kitchen_breakfast:banana,pantry_shelf:cracker_box,desk_mixed:tomato_soup_can,desk_mixed:mug")
    parser.add_argument("--max-steps", type=int, default=260)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--safety-max-force-n", type=float, default=55.0)
    parser.add_argument("--max-rg2-squeeze-rad", type=float, default=0.18, help="Cap rg2_cmd <= rg2_actual + cap (models real RG2 force-limited grip; <=0 disables)")
    parser.add_argument("--min-surface-clearance-m", type=float, default=0.014, help="Min TCP Z above support surface (models zones_real min_z_mm; <=0 disables)")
    parser.add_argument("--pregrasp-max-contact-n", type=float, default=5.0, help="Resample pre_grasp plan if t=0 contact force exceeds this threshold")
    parser.add_argument("--bias-pos-m", type=float, default=0.008)
    parser.add_argument("--bias-rot-deg", type=float, default=4.0)
    parser.add_argument(
        "--servo-ref",
        choices=("q_actual", "q_cmd"),
        default="q_cmd",
        help="Reference state for ΔTCP integration: q_cmd compensates 170ms lag, q_actual matches raw feedback",
    )
    parser.add_argument(
        "--action-frame",
        choices=("base", "tcp_local"),
        default="base",
        help="Frame of policy ΔTCP outputs: 'base' (delta_tcp) or 'tcp_local' (delta_tcp_local)",
    )
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    frames_dir = out_dir / "frames"
    gifs_dir = out_dir / "gifs"
    frames_dir.mkdir(parents=True, exist_ok=True)
    gifs_dir.mkdir(parents=True, exist_ok=True)

    health = _http_json(f"{args.policy_url}/health")
    print(f"[EVAL] policy health={health}", flush=True)
    env_dim = int(health.get("env_state_dim", 0))
    use_cgn = bool(str(args.cgn_url).strip())
    cgn_dir = out_dir / "cgn_proposals"
    cgn_records: list[dict[str, Any]] = []
    if use_cgn:
        cgn_health = _http_json(f"{args.cgn_url.rstrip('/')}/health")
        print(f"[EVAL] cgn health={cgn_health}", flush=True)
        cgn_dir.mkdir(parents=True, exist_ok=True)

    scfg = yaml.safe_load(args.scene_config.read_text(encoding="utf-8")) or {}
    floor_z_m = float(scfg.get("scene", {}).get("floor_z_m", 0.099))
    drawer_top_z_m = float(scfg.get("scene", {}).get("drawer_top_z_m", floor_z_m))
    scene_sets = dict(scfg.get("object_sets", {}) or {})
    all_objs = [str(o["name"]) for o in scfg.get("objects", []) if "name" in o]

    urdf_path = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
    kin = M0609Kinematics(urdf_path, tcp_z_offset_m=0.21043, end_link="link_6")
    sqz_cap = float(args.max_rg2_squeeze_rad) if float(args.max_rg2_squeeze_rad) > 0.0 else None
    wrapper = DeltaTcpSafetyWrapper(
        kin,
        ServoSafetyConfig(action_frame=args.action_frame, max_rg2_squeeze_rad=sqz_cap),
    )
    print(
        f"[EVAL] action_frame={args.action_frame} servo_ref={args.servo_ref} "
        f"sqz_cap={sqz_cap} min_surf_clr={args.min_surface_clearance_m:.3f}m",
        flush=True,
    )
    q_lookout = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])

    rclpy.init()
    node = SubskillEvalNode((320, 240), (480, 360))
    if not node.wait_ready():
        print("[ERROR] Isaac Sim topics unavailable.", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    teacher_cfg = CleanTeacherConfig(mode="hybrid", half_angle_deg=22.0, max_j6_abs_deg=None)
    rng = random.Random(args.seed)
    dt = 1.0 / max(1.0, float(args.fps))
    case_specs = [c.strip() for c in args.cases.split(",") if c.strip()]
    results: list[dict[str, Any]] = []

    for idx, cspec in enumerate(case_specs):
        set_name, target_obj = cspec.split(":", 1)
        set_dict = scene_sets[set_name]
        entry = set_dict[target_obj]
        sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
        tx0, ty0 = float(entry["xy_m"][0]), float(entry["xy_m"][1])
        az_target = math.atan2(ty0, tx0)
        # Align lookout J1 dynamically with target azimuth (no hardcoded front-only cap).
        if use_cgn:
            # Tilted forward lookout so wrist camera sees BOTH drawer-top and table objects in FOV
            r_tgt_xy = math.hypot(tx0, ty0)
            if sup_z > floor_z_m + 0.05 or r_tgt_xy > 0.42:
                q_lookout_ep = np.array([az_target, math.radians(-28.0), math.radians(88.0), 0.0, math.radians(72.0), 0.0])
            else:
                q_lookout_ep = np.array([az_target, math.radians(-15.0), math.radians(80.0), 0.0, math.radians(95.0), 0.0])
        else:
            q_lookout_ep = np.array([az_target, math.radians(-5.0), math.radians(80.0), 0.0, math.radians(105.0), 0.0])
        cam_pos_ep = tuple((kin.fk_tcp(q_lookout_ep)[:3, 3] + np.array([-0.04, 0.0, 0.08])).tolist())
        print(f"\n=== [EP {idx}] set={set_name} target={target_obj} sup_z={sup_z:.3f} az={math.degrees(az_target):+.1f}deg ===", flush=True)

        # Return to target-aligned lookout before resetting scene so robot clears table/drawer
        node.move_j_smooth(q_lookout_ep, _rg2_width_to_q_rad(100.0), duration_s=2.0)
        if not node.reset_scene(_build_set_reset_payload(set_dict, all_objs, floor_z_m, drawer_top_z_m)):
            print(f"[EP {idx}] RESET_TIMEOUT", flush=True)
            continue

        st = node.object_states.get(target_obj)
        if st is None or target_obj not in OBJECT_GEOM_SPECS:
            print(f"[EP {idx}] SKIP missing state for {target_obj}", flush=True)
            continue

        neighbors = []
        for oname, ost in node.object_states.items():
            if oname == target_obj:
                continue
            op = ost["pos_m"]
            # Filter out parked staging props (beyond 1.2 m from base_link origin)
            if math.hypot(float(op[0]), float(op[1])) > 1.2:
                continue
            orad = 0.045
            if oname in OBJECT_GEOM_SPECS:
                ospec = OBJECT_GEOM_SPECS[oname]
                orad = max(0.032, 0.5 * max(ospec.width_mm, ospec.side_width_mm) * 0.001)
            neighbors.append((np.asarray(op, dtype=np.float64), orad))

        plan = None
        rej: dict[str, int] = {}
        n_ok = 0
        q_open_pre = 0.0
        if use_cgn:
            # Move to forward-tilted lookout AFTER reset_scene (reset_scene restores YAML init pose!)
            node.move_j_smooth(q_lookout_ep, _rg2_width_to_q_rad(100.0), duration_s=1.8)
            # Capture fresh RGB-D + TF at lookout, project target center -> (u, v), query SAM2+CGN
            t_settle = time.monotonic() + 0.5
            while time.monotonic() < t_settle:
                rclpy.spin_once(node, timeout_sec=0.02)
            T_bc = node.lookup_T_base_cam()
            if node.wrist_rgb_full is None or node.wrist_depth_m is None or node.cam_intrinsics is None or T_bc is None:
                print(f"[EP {idx}] CGN_MISSING_SENSOR rgb={node.wrist_rgb_full is not None} depth={node.wrist_depth_m is not None} intr={node.cam_intrinsics is not None} tf={T_bc is not None}", flush=True)
                continue
            rgb_f = node.wrist_rgb_full.copy()
            dep_f = node.wrist_depth_m.copy()
            fx, fy, cx, cy = node.cam_intrinsics
            # Downsample 1280x720 -> 640x360 so Contact-GraspNet FPS runs in ~0.4s instead of ~8s
            if rgb_f.shape[1] > 640:
                scale = 640.0 / float(rgb_f.shape[1])
                nw = 640
                nh = int(round(rgb_f.shape[0] * scale))
                rgb_f = cv2.resize(rgb_f, (nw, nh), interpolation=cv2.INTER_AREA)
                dep_f = cv2.resize(dep_f, (nw, nh), interpolation=cv2.INTER_NEAREST)
                fx *= scale
                fy *= scale
                cx *= scale
                cy *= scale
            intr = (fx, fy, cx, cy)
            T_cb = np.linalg.inv(T_bc)
            p_obj_cam = T_cb[:3, :3] @ np.asarray(st["pos_m"], dtype=np.float64) + T_cb[:3, 3]
            if p_obj_cam[2] <= 0.05:
                print(f"[EP {idx}] CGN_TARGET_BEHIND_CAM z={p_obj_cam[2]:.3f}", flush=True)
                continue
            u_px = int(round(p_obj_cam[0] * fx / p_obj_cam[2] + cx))
            v_px = int(round(p_obj_cam[1] * fy / p_obj_cam[2] + cy))
            h_f, w_f = rgb_f.shape[:2]
            in_fov = (0 <= u_px < w_f) and (0 <= v_px < h_f)
            cgn_resp: dict[str, Any] = {"ok": False, "reason": "OUT_OF_FOV", "raw_count": 0, "candidates": [], "sam_ms": 0.0, "cgn_ms": 0.0, "mask_area_px": 0}
            if in_fov:
                cgn_resp = _http_json(
                    f"{args.cgn_url.rstrip('/')}/propose",
                    {
                        "width": w_f,
                        "height": h_f,
                        "rgb_b64": base64.b64encode(np.ascontiguousarray(rgb_f, dtype=np.uint8).tobytes()).decode("ascii"),
                        "depth_f32_b64": base64.b64encode(np.ascontiguousarray(dep_f, dtype=np.float32).tobytes()).decode("ascii"),
                        "intrinsics": list(intr),
                        "u": u_px,
                        "v": v_px,
                        "T_base_cam": T_bc.tolist(),
                    },
                    timeout_s=30.0,
                )
            if cgn_resp.get("candidates"):
                plan, rej, n_ok = select_cgn_clean_plan(
                    cgn_resp["candidates"],
                    label=target_obj,
                    obj_pos_m=st["pos_m"],
                    obj_quat_xyzw=st["quat_xyzw"],
                    kin=kin,
                    q_lookout_rad=q_lookout_ep,
                    neighbor_obstacles=neighbors,
                    support_z_m=sup_z,
                    cfg=CgnFilterConfig(),
                    teacher_cfg=teacher_cfg,
                )
            # Save individual full-res visual overlay PNG for CGN inspection
            vis_bgr = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2BGR)
            if cgn_resp.get("mask_b64"):
                m_u8 = np.frombuffer(base64.b64decode(cgn_resp["mask_b64"]), dtype=np.uint8).reshape(h_f, w_f)
                vis_bgr[m_u8 > 127] = (0.65 * vis_bgr[m_u8 > 127] + 0.35 * np.array([40, 220, 80])).astype(np.uint8)
            if in_fov:
                cv2.drawMarker(vis_bgr, (u_px, v_px), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            def _proj(p_base: np.ndarray) -> Optional[tuple[int, int]]:
                pc = T_cb[:3, :3] @ p_base + T_cb[:3, 3]
                if pc[2] <= 0.03:
                    return None
                return (int(round(pc[0] * fx / pc[2] + cx)), int(round(pc[1] * fy / pc[2] + cy)))
            for rc in (cgn_resp.get("candidates") or [])[:5]:
                p0_uv = _proj(np.asarray(rc["center_base_m"], dtype=np.float64))
                if p0_uv is not None:
                    cv2.circle(vis_bgr, p0_uv, 4, (255, 160, 40), -1)
            if plan is not None:
                p_anc = _proj(plan.anchor_base_m)
                p_pre = _proj(plan.pre_grasp_m)
                if p_anc is not None and p_pre is not None:
                    cv2.arrowedLine(vis_bgr, p_pre, p_anc, (0, 255, 255), 2, tipLength=0.25)
                if p_anc is not None:
                    cv2.circle(vis_bgr, p_anc, 6, (0, 255, 255), 2)
            top_rej = max(rej.items(), key=lambda kv: kv[1])[0] if (rej and max(rej.values()) > 0) else ""
            hdr = (
                f"EP{idx} {target_obj} | raw={cgn_resp.get('raw_count',0)} pass={n_ok} "
                f"sam={cgn_resp.get('sam_ms',0):.0f}ms cgn={cgn_resp.get('cgn_ms',0):.0f}ms "
                + (f"W={plan.width_m*1000:.0f}mm tilt={plan.tilt_deg:.0f}d" if plan else f"FAIL:{cgn_resp.get('reason') or top_rej}")
            )
            cv2.rectangle(vis_bgr, (0, 0), (w_f, 26), (12, 16, 22), -1)
            cv2.putText(vis_bgr, hdr, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 180) if plan else (80, 120, 255), 1, cv2.LINE_AA)
            ov_path = cgn_dir / f"ep{idx}_{target_obj}_cgn.png"
            cv2.imwrite(str(ov_path), vis_bgr)
            cgn_records.append({
                "ep": idx,
                "object": target_obj,
                "in_fov": in_fov,
                "uv": [u_px, v_px],
                "mask_area_px": cgn_resp.get("mask_area_px", 0),
                "sam_ms": cgn_resp.get("sam_ms", 0.0),
                "cgn_ms": cgn_resp.get("cgn_ms", 0.0),
                "raw_count": cgn_resp.get("raw_count", 0),
                "passed_count": n_ok,
                "selected": plan is not None,
                "width_mm": round(plan.width_m * 1000.0, 1) if plan else None,
                "tilt_deg": plan.tilt_deg if plan else None,
                "rejects": rej,
                "overlay": f"cgn_proposals/{ov_path.name}",
            })
            if plan is None:
                res_fail = {
                    "ep": idx, "scene_set": set_name, "object": target_obj,
                    "azimuth_deg": round(math.degrees(az_target), 1),
                    "tilt_deg": 0.0, "cone_src": "contact_graspnet", "cone_ok": 0, "cam_up_z": 0.0,
                    "outcome": "CGN_NO_VALID_PLAN", "grasp_stage": "NO_CONTACT",
                    "max_squeeze_hold_ticks": 0, "steps": 0, "max_lift_mm": 0.0,
                    "peak_force_n": 0.0, "infer_ms_mean": 0.0, "gif": "",
                }
                results.append(res_fail)
                print(f"[EP {idx}] CGN_NO_VALID_PLAN raw={cgn_resp.get('raw_count',0)} rejects={rej}", flush=True)
                continue
            q_open_pre = _rg2_width_to_q_rad(plan.open_width_m * 1000.0)
            node.move_j_smooth(plan.q_pre_rad, q_open_pre, duration_s=2.4)
        else:
            for pre_try in range(4):
                plan_try, rej, n_ok = pick_clean_6dof_plan(
                    target_obj,
                    st["pos_m"],
                    st["quat_xyzw"],
                    kin=kin,
                    q_lookout_rad=q_lookout_ep,
                    cam_pos_m=cam_pos_ep,
                    neighbor_obstacles=neighbors,
                    floor_z_m=floor_z_m,
                    support_z_m=sup_z,
                    cfg=teacher_cfg,
                    rng=rng,
                )
                if plan_try is None:
                    break
                q_open_try = _rg2_width_to_q_rad(plan_try.open_width_m * 1000.0)
                node.move_j_smooth(plan_try.q_pre_rad, q_open_try, duration_s=2.4)
                f_pre = float(np.linalg.norm(node.rt_force))
                if f_pre <= float(args.pregrasp_max_contact_n) or pre_try == 3:
                    plan = plan_try
                    q_open_pre = q_open_try
                    if pre_try > 0:
                        print(f"[EP {idx}] pre_grasp retry={pre_try} settled F={f_pre:.1f}N", flush=True)
                    break
                print(f"[EP {idx}] pre_grasp collision F={f_pre:.1f}N (try {pre_try+1}/4) -> resampling", flush=True)
                node.move_j_smooth(q_lookout_ep, _rg2_width_to_q_rad(100.0), duration_s=1.6)
                node.reset_scene(_build_set_reset_payload(set_dict, all_objs, floor_z_m, drawer_top_z_m))
                st = node.object_states.get(target_obj) or st

        if plan is None:
            print(f"[EP {idx}] NO_CLEAN_PLAN rejects={rej}", flush=True)
            continue

        anchor_m = plan.anchor_base_m.copy()
        R_grasp = plan.R_grasp.copy()
        q_pre = plan.q_pre_rad.copy()
        cand_quat_upright = tuple(Rotation.from_matrix(R_grasp).as_quat().tolist())
        print(f"[EP {idx}] plan src={plan.source} tilt={plan.tilt_deg:.1f}deg j6={plan.j6_deg:.1f}deg cam_up_z={plan.cam_up_z:+.3f} n_ok={n_ok}", flush=True)

        _http_json(f"{args.policy_url}/reset", {})
        wrapper.reset(q_open_pre)
        q_ref_cmd = q_pre.copy()
        ep_min_z_m = None
        if float(args.min_surface_clearance_m) > 0.0:
            q_cls_ep = rg2_width_to_q_rad(plan.width_m * 1000.0)
            tip_ext_ep = max(0.0, rg2_tip_below_tcp_m(q_cls_ep))
            # Dynamic closed-fingertip floor clearance (at least user min_surface_clearance_m)
            ep_min_z_m = sup_z + max(
                float(args.min_surface_clearance_m),
                tip_ext_ep * max(0.0, -float(R_grasp[2, 2])) + 0.002,
            )

        obj_start_xyz = np.asarray(node.object_poses[target_obj][:3], dtype=np.float64)
        other_start_xyz = {
            k: np.asarray(v[:3], dtype=np.float64)
            for k, v in node.object_poses.items()
            if k != target_obj
        }
        obj_z_start = float(obj_start_xyz[2])
        obj_quat_start = list(node.object_states[target_obj]["quat_xyzw"])
        tcp_z_lift_ref: Optional[float] = None
        max_lift_mm = 0.0
        peak_force_n = 0.0
        outcome = "MAX_STEPS"
        grasp_stage = "NO_CONTACT"
        squeeze_hold_ticks = 0
        max_squeeze_hold_ticks = 0
        grasp_secured_ever = False
        app_dir_base = quat_xyzw_to_approach_axis(cand_quat_upright)
        noise_rng = random.Random(args.seed * 100 + idx)
        noise_cfg = TargetNoiseConfig(bias_pos_m=args.bias_pos_m, bias_rot_deg=args.bias_rot_deg)

        # Sample one episode-fixed perception bias on the target (simulates real grasp_estimator)
        # Clamp noisy perceived Z above physical support surface (matches real perception min_z_mm guard).
        anchor_eval_m = anchor_m.copy()
        app_eval_dir = app_dir_base.copy()
        if env_dim == 7:
            bias_rng = random.Random(args.seed * 1000 + idx)
            if args.bias_pos_m > 0.0:
                anchor_eval_m = anchor_m + np.array(
                    [bias_rng.uniform(-args.bias_pos_m, args.bias_pos_m) for _ in range(3)],
                    dtype=np.float64,
                )
                if ep_min_z_m is not None:
                    anchor_eval_m[2] = max(float(anchor_eval_m[2]), ep_min_z_m)
            if args.bias_rot_deg > 0.0:
                axis_r = np.array([bias_rng.gauss(0.0, 1.0) for _ in range(3)], dtype=np.float64)
                n_ax = float(np.linalg.norm(axis_r))
                if n_ax > 1e-6:
                    ang_r = math.radians(bias_rng.uniform(-args.bias_rot_deg, args.bias_rot_deg))
                    app_eval_dir = Rotation.from_rotvec((axis_r / n_ax) * ang_r).apply(app_dir_base)
                    app_eval_dir /= max(1e-9, float(np.linalg.norm(app_eval_dir)))
        zero_noise_cfg = TargetNoiseConfig(bias_pos_m=0.0, bias_rot_deg=0.0, jitter_pos_m=0.0, jitter_rot_deg=0.0)

        traj_rows: list[dict[str, Any]] = []
        gif_frames: list[PILImage.Image] = []
        saved_snaps: dict[str, np.ndarray] = {}
        first_contact_saved = False
        secured_saved = False
        t0_ep = time.monotonic()
        lift_hold_ticks = 0

        for step in range(args.max_steps):
            t_tick = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.01)
            assert node.arm_q_rad is not None and node.wrist_rgb is not None and node.top_rgb is not None
            q_act = node.arm_q_rad.astype(np.float64)
            rg2_act = float(node.rg2_q_rad)
            state7 = [float(v) for v in q_act] + [rg2_act]

            T_cur = kin.fk_tcp(q_act)
            a_zyz, b_zyz, c_zyz = rotmat_to_zyz_rad(T_cur[:3, :3])
            tcp6 = np.array([[T_cur[0, 3], T_cur[1, 3], T_cur[2, 3], a_zyz, b_zyz, c_zyz]], dtype=np.float64)
            req: dict[str, Any] = {
                "wrist_rgb": _encode_rgb_b64(node.wrist_rgb),
                "state": state7,
            }
            if env_dim == 7:
                v7, _ = compute_target_vec7(
                    tcp6, anchor_eval_m, app_eval_dir, plan.width_m, noise_cfg=zero_noise_cfg, rng=None
                )
                req["env_state"] = [float(v) for v in v7[0]]

            resp = _http_json(f"{args.policy_url}/predict", req)
            act = np.asarray(resp["action"], dtype=np.float64)
            q_servo_in = q_ref_cmd if args.servo_ref == "q_cmd" else q_act
            safe = wrapper.step(act, q_servo_in, rg2_act, min_z_override_m=ep_min_z_m)
            # Keep command lead bounded relative to measured joint state (prevents runaway on contact)
            q_next = np.clip(safe.q_cmd_rad, q_act - 0.12, q_act + 0.12)
            q_ref_cmd = q_next.copy()
            node.publish_cmd(q_next, safe.rg2_cmd_rad)

            fn = float(np.linalg.norm(node.rt_force))
            peak_force_n = max(peak_force_n, fn)
            cur_obj_p = node.object_poses[target_obj]
            cur_obj_z = float(cur_obj_p[2])
            lift_mm = (cur_obj_z - obj_z_start) * 1000.0
            max_lift_mm = max(max_lift_mm, lift_mm)
            cur_tcp_p = kin.fk_tcp(q_act)[:3, 3]
            tcp_lift_mm = (float(cur_tcp_p[2]) - tcp_z_lift_ref) * 1000.0 if tcp_z_lift_ref is not None else 0.0
            obj_tcp_xy_err_mm = math.dist(cur_obj_p[:2], cur_tcp_p[:2]) * 1000.0
            obj_tilt_deg = 0.0
            cur_q_obj = (node.object_states.get(target_obj) or {}).get("quat_xyzw")
            if cur_q_obj and len(cur_q_obj) == 4:
                z0 = Rotation.from_quat(obj_quat_start).as_matrix()[:, 2]
                z1 = Rotation.from_quat(cur_q_obj).as_matrix()[:, 2]
                obj_tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(z0, z1), -1.0, 1.0))))

            if fn >= 1.5 and grasp_stage == "NO_CONTACT":
                grasp_stage = "CONTACT_ONLY"
            squeeze_rad = float(safe.rg2_cmd_rad - rg2_act)
            if (fn >= 1.2 or squeeze_rad >= 0.025) and obj_tcp_xy_err_mm <= 65.0:
                squeeze_hold_ticks += 1
                max_squeeze_hold_ticks = max(max_squeeze_hold_ticks, squeeze_hold_ticks)
                if squeeze_hold_ticks >= 8 and (fn >= 1.2 or lift_mm >= 15.0):
                    if not grasp_secured_ever:
                        tcp_z_lift_ref = float(cur_tcp_p[2])
                    grasp_secured_ever = True
                    grasp_stage = "GRASP_SECURED"
            else:
                squeeze_hold_ticks = 0

            # Compose preview frame (wrist resized to 360px tall side-by-side with overview)
            if step % 2 == 0 or step == 0 or step == args.max_steps - 1:
                w_vis = cv2.resize(node.wrist_rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
                t_vis = node.top_rgb.copy()
                combo = np.concatenate([w_vis, t_vis], axis=1)
                cv2.putText(
                    combo,
                    f"EP{idx} {target_obj} tilt={plan.tilt_deg:.1f}deg s={step} lift={lift_mm:.1f}mm F={fn:.1f}N rg2={rg2_act:.2f}",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                gif_frames.append(PILImage.fromarray(combo))
                if step == 0:
                    saved_snaps["start"] = combo
                elif step == args.max_steps // 2:
                    saved_snaps["mid"] = combo
                saved_snaps["end"] = combo

            obj_dist_mm = math.dist(cur_obj_p[:3], cur_tcp_p[:3]) * 1000.0
            obj_disp_xy_mm = math.hypot(float(cur_obj_p[0]) - obj_start_xyz[0], float(cur_obj_p[1]) - obj_start_xyz[1]) * 1000.0
            obj_disp_3d_mm = float(np.linalg.norm(np.asarray(cur_obj_p[:3]) - obj_start_xyz)) * 1000.0
            other_max_disp_mm = 0.0
            other_max_name = ""
            for oname, o0 in other_start_xyz.items():
                op = node.object_poses.get(oname)
                if op is None:
                    continue
                d_mm = float(np.linalg.norm(np.asarray(op[:3]) - o0)) * 1000.0
                if d_mm > other_max_disp_mm:
                    other_max_disp_mm = d_mm
                    other_max_name = oname
            follow_err_mm_cur = abs(lift_mm - tcp_lift_mm)
            if fn >= 1.5 and not first_contact_saved:
                if step % 2 == 0 or step == 0 or step == args.max_steps - 1:
                    saved_snaps["first_contact"] = combo
                else:
                    w_vis_c = cv2.resize(node.wrist_rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
                    c_img = np.concatenate([w_vis_c, node.top_rgb.copy()], axis=1)
                    cv2.putText(
                        c_img,
                        f"EP{idx} {target_obj} tilt={plan.tilt_deg:.1f}deg s={step} lift={lift_mm:.1f}mm F={fn:.1f}N rg2={rg2_act:.2f}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 0), 1, cv2.LINE_AA,
                    )
                    saved_snaps["first_contact"] = c_img
                first_contact_saved = True
            if grasp_stage == "GRASP_SECURED" and not secured_saved:
                if step % 2 == 0 or step == 0 or step == args.max_steps - 1:
                    saved_snaps["grasp_secured"] = combo
                else:
                    w_vis_c = cv2.resize(node.wrist_rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
                    c_img = np.concatenate([w_vis_c, node.top_rgb.copy()], axis=1)
                    cv2.putText(
                        c_img,
                        f"EP{idx} {target_obj} tilt={plan.tilt_deg:.1f}deg s={step} lift={lift_mm:.1f}mm F={fn:.1f}N rg2={rg2_act:.2f}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 0), 1, cv2.LINE_AA,
                    )
                    saved_snaps["grasp_secured"] = c_img
                secured_saved = True
            row: dict[str, Any] = {
                "step": step,
                "t_s": round(time.monotonic() - t0_ep, 3),
                "infer_ms": resp.get("infer_ms", 0.0),
                "grasp_stage": grasp_stage,
                "squeeze_hold_ticks": squeeze_hold_ticks,
                "lift_hold_ticks": lift_hold_ticks,
                "lift_mm": round(lift_mm, 2),
                "tcp_lift_mm": round(tcp_lift_mm, 2),
                "follow_err_mm": round(follow_err_mm_cur, 2),
                "obj_disp_xy_mm": round(obj_disp_xy_mm, 2),
                "obj_disp_3d_mm": round(obj_disp_3d_mm, 2),
                "other_obj_max_disp_mm": round(other_max_disp_mm, 2),
                "other_obj_max_name": other_max_name,
                "obj_tilt_deg": round(obj_tilt_deg, 2),
                "obj_tcp_xy_mm": round(obj_tcp_xy_err_mm, 1),
                "obj_dist_mm": round(obj_dist_mm, 1),
                "force_n": round(fn, 2),
                "fx_n": round(float(node.rt_force[0]), 2),
                "fy_n": round(float(node.rt_force[1]), 2),
                "fz_n": round(float(node.rt_force[2]), 2),
                "rg2_actual_rad": round(rg2_act, 4),
                "rg2_cmd_rad": round(safe.rg2_cmd_rad, 4),
                "squeeze_rad": round(squeeze_rad, 4),
                "act_dx_mm": round(float(act[0]) * 1000.0, 3),
                "act_dy_mm": round(float(act[1]) * 1000.0, 3),
                "act_dz_mm": round(float(act[2]) * 1000.0, 3),
                "act_drx_deg": round(math.degrees(float(act[3])), 3),
                "act_dry_deg": round(math.degrees(float(act[4])), 3),
                "act_drz_deg": round(math.degrees(float(act[5])), 3),
                "act_dpos_mm": round(float(np.linalg.norm(act[:3])) * 1000.0, 3),
                "act_rg2_raw": round(float(act[6]), 4),
                "tcp_x_m": round(float(cur_tcp_p[0]), 4),
                "tcp_y_m": round(float(cur_tcp_p[1]), 4),
                "tcp_z_m": round(float(cur_tcp_p[2]), 4),
                "target_x_m": round(float(cur_obj_p[0]), 4),
                "target_y_m": round(float(cur_obj_p[1]), 4),
                "target_z_m": round(float(cur_obj_p[2]), 4),
                "j1_deg": round(math.degrees(float(q_act[0])), 2),
                "j2_deg": round(math.degrees(float(q_act[1])), 2),
                "j3_deg": round(math.degrees(float(q_act[2])), 2),
                "j4_deg": round(math.degrees(float(q_act[3])), 2),
                "j5_deg": round(math.degrees(float(q_act[4])), 2),
                "j6_deg": round(math.degrees(float(q_act[5])), 2),
                "manip": round(safe.manipulability, 4),
                "damping": round(safe.damping_used, 4),
                "clamped": "|".join(safe.clamped_flags),
            }
            if env_dim == 7 and "env_state" in req:
                for vi, vv in enumerate(req["env_state"]):
                    row[f"env_v{vi}"] = round(float(vv), 5)
            traj_rows.append(row)

            if fn > args.safety_max_force_n:
                outcome = "FORCE_EXCEEDED"
                break
            follow_err_mm = abs(lift_mm - tcp_lift_mm)
            if (
                grasp_secured_ever
                and lift_mm >= 70.0
                and follow_err_mm <= 35.0
                and obj_tilt_deg <= 30.0
                and peak_force_n <= 50.0
            ):
                lift_hold_ticks += 1
                if lift_hold_ticks >= 15:
                    outcome = "LIFT_SUCCEEDED"
                    break
            else:
                lift_hold_ticks = 0

            rem = dt - (time.monotonic() - t_tick)
            while rem > 0:
                rclpy.spin_once(node, timeout_sec=min(0.01, rem))
                rem = dt - (time.monotonic() - t_tick)

        tag = f"ep{idx}_{target_obj}_tilt{int(round(plan.tilt_deg))}"
        for k, img in saved_snaps.items():
            cv2.imwrite(str(frames_dir / f"{tag}_{k}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if gif_frames:
            gif_frames[0].save(gifs_dir / f"{tag}.gif", save_all=True, append_images=gif_frames[1:], duration=120, loop=0)
        with (out_dir / f"{tag}_traj.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
            w.writeheader()
            w.writerows(traj_rows)

        res = {
            "ep": idx,
            "scene_set": set_name,
            "object": target_obj,
            "azimuth_deg": round(math.degrees(az_target), 1),
            "tilt_deg": plan.tilt_deg,
            "cone_src": plan.source,
            "cone_ok": n_ok,
            "cam_up_z": plan.cam_up_z,
            "outcome": outcome,
            "grasp_stage": grasp_stage,
            "max_squeeze_hold_ticks": max_squeeze_hold_ticks,
            "steps": len(traj_rows),
            "max_lift_mm": round(max_lift_mm, 2),
            "peak_force_n": round(peak_force_n, 2),
            "infer_ms_mean": round(float(np.mean([r["infer_ms"] for r in traj_rows])), 2),
            "gif": f"gifs/{tag}.gif",
        }
        results.append(res)
        print(f"[RESULT] {json.dumps(res)}", flush=True)

    succ = sum(1 for r in results if r["outcome"] == "LIFT_SUCCEEDED")
    summary = {
        "total": len(results),
        "lift_succeeded": succ,
        "success_rate": round(succ / max(1, len(results)), 4),
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if use_cgn:
        (cgn_dir / "cgn_summary.json").write_text(json.dumps(cgn_records, indent=2), encoding="utf-8")
    try:
        from eval.build_run_report import build_report
        report_html = build_report(out_dir, render_plots=True)
        print(f"[REPORT] {report_html}", flush=True)
    except Exception as exc:
        print(f"[WARN] report generation skipped: {exc}", flush=True)
    print(f"\n[DONE] {json.dumps(summary, indent=2)}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
