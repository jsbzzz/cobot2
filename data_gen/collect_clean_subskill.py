#!/usr/bin/env python3
"""Collect clean `DESCEND→GRASP→LIFT` 6-DoF demos using `clean_6dof_teacher` (3-way triage).

Independent comparison collector in `cobot2_isaac` (`src/` untouched vs `upstream/main`).
Separates runs into:
  - `accepted/`           : passed all physical + camera-upright gates cleanly
  - `review_candidates/`  : borderline runs preserved with GIFs & `.npz` for human inspection
  - `attempts.jsonl`      : complete audit ledger covering `ACCEPTED`, `REVIEW`, and `REJECT`

Uses generous per-phase safety ceilings (anti-infinite-loop only, never a tight quality cut).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, Float64MultiArray, String
import yaml

from data_gen.action_space import action_names_for, compute_actions, rotmat_to_rotvec, rotmat_to_zyz_rad
from data_gen.clean_6dof_teacher import (
    CleanDemoThresholds,
    CleanTeacherConfig,
    optical_cam_up_z,
    pick_clean_6dof_plan,
    triage_clean_demo,
    update_live_target_from_plan,
)
from data_gen.delta_tcp_safety import DeltaTcpSafetyWrapper, ServoSafetyConfig
from data_gen.grasp_expert_6dof import OBJECT_GEOM_SPECS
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


def _rg2_width_to_q_rad(width_mm: float) -> float:
    w = max(0.0, min(100.0, float(width_mm)))
    frac = (w - 1.2) / (100.2 - 1.2)
    return float(0.8497 + frac * (-0.5585 - 0.8497))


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


def _quat_tilt_deg(q0_xyzw: list[float], q1_xyzw: list[float]) -> float:
    z0 = Rotation.from_quat(q0_xyzw).as_matrix()[:, 2]
    z1 = Rotation.from_quat(q1_xyzw).as_matrix()[:, 2]
    return math.degrees(math.acos(float(np.clip(np.dot(z0, z1), -1.0, 1.0))))


def _build_set_reset_payload(
    rng: random.Random,
    set_spec: dict[str, dict[str, Any]],
    all_object_names: list[str],
    floor_z_m: float,
    drawer_top_z_m: float,
    randomize_dr: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if randomize_dr:
        payload["dome_intensity"] = round(rng.uniform(700.0, 1020.0), 1)
        payload["key_intensity"] = round(rng.uniform(1180.0, 1780.0), 1)
    objs: dict[str, dict[str, Any]] = {}
    park_idx = 0
    for name in all_object_names:
        if name in set_spec:
            entry = set_spec[name]
            sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
            tx, ty = float(entry["xy_m"][0]), float(entry["xy_m"][1])
            dx = rng.uniform(-0.015, 0.015) if randomize_dr else 0.0
            dy = rng.uniform(-0.015, 0.015) if randomize_dr else 0.0
            dyaw = rng.uniform(-16.0, 16.0) if randomize_dr else 0.0
            h_m = (OBJECT_GEOM_SPECS[name].height_mm * 0.001) if name in OBJECT_GEOM_SPECS else 0.08
            objs[name] = {
                "pos_m": [round(tx + dx, 4), round(ty + dy, 4), round(sup_z + h_m * 0.5 + 0.002, 4)],
                "dyaw_deg": round(dyaw, 2),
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
    payload["objects"] = objs
    return payload


class CleanTeacherNode(Node):
    def __init__(self, wrist_wh: tuple[int, int], top_wh: tuple[int, int]):
        super().__init__("clean_6dof_teacher_collector")
        self.wrist_wh = wrist_wh
        self.top_wh = top_wh
        self.wrist_rgb: Optional[np.ndarray] = None
        self.top_rgb: Optional[np.ndarray] = None
        self.arm_q_rad: Optional[np.ndarray] = None
        self.rg2_q_rad: float = 0.0
        self.rt_force: np.ndarray = np.zeros(3, dtype=np.float32)
        self.object_states: dict[str, dict[str, list[float]]] = {}
        self.reset_ack: Optional[dict[str, Any]] = None

        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/overview/image_raw", self._on_top, qos_profile_sensor_data)
        self.create_subscription(JointState, "/dsr01/joint_states", self._on_arm_js, 10)
        self.create_subscription(JointState, "/sim/rg2/joint_states", self._on_rg2_js, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(String, "/sim/debug/object_states", self._on_obj_states, 10)
        self.create_subscription(String, "/sim/reset_done", self._on_reset_done, 10)

        self.arm_cmd_pub = self.create_publisher(JointState, "/sim/robot/joint_cmd", 10)
        self.rg2_pubs = {jn: self.create_publisher(Float64, f"/sim/rg2/{jn}/cmd_pos", 10) for jn in RG2_JOINT_MULTIPLIERS}
        self.reset_pub = self.create_publisher(String, "/sim/reset_scene", 10)

    def _on_wrist(self, msg: Image) -> None:
        arr = _img_msg_to_rgb(msg, self.wrist_wh)
        if arr is not None:
            self.wrist_rgb = arr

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
            if self.wrist_rgb is not None and self.top_rgb is not None and self.arm_q_rad is not None and self.object_states:
                return True
        return False

    def reset_scene(self, payload: dict[str, Any], timeout_s: float = 15.0) -> bool:
        req_id = f"cln_{time.monotonic_ns()}"
        p = dict(payload)
        p["request_id"] = req_id
        self.reset_ack = None
        self.reset_pub.publish(String(data=json.dumps(p)))
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.reset_ack is not None and self.reset_ack.get("request_id") == req_id:
                if "object_states" in self.reset_ack:
                    self.object_states = dict(self.reset_ack["object_states"])
                tf = time.monotonic() + 0.45
                while time.monotonic() < tf:
                    rclpy.spin_once(self, timeout_sec=0.05)
                return bool(self.reset_ack.get("ok", True))
        return False

    def move_j_smooth(self, q_goal: np.ndarray, rg2_rad: float, duration_s: float = 1.6, hz: float = 25.0) -> None:
        assert self.arm_q_rad is not None
        q0 = self.arm_q_rad.astype(np.float64).copy()
        q1 = np.asarray(q_goal, dtype=np.float64)
        n = max(1, int(round(duration_s * hz)))
        dt = 1.0 / hz
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.publish_cmd((1.0 - s) * q0 + s * q1, rg2_rad)
            te = time.monotonic() + dt
            while time.monotonic() < te:
                rclpy.spin_once(self, timeout_sec=0.01)
        th = time.monotonic() + 0.45
        while time.monotonic() < th:
            self.publish_cmd(q1, rg2_rad)
            rclpy.spin_once(self, timeout_sec=0.02)

    def spin_for(self, dt: float) -> None:
        te = time.monotonic() + dt
        while time.monotonic() < te:
            rclpy.spin_once(self, timeout_sec=min(0.01, max(0.0, te - time.monotonic())))


def _max_other_disp_m(before: dict[str, dict[str, list[float]]], after: dict[str, dict[str, list[float]]], target: str) -> float:
    worst = 0.0
    for k, sb in before.items():
        if k == target:
            continue
        pb = sb.get("pos_m", [])
        if len(pb) < 3 or math.hypot(float(pb[0]), float(pb[1])) > 1.2:
            continue
        sa = after.get(k)
        if not sa or len(sa.get("pos_m", [])) < 3:
            continue
        pa = sa["pos_m"]
        worst = max(worst, math.dist(pb[:2], pa[:2]))
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scene-config", type=Path, default=Path("configs/scenes/assistive_room_drawer.yaml"))
    parser.add_argument("--episodes", type=int, default=18, help="Target ACCEPTED clean episodes")
    parser.add_argument("--max-attempts", type=int, default=42)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--cone-mode", choices=("camera_cone", "world_z_cone", "hybrid"), default="hybrid")
    parser.add_argument("--cone-half-angle-deg", type=float, default=22.0)
    parser.add_argument("--max-j6-abs-deg", type=float, default=0.0, help="Optional HW cable-wrap cap (0 = URDF limits only)")
    parser.add_argument("--sqz-bias-rad", type=float, default=0.18, help="Sim position-RG2 active squeeze offset [rad]")
    parser.add_argument("--descend-max-ticks", type=int, default=180, help="Anti-hang safety ceiling for DESCEND")
    parser.add_argument("--grasp-max-ticks", type=int, default=60, help="Anti-hang safety ceiling for GRASP")
    parser.add_argument("--lift-max-ticks", type=int, default=120, help="Anti-hang safety ceiling for LIFT")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--action-space", choices=("delta_tcp", "delta_tcp_local"), default="delta_tcp_local")
    parser.add_argument("--objects", type=str, default="", help="Optional comma-separated object allowlist")
    parser.add_argument("--closing-yaw-jitter-deg", type=float, default=10.0)
    parser.add_argument("--max-peak-force-n", type=float, default=50.0, help="Hard peak contact force abort threshold [N]")
    parser.add_argument("--randomize-dr", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    acc_dir = out_dir / "accepted"
    rev_dir = out_dir / "review_candidates"
    rej_dir = out_dir / "rejected"
    for d in (acc_dir / "gifs", acc_dir / "frames", rev_dir / "gifs", rev_dir / "frames", rej_dir / "gifs", rej_dir / "frames"):
        d.mkdir(parents=True, exist_ok=True)

    scfg = yaml.safe_load(args.scene_config.read_text(encoding="utf-8")) or {}
    floor_z_m = float(scfg.get("scene", {}).get("floor_z_m", 0.099))
    drawer_top_z_m = float(scfg.get("scene", {}).get("drawer_top_z_m", floor_z_m))
    scene_sets = dict(scfg.get("object_sets", {}) or {})
    all_objs = [str(o["name"]) for o in scfg.get("objects", []) if "name" in o]
    set_names = list(scene_sets.keys())

    urdf_path = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
    kin = M0609Kinematics(urdf_path, tcp_z_offset_m=0.21043, end_link="link_6")
    wrapper = DeltaTcpSafetyWrapper(kin, ServoSafetyConfig(max_rg2_step_rad=0.06))
    q_lookout = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    cam_pos = tuple((kin.fk_tcp(q_lookout)[:3, 3] + np.array([-0.04, 0.0, 0.08])).tolist())

    rclpy.init()
    node = CleanTeacherNode((320, 240), (480, 360))
    if not node.wait_ready():
        print("[ERROR] Isaac Sim topics unavailable.", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    teacher_cfg = CleanTeacherConfig(
        mode=args.cone_mode,
        half_angle_deg=float(args.cone_half_angle_deg),
        closing_yaw_jitter_deg=float(args.closing_yaw_jitter_deg),
        max_j6_abs_deg=(float(args.max_j6_abs_deg) if args.max_j6_abs_deg > 0 else None),
    )
    gate_th = CleanDemoThresholds(max_peak_force_n=float(args.max_peak_force_n))
    rng = random.Random(args.seed)
    dt = 1.0 / max(1.0, float(args.fps))
    phase_vocab = ("DESCEND", "GRASP", "LIFT")

    # Optional object allowlist for targeted gap-filling collection
    allow_objs = {s.strip() for s in args.objects.split(",") if s.strip()}
    if allow_objs:
        targets_schedule = [
            (sn, on) for sn, sd in scene_sets.items() for on in sd.keys() if on in allow_objs
        ]
        if not targets_schedule:
            print(f"[ERROR] No objects matched --objects={args.objects!r}", flush=True)
            node.destroy_node()
            rclpy.shutdown()
            return 1
    else:
        targets_schedule = []

    saved_acc = 0
    saved_rev = 0
    attempts = 0
    ledger_path = out_dir / "attempts.jsonl"

    while saved_acc < args.episodes and attempts < args.max_attempts:
        if targets_schedule:
            set_name, target_obj = targets_schedule[attempts % len(targets_schedule)]
            set_dict = scene_sets[set_name]
        else:
            set_name = set_names[attempts % len(set_names)]
            set_dict = scene_sets[set_name]
            set_objs = list(set_dict.keys())
            target_obj = set_objs[(attempts // len(set_names)) % len(set_objs)]
        entry = set_dict[target_obj]
        sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
        tx0, ty0 = float(entry["xy_m"][0]), float(entry["xy_m"][1])
        az_target = math.atan2(ty0, tx0)
        q_lookout_ep = np.array([az_target, math.radians(-5.0), math.radians(80.0), 0.0, math.radians(105.0), 0.0])
        cam_pos_ep = tuple((kin.fk_tcp(q_lookout_ep)[:3, 3] + np.array([-0.04, 0.0, 0.08])).tolist())
        attempts += 1

        node.move_j_smooth(q_lookout_ep, _rg2_width_to_q_rad(100.0), duration_s=1.3)
        if not node.reset_scene(_build_set_reset_payload(rng, set_dict, all_objs, floor_z_m, drawer_top_z_m, args.randomize_dr)):
            print(f"[ATT {attempts}] RESET_TIMEOUT", flush=True)
            continue

        states_before = {k: {"pos_m": list(v["pos_m"]), "quat_xyzw": list(v["quat_xyzw"])} for k, v in node.object_states.items()}
        st0 = states_before.get(target_obj)
        if st0 is None or target_obj not in OBJECT_GEOM_SPECS:
            continue

        neighbors = []
        for oname, ost in states_before.items():
            if oname == target_obj:
                continue
            op = ost["pos_m"]
            if math.hypot(float(op[0]), float(op[1])) > 1.2:
                continue
            orad = 0.045
            if oname in OBJECT_GEOM_SPECS:
                ospec = OBJECT_GEOM_SPECS[oname]
                orad = max(0.032, 0.5 * max(ospec.width_mm, ospec.side_width_mm) * 0.001)
            neighbors.append((np.asarray(op, dtype=np.float64), orad))

        plan, rej, _n_ok = pick_clean_6dof_plan(
            target_obj,
            st0["pos_m"],
            st0["quat_xyzw"],
            kin=kin,
            q_lookout_rad=q_lookout_ep,
            cam_pos_m=cam_pos_ep,
            neighbor_obstacles=neighbors,
            floor_z_m=floor_z_m,
            support_z_m=sup_z,
            cfg=teacher_cfg,
            rng=rng,
        )
        if plan is None:
            rec = {"attempt": attempts, "set": set_name, "object": target_obj, "verdict": "REJECT", "reasons": ["NO_CLEAN_PLAN"], "rejects": rej}
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[ATT {attempts}] REJECT {target_obj} NO_CLEAN_PLAN rejects={rej}", flush=True)
            continue

        q_open = _rg2_width_to_q_rad(plan.open_width_m * 1000.0)
        node.move_j_smooth(plan.q_pre_rad, q_open, duration_s=1.6)
        wrapper.reset(q_open)
        q_ref = plan.q_pre_rad.copy()

        st_start = node.object_states.get(target_obj) or st0
        obj_p0 = list(st_start["pos_m"])
        obj_q0 = list(st_start["quat_xyzw"])
        tcp_z_lift_start: Optional[float] = None

        wrist_buf: list[np.ndarray] = []
        state_buf: list[np.ndarray] = []
        tcp_buf: list[np.ndarray] = []
        force_buf: list[np.ndarray] = []
        rg2_cmd_buf: list[float] = []
        phase_buf: list[int] = []
        gif_frames: list[PILImage.Image] = []

        desc_peak_f = 0.0
        desc_obj_disp = 0.0
        desc_obj_tilt = 0.0
        peak_f = 0.0
        min_cam_up = 1.0
        grasp_secured = False
        lift_succeeded = False
        abort_reason = ""
        squeeze_ticks = 0
        lift_hold_ticks = 0
        lift_dbg_printed = False
        max_lift_mm = 0.0
        prev_rg2_act = q_open
        rg2_at_grasp_end: Optional[float] = None
        rg2_max_in_lift = -1.0
        phase_ticks = {"DESCEND": 0, "GRASP": 0, "LIFT": 0}

        phase = "DESCEND"
        rg2_cmd_cur = q_open
        lift_goal_p: Optional[np.ndarray] = None
        lift_goal_R: Optional[np.ndarray] = None
        total_cap = int(args.descend_max_ticks + args.grasp_max_ticks + args.lift_max_ticks)

        for step in range(total_cap):
            t_tick = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.005)
            q_act = node.arm_q_rad.astype(np.float64)
            rg2_act = float(node.rg2_q_rad)
            fn = float(np.linalg.norm(node.rt_force))
            peak_f = max(peak_f, fn)

            st_cur = node.object_states.get(target_obj) or st_start
            cur_p = st_cur["pos_m"]
            cur_q = st_cur["quat_xyzw"]
            obj_disp = math.dist(cur_p, obj_p0)
            obj_tilt = _quat_tilt_deg(obj_q0, cur_q)
            lift_mm = (float(cur_p[2]) - float(obj_p0[2])) * 1000.0
            max_lift_mm = max(max_lift_mm, lift_mm)

            T_cur = kin.fk_tcp(q_act)
            cam_up_now = optical_cam_up_z(T_cur[:3, :3])
            min_cam_up = min(min_cam_up, cam_up_now)
            a_zyz, b_zyz, c_zyz = rotmat_to_zyz_rad(T_cur[:3, :3])
            tcp_lift_mm = (float(T_cur[2, 3]) - tcp_z_lift_start) * 1000.0 if tcp_z_lift_start is not None else 0.0

            wrist_buf.append(node.wrist_rgb.copy())
            state_buf.append(np.concatenate([q_act, np.array([rg2_act])]).astype(np.float32))
            tcp_buf.append(np.array([T_cur[0, 3], T_cur[1, 3], T_cur[2, 3], a_zyz, b_zyz, c_zyz], dtype=np.float32))
            force_buf.append(node.rt_force.copy())
            phase_buf.append(phase_vocab.index(phase))
            phase_ticks[phase] += 1

            T_ref = kin.fk_tcp(q_ref)
            if phase == "DESCEND":
                desc_peak_f = max(desc_peak_f, fn)
                desc_obj_disp = max(desc_obj_disp, obj_disp)
                desc_obj_tilt = max(desc_obj_tilt, obj_tilt)
                if desc_peak_f > gate_th.reject_descend_force_n:
                    abort_reason = f"DESCEND_FORCE_HIGH({desc_peak_f:.1f}N)"
                    break
                if desc_obj_disp > gate_th.max_descend_obj_disp_m:
                    abort_reason = f"DESCEND_PUSH({desc_obj_disp*1000:.1f}mm)"
                    break
                if desc_obj_tilt > gate_th.max_descend_obj_tilt_deg:
                    abort_reason = f"DESCEND_TILT({desc_obj_tilt:.1f}deg)"
                    break
                if phase_ticks["DESCEND"] >= args.descend_max_ticks:
                    abort_reason = "DESCEND_CEILING"
                    break

                des_p, des_R = update_live_target_from_plan(plan, cur_p, cur_q)
                err_p = des_p - T_ref[:3, 3]
                dist_p = float(np.linalg.norm(err_p))
                err_r = rotmat_to_rotvec(des_R @ T_ref[:3, :3].T)
                dist_r = float(np.linalg.norm(err_r))

                max_step_m = 0.0030 if dist_p > 0.025 else 0.0014
                dp = err_p * min(1.0, max_step_m / max(1e-9, dist_p))
                dr = err_r * min(1.0, 0.06 / max(1e-9, dist_r))
                rg2_cmd_cur = q_open
                act7 = np.concatenate([dp, dr, [rg2_cmd_cur]])
                if dist_p <= 0.0055 and float(np.linalg.norm(des_p - T_cur[:3, 3])) <= 0.009:
                    phase = "GRASP"
                    squeeze_ticks = 0

            elif phase == "GRASP":
                # Monotonic close + bounded active squeeze (`+sqz_bias_rad` ahead of actual, never drops)
                rg2_target = min(0.8497, rg2_act + args.sqz_bias_rad)
                rg2_cmd_cur = min(0.8497, max(rg2_cmd_cur, min(rg2_cmd_cur + 0.055, rg2_target)))
                act7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rg2_cmd_cur], dtype=np.float64)
                # Require fingers to actually stall on the object (|d_rg2| <= 0.008 rad/tick) so
                # GRASP does not exit prematurely into LIFT while fingers are still closing.
                rg2_vel = abs(rg2_act - prev_rg2_act)
                if (rg2_cmd_cur - rg2_act) >= 0.025 and fn >= 2.0 and rg2_vel <= 0.008:
                    squeeze_ticks += 1
                    if squeeze_ticks >= 6:
                        grasp_secured = True
                        rg2_at_grasp_end = float(rg2_act)
                        rg2_max_in_lift = float(rg2_act)
                        phase = "LIFT"
                        lift_goal_p = T_ref[:3, 3].copy() + np.array([0.0, 0.0, 0.110])
                        lift_goal_R = T_ref[:3, :3].copy()
                        tcp_z_lift_start = float(T_cur[2, 3])
                        lift_hold_ticks = 0
                else:
                    squeeze_ticks = 0
                if phase_ticks["GRASP"] >= args.grasp_max_ticks and not grasp_secured:
                    abort_reason = "GRASP_CEILING"
                    break

            else:  # LIFT
                assert lift_goal_p is not None and lift_goal_R is not None
                if phase_ticks["LIFT"] <= 15:
                    rg2_max_in_lift = max(rg2_max_in_lift, float(rg2_act))
                err_p = lift_goal_p - T_ref[:3, 3]
                dist_p = float(np.linalg.norm(err_p))
                if not lift_dbg_printed and float(T_cur[2, 3] - lift_goal_p[2]) > 0.040:
                    lift_dbg_printed = True
                    print(
                        f"[LIFT_DBG] {target_obj} tick={phase_ticks['LIFT']} cur_z={T_cur[2,3]*1000:.1f}mm "
                        f"ref_z={T_ref[2,3]*1000:.1f}mm goal_z={lift_goal_p[2]*1000:.1f}mm "
                        f"q_act_deg={np.round(np.rad2deg(q_act),1).tolist()} q_ref_deg={np.round(np.rad2deg(q_ref),1).tolist()}",
                        flush=True,
                    )
                err_r = rotmat_to_rotvec(lift_goal_R @ T_ref[:3, :3].T)
                dist_r = float(np.linalg.norm(err_r))
                dp = err_p * min(1.0, 0.0032 / max(1e-9, dist_p))
                dr = err_r * min(1.0, 0.05 / max(1e-9, dist_r))
                # Keep monotonic squeeze during LIFT (never unwind GRASP command on contact bounce)
                rg2_cmd_cur = min(0.8497, max(rg2_cmd_cur, rg2_act + args.sqz_bias_rad))
                act7 = np.concatenate([dp, dr, [rg2_cmd_cur]])
                follow_err_mm = abs(lift_mm - tcp_lift_mm)
                if lift_mm >= 70.0 and follow_err_mm <= 35.0 and obj_tilt <= 30.0:
                    lift_hold_ticks += 1
                    if lift_hold_ticks >= 10:
                        lift_succeeded = True
                        rg2_cmd_buf.append(float(rg2_cmd_cur))
                        break
                else:
                    lift_hold_ticks = 0
                if phase_ticks["LIFT"] >= args.lift_max_ticks:
                    abort_reason = "LIFT_CEILING"
                    break

            safe = wrapper.step(act7, q_ref, rg2_act)
            # Proportional joint-vector clamp (element-wise clip breaks j4/j6 coordination
            # under 160 ms delay near wrist singularities and triggers LIFT runaway).
            dq_lead = safe.q_cmd_rad - q_act
            max_lead = float(np.max(np.abs(dq_lead)))
            q_next = (q_act + dq_lead * (0.12 / max_lead)) if max_lead > 0.12 else safe.q_cmd_rad
            q_ref = q_next.copy()
            node.publish_cmd(q_next, safe.rg2_cmd_rad)
            rg2_cmd_buf.append(float(safe.rg2_cmd_rad))

            if step % 2 == 0:
                w_vis = cv2.resize(node.wrist_rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
                combo = np.concatenate([w_vis, node.top_rgb], axis=1)
                cv2.putText(
                    combo,
                    f"{target_obj} [{phase}] t={plan.tilt_deg:.1f}d up={cam_up_now:+.2f} F={fn:.1f}N lift={lift_mm:.1f}mm",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1, cv2.LINE_AA,
                )
                gif_frames.append(PILImage.fromarray(combo))

            if fn > gate_th.max_peak_force_n:
                abort_reason = f"FORCE_EXCEEDED({fn:.1f}N)"
                break

            prev_rg2_act = float(rg2_act)
            node.spin_for(max(0.0, dt - (time.monotonic() - t_tick)))

        other_disp = _max_other_disp_m(states_before, node.object_states, target_obj)
        lift_extra_rg2 = (
            max(0.0, float(rg2_max_in_lift - rg2_at_grasp_end))
            if rg2_at_grasp_end is not None
            else 0.0
        )
        verdict, reasons = triage_clean_demo(
            descend_peak_force_n=desc_peak_f,
            descend_obj_disp_m=desc_obj_disp,
            descend_obj_tilt_deg=desc_obj_tilt,
            min_cam_up_z_seen=min_cam_up,
            grasp_tilt_deg=plan.tilt_deg,
            descend_ticks=phase_ticks["DESCEND"],
            grasp_ticks=phase_ticks["GRASP"],
            lift_ticks=phase_ticks["LIFT"],
            grasp_secured=grasp_secured,
            lift_succeeded=lift_succeeded,
            max_other_disp_m=other_disp,
            peak_force_n=peak_f,
            lift_extra_rg2_close_rad=lift_extra_rg2,
            th=gate_th,
        )
        all_reasons = ([abort_reason] if abort_reason else []) + list(reasons)
        saved_name = ""

        if verdict in ("ACCEPTED", "REVIEW") and len(state_buf) >= 10:
            state_arr = np.stack(state_buf, axis=0).astype(np.float32)
            tcp_arr = np.stack(tcp_buf, axis=0).astype(np.float32)
            act_arr = compute_actions(state_arr, tcp_arr, action_space=args.action_space)
            if len(rg2_cmd_buf) < len(state_arr):
                rg2_cmd_buf.extend([float(rg2_cmd_cur)] * (len(state_arr) - len(rg2_cmd_buf)))
            act_arr[:, 6] = np.asarray(rg2_cmd_buf[: len(state_arr)], dtype=np.float32)
            done_arr = np.zeros((len(state_arr),), dtype=np.float32)
            if lift_succeeded and len(done_arr) >= 3:
                done_arr[-3:] = 1.0

            if verdict == "ACCEPTED":
                target_root = acc_dir
                saved_name = f"ep_{saved_acc:04d}"
                saved_acc += 1
            else:
                target_root = rev_dir
                saved_name = f"rev_{saved_rev:04d}"
                saved_rev += 1

            np.savez_compressed(
                target_root / f"{saved_name}.npz",
                state=state_arr,
                action=act_arr,
                tcp_pose=tcp_arr,
                ext_force=np.stack(force_buf, axis=0).astype(np.float32),
                wrist_rgb=np.stack(wrist_buf, axis=0).astype(np.uint8),
                phase_index=np.asarray(phase_buf, dtype=np.int32),
                phase_vocab=np.asarray(list(phase_vocab)),
                target_base_m=np.asarray(plan.anchor_base_m, dtype=np.float32),
                target_app_dir=np.asarray(plan.R_grasp[:, 2], dtype=np.float32),
                target_width_m=np.asarray(plan.width_m, dtype=np.float32),
                done_flag=done_arr,
                task=np.asarray(f"pick up the {target_obj} cleanly"),
            )
            if gif_frames:
                gif_frames[0].save(target_root / "gifs" / f"{saved_name}_{target_obj}.gif", save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
                cv2.imwrite(str(target_root / "frames" / f"{saved_name}_{target_obj}_end.png"), cv2.cvtColor(np.asarray(gif_frames[-1]), cv2.COLOR_RGB2BGR))
        elif verdict == "REJECT" and gif_frames:
            saved_name = f"rej_att{attempts:03d}"
            gif_frames[0].save(rej_dir / "gifs" / f"{saved_name}_{target_obj}.gif", save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
            cv2.imwrite(str(rej_dir / "frames" / f"{saved_name}_{target_obj}_end.png"), cv2.cvtColor(np.asarray(gif_frames[-1]), cv2.COLOR_RGB2BGR))

        rec = {
            "attempt": attempts,
            "verdict": verdict,
            "saved_name": saved_name,
            "set": set_name,
            "object": target_obj,
            "source": plan.source,
            "tilt_deg": plan.tilt_deg,
            "cam_up_z_min": round(min_cam_up, 3),
            "j6_deg": plan.j6_deg,
            "phase_ticks": dict(phase_ticks),
            "desc_peak_f_n": round(desc_peak_f, 2),
            "desc_obj_disp_mm": round(desc_obj_disp * 1000.0, 2),
            "desc_obj_tilt_deg": round(desc_obj_tilt, 2),
            "peak_f_n": round(peak_f, 2),
            "max_lift_mm": round(max_lift_mm, 1),
            "other_disp_mm": round(other_disp * 1000.0, 1),
            "frames": len(state_buf),
            "reasons": all_reasons,
        }
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[ATT {attempts}] {verdict:8s} {saved_name or '-':8s} {target_obj:15s} src={plan.source:12s} "
            f"tilt={plan.tilt_deg:4.1f} up={min_cam_up:+.2f} descF={desc_peak_f:.2f}N descD={desc_obj_disp*1000:.2f}mm "
            f"lift={max_lift_mm:5.1f}mm pt={phase_ticks} {all_reasons or ''}",
            flush=True,
        )

    manifest = {
        "schema": "cobot2_clean_6dof_subskill_v3",
        "scene_config": str(args.scene_config),
        "fps": float(args.fps),
        "accepted_episodes": saved_acc,
        "review_episodes": saved_rev,
        "total_attempts": attempts,
        "cone_mode": args.cone_mode,
        "cone_half_angle_deg": float(args.cone_half_angle_deg),
        "max_j6_abs_deg": None if args.max_j6_abs_deg <= 0 else float(args.max_j6_abs_deg),
        "sqz_bias_rad": float(args.sqz_bias_rad),
        "phase_ceilings": {"DESCEND": args.descend_max_ticks, "GRASP": args.grasp_max_ticks, "LIFT": args.lift_max_ticks},
        "action_space": args.action_space,
        "action_names": list(action_names_for(args.action_space)),
        "has_done_flag": True,
        "thresholds": gate_th.__dict__,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(manifest)}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if saved_acc > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
