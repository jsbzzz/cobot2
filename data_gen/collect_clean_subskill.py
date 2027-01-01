#!/usr/bin/env python3
"""Collect strictly clean `DESCEND→GRASP→LIFT` 6-DoF demos using `clean_6dof_teacher` (closed-loop).

Independent comparison collector in `cobot2_isaac` (`src/` untouched vs `upstream/main`).
Writes directly:
  - Raw clean `.npz` episodes (`wrist_rgb`, `state[7]`, `action[7]` in `delta_tcp` with real
    squeeze command during `GRASP/LIFT`, `tcp_pose[6]`, `ext_force[3]`, `phase_index`,
    `target_base_m`, `target_app_dir`, `target_width_m`) — ready for offline `no_vec` /
    `bias_only` / `bias_jitter` / `real_cal` noise projection without re-collecting!
  - Per-episode side-by-side wrist+overview GIFs + keyframes (`frames/`, `gifs/`)
  - Full attempt ledger (`attempts.jsonl`) + `manifest.json`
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

from data_gen.action_space import DELTA_TCP_NAMES, compute_actions, rotmat_to_rotvec, rotmat_to_zyz_rad
from data_gen.clean_6dof_teacher import (
    CleanDemoThresholds,
    CleanTeacherConfig,
    evaluate_clean_demo_gate,
    pick_clean_6dof_plan,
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
            objs[name] = {
                "pos_m": [1.85, round(-0.70 + 0.35 * park_idx, 3), round(-0.60 + h_m * 0.5 + 0.002, 4)],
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

    def move_j_smooth(self, q_goal: np.ndarray, rg2_rad: float, duration_s: float = 1.8, hz: float = 25.0) -> None:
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
        if len(pb) < 3 or float(pb[0]) > 1.2 or float(pb[0]) < 0.0:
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
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=36)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--cone-mode", choices=("camera_cone", "world_z_cone", "hybrid"), default="hybrid")
    parser.add_argument("--cone-half-angle-deg", type=float, default=22.0)
    parser.add_argument("--max-j6-abs-deg", type=float, default=95.0)
    parser.add_argument("--sqz-bias-rad", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--randomize-dr", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    gif_dir = out_dir / "gifs"
    frame_dir = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)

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
        max_j6_abs_deg=float(args.max_j6_abs_deg),
    )
    gate_th = CleanDemoThresholds(max_j6_abs_deg=float(args.max_j6_abs_deg))
    rng = random.Random(args.seed)
    dt = 1.0 / max(1.0, float(args.fps))
    phase_vocab = ("DESCEND", "GRASP", "LIFT")

    saved = 0
    attempts = 0
    ledger_path = out_dir / "attempts.jsonl"

    while saved < args.episodes and attempts < args.max_attempts:
        set_name = set_names[attempts % len(set_names)]
        set_dict = scene_sets[set_name]
        set_objs = list(set_dict.keys())
        target_obj = set_objs[(attempts // len(set_names)) % len(set_objs)]
        entry = set_dict[target_obj]
        sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
        attempts += 1

        node.move_j_smooth(q_lookout, _rg2_width_to_q_rad(100.0), duration_s=1.4)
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
            if float(op[0]) > 1.2 or float(op[0]) < 0.0:
                continue
            orad = 0.045
            if oname in OBJECT_GEOM_SPECS:
                ospec = OBJECT_GEOM_SPECS[oname]
                orad = max(0.032, 0.5 * max(ospec.width_mm, ospec.side_width_mm) * 0.001)
            neighbors.append((np.asarray(op, dtype=np.float64), orad))

        plan, rej, n_ok = pick_clean_6dof_plan(
            target_obj,
            st0["pos_m"],
            st0["quat_xyzw"],
            kin=kin,
            q_lookout_rad=q_lookout,
            cam_pos_m=cam_pos,
            neighbor_obstacles=neighbors,
            floor_z_m=floor_z_m,
            support_z_m=sup_z,
            cfg=teacher_cfg,
            rng=rng,
        )
        if plan is None:
            rec = {"attempt": attempts, "set": set_name, "object": target_obj, "ok": False, "reasons": ["NO_CLEAN_PLAN"], "rejects": rej}
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[ATT {attempts}] DROP {target_obj} NO_CLEAN_PLAN rejects={rej}", flush=True)
            continue

        q_open = _rg2_width_to_q_rad(plan.open_width_m * 1000.0)
        node.move_j_smooth(plan.q_pre_rad, q_open, duration_s=1.8)
        wrapper.reset(q_open)
        q_ref = plan.q_pre_rad.copy()

        # Re-read object pose after settling at pre_grasp
        st_start = node.object_states.get(target_obj) or st0
        obj_p0 = list(st_start["pos_m"])
        obj_q0 = list(st_start["quat_xyzw"])
        tcp_z_pre = float(kin.fk_tcp(node.arm_q_rad.astype(np.float64))[2, 3])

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
        max_j6_abs = 0.0
        grasp_secured = False
        lift_succeeded = False
        abort_reason = ""
        squeeze_ticks = 0
        lift_ticks = 0
        max_lift_mm = 0.0

        phase = "DESCEND"
        rg2_cmd_cur = q_open
        lift_goal_p: Optional[np.ndarray] = None
        lift_goal_R: Optional[np.ndarray] = None

        for step in range(210):
            t_tick = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.005)
            q_act = node.arm_q_rad.astype(np.float64)
            rg2_act = float(node.rg2_q_rad)
            fn = float(np.linalg.norm(node.rt_force))
            peak_f = max(peak_f, fn)
            max_j6_abs = max(max_j6_abs, abs(math.degrees(float(q_act[5]))))

            st_cur = node.object_states.get(target_obj) or st_start
            cur_p = st_cur["pos_m"]
            cur_q = st_cur["quat_xyzw"]
            obj_disp = math.dist(cur_p, obj_p0)
            obj_tilt = _quat_tilt_deg(obj_q0, cur_q)
            lift_mm = (float(cur_p[2]) - float(obj_p0[2])) * 1000.0
            max_lift_mm = max(max_lift_mm, lift_mm)

            T_cur = kin.fk_tcp(q_act)
            a_zyz, b_zyz, c_zyz = rotmat_to_zyz_rad(T_cur[:3, :3])
            tcp_lift_mm = (float(T_cur[2, 3]) - tcp_z_pre) * 1000.0

            # Record observation BEFORE applying action (strict causal alignment)
            wrist_buf.append(node.wrist_rgb.copy())
            state_buf.append(np.concatenate([q_act, np.array([rg2_act])]).astype(np.float32))
            tcp_buf.append(np.array([T_cur[0, 3], T_cur[1, 3], T_cur[2, 3], a_zyz, b_zyz, c_zyz], dtype=np.float32))
            force_buf.append(node.rt_force.copy())
            phase_buf.append(phase_vocab.index(phase))

            # Closed-loop servo command generation
            T_ref = kin.fk_tcp(q_ref)
            if phase == "DESCEND":
                desc_peak_f = max(desc_peak_f, fn)
                desc_obj_disp = max(desc_obj_disp, obj_disp)
                desc_obj_tilt = max(desc_obj_tilt, obj_tilt)
                if desc_peak_f > gate_th.max_descend_force_n:
                    abort_reason = f"DESCEND_FORCE({desc_peak_f:.1f}N)"
                    break
                if desc_obj_disp > gate_th.max_descend_obj_disp_m:
                    abort_reason = f"DESCEND_PUSH({desc_obj_disp*1000:.1f}mm)"
                    break
                if desc_obj_tilt > gate_th.max_descend_obj_tilt_deg:
                    abort_reason = f"DESCEND_TILT({desc_obj_tilt:.1f}deg)"
                    break

                # Live re-projection keeps jaws dead-centered on target
                des_p, des_R = update_live_target_from_plan(plan, cur_p, cur_q)
                err_p = des_p - T_ref[:3, 3]
                dist_p = float(np.linalg.norm(err_p))
                err_r = rotmat_to_rotvec(des_R @ T_ref[:3, :3].T)
                dist_r = float(np.linalg.norm(err_r))

                max_step_m = 0.0022 if dist_p > 0.025 else 0.0012
                dp = err_p * min(1.0, max_step_m / max(1e-9, dist_p))
                dr = err_r * min(1.0, 0.05 / max(1e-9, dist_r))
                rg2_cmd_cur = q_open
                act7 = np.concatenate([dp, dr, [rg2_cmd_cur]])
                if dist_p <= 0.0055 and float(np.linalg.norm(des_p - T_cur[:3, 3])) <= 0.009:
                    phase = "GRASP"
                    squeeze_ticks = 0

            elif phase == "GRASP":
                # Smooth active squeeze: push command ahead of actual to saturate clamping torque safely
                rg2_cmd_cur = min(0.8497, max(rg2_cmd_cur + 0.055, rg2_act + args.sqz_bias_rad))
                act7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rg2_cmd_cur], dtype=np.float64)
                if (rg2_cmd_cur - rg2_act) >= 0.025 and fn >= 2.5:
                    squeeze_ticks += 1
                    if squeeze_ticks >= 8:
                        grasp_secured = True
                        phase = "LIFT"
                        lift_goal_p = T_ref[:3, 3].copy() + np.array([0.0, 0.0, 0.110])
                        lift_goal_R = T_ref[:3, :3].copy()
                        lift_ticks = 0
                elif step > 140:
                    abort_reason = "GRASP_NOT_SECURED"
                    break

            else:  # LIFT
                assert lift_goal_p is not None and lift_goal_R is not None
                err_p = lift_goal_p - T_ref[:3, 3]
                dist_p = float(np.linalg.norm(err_p))
                err_r = rotmat_to_rotvec(lift_goal_R @ T_ref[:3, :3].T)
                dist_r = float(np.linalg.norm(err_r))
                dp = err_p * min(1.0, 0.0025 / max(1e-9, dist_p))
                dr = err_r * min(1.0, 0.04 / max(1e-9, dist_r))
                rg2_cmd_cur = min(0.8497, rg2_act + args.sqz_bias_rad)
                act7 = np.concatenate([dp, dr, [rg2_cmd_cur]])
                follow_err_mm = abs(lift_mm - tcp_lift_mm)
                if lift_mm >= 70.0 and follow_err_mm <= 35.0 and obj_tilt <= 30.0:
                    lift_ticks += 1
                    if lift_ticks >= 10:
                        lift_succeeded = True
                        rg2_cmd_buf.append(float(rg2_cmd_cur))
                        break
                else:
                    lift_ticks = 0

            safe = wrapper.step(act7, q_ref, rg2_act)
            q_next = np.clip(safe.q_cmd_rad, q_act - 0.12, q_act + 0.12)
            q_ref = q_next.copy()
            node.publish_cmd(q_next, safe.rg2_cmd_rad)
            rg2_cmd_buf.append(float(safe.rg2_cmd_rad))

            if step % 2 == 0:
                w_vis = cv2.resize(node.wrist_rgb, (480, 360), interpolation=cv2.INTER_NEAREST)
                combo = np.concatenate([w_vis, node.top_rgb], axis=1)
                cv2.putText(
                    combo,
                    f"{target_obj} [{phase}] t={plan.tilt_deg:.1f}d j6={math.degrees(q_act[5]):.0f}d F={fn:.1f}N lift={lift_mm:.1f}mm",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 1, cv2.LINE_AA,
                )
                gif_frames.append(PILImage.fromarray(combo))

            if fn > gate_th.max_peak_force_n:
                abort_reason = f"FORCE_EXCEEDED({fn:.1f}N)"
                break

            node.spin_for(max(0.0, dt - (time.monotonic() - t_tick)))

        other_disp = _max_other_disp_m(states_before, node.object_states, target_obj)
        ok_gate, reasons = evaluate_clean_demo_gate(
            descend_peak_force_n=desc_peak_f,
            descend_obj_disp_m=desc_obj_disp,
            descend_obj_tilt_deg=desc_obj_tilt,
            max_j6_abs_deg=max_j6_abs,
            grasp_secured=grasp_secured,
            lift_succeeded=lift_succeeded,
            max_other_disp_m=other_disp,
            peak_force_n=peak_f,
            th=gate_th,
        )
        all_reasons = ([abort_reason] if abort_reason else []) + list(reasons)
        rec = {
            "attempt": attempts,
            "saved_idx": saved if ok_gate else -1,
            "set": set_name,
            "object": target_obj,
            "source": plan.source,
            "tilt_deg": plan.tilt_deg,
            "j6_deg": round(max_j6_abs, 1),
            "desc_peak_f_n": round(desc_peak_f, 2),
            "desc_obj_disp_mm": round(desc_obj_disp * 1000.0, 2),
            "desc_obj_tilt_deg": round(desc_obj_tilt, 2),
            "peak_f_n": round(peak_f, 2),
            "max_lift_mm": round(max_lift_mm, 1),
            "other_disp_mm": round(other_disp * 1000.0, 1),
            "frames": len(state_buf),
            "ok": bool(ok_gate),
            "reasons": all_reasons,
        }
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if not ok_gate:
            print(f"[ATT {attempts}] DROP {target_obj} tilt={plan.tilt_deg:.1f} j6={max_j6_abs:.0f} descF={desc_peak_f:.2f}N descD={desc_obj_disp*1000:.2f}mm reasons={all_reasons}", flush=True)
            continue

        # Build clean causal delta_tcp actions WITH real squeeze command
        state_arr = np.stack(state_buf, axis=0).astype(np.float32)
        tcp_arr = np.stack(tcp_buf, axis=0).astype(np.float32)
        act_arr = compute_actions(state_arr, tcp_arr, action_space="delta_tcp")
        act_arr[:, 6] = np.asarray(rg2_cmd_buf[: len(state_arr)], dtype=np.float32)

        ep_name = f"ep_{saved:04d}"
        np.savez_compressed(
            out_dir / f"{ep_name}.npz",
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
            task=np.asarray(f"pick up the {target_obj} cleanly"),
        )
        if gif_frames:
            gif_frames[0].save(gif_dir / f"{ep_name}_{target_obj}.gif", save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
            cv2.imwrite(str(frame_dir / f"{ep_name}_{target_obj}_end.png"), cv2.cvtColor(np.asarray(gif_frames[-1]), cv2.COLOR_RGB2BGR))
        print(
            f"[ATT {attempts}] SAVE {ep_name} {target_obj} tilt={plan.tilt_deg:.1f} j6={max_j6_abs:.0f} "
            f"descF={desc_peak_f:.2f}N descD={desc_obj_disp*1000:.2f}mm lift={max_lift_mm:.1f}mm f={len(state_arr)}",
            flush=True,
        )
        saved += 1

    manifest = {
        "schema": "cobot2_clean_6dof_subskill_v1",
        "fps": float(args.fps),
        "saved_episodes": saved,
        "total_attempts": attempts,
        "cone_mode": args.cone_mode,
        "cone_half_angle_deg": float(args.cone_half_angle_deg),
        "max_j6_abs_deg": float(args.max_j6_abs_deg),
        "sqz_bias_rad": float(args.sqz_bias_rad),
        "action_space": "delta_tcp",
        "action_names": list(DELTA_TCP_NAMES),
        "thresholds": gate_th.__dict__,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(manifest)}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if saved > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
