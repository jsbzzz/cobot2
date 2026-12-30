#!/usr/bin/env python3
"""Closed-loop ROS 2 evaluator for a trained ACT policy on Isaac Sim (`assistive_room_drawer.yaml`).

Communicates with `eval/act_policy_http_server.py` over loopback HTTP/JSON so PyTorch/LeRobot stays
isolated from ROS 2 Python. Applies per-step joint rate clamping and force safety abort, saves
individual full-res audit PNGs + per-step trajectory CSV (including chunk jump |dq| diagnostics) +
summary JSON/CSV under `runs/eval/<run_id>/`.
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
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from data_gen.grasp_expert_6dof import OBJECT_GEOM_SPECS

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
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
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
        bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        return None
    tw, th = size_wh
    if rgb.shape[1] != tw or rgb.shape[0] != th:
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb.copy()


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
        payload["dome_intensity"] = round(rng.uniform(680.0, 1050.0), 1)
        payload["key_intensity"] = round(rng.uniform(1100.0, 1850.0), 1)
    objs: dict[str, dict[str, Any]] = {}
    park_idx = 0
    for name in all_object_names:
        if name in set_spec:
            entry = set_spec[name]
            sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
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


class PolicyEvalNode(Node):
    def __init__(self, img_size_wh: tuple[int, int]):
        super().__init__("act_closed_loop_eval")
        self.img_size_wh = img_size_wh
        self.wrist_rgb: Optional[np.ndarray] = None
        self.top_rgb: Optional[np.ndarray] = None
        self.arm_q_rad: Optional[np.ndarray] = None
        self.rg2_q_rad: float = 0.0
        self.rt_force: np.ndarray = np.zeros(3, dtype=np.float32)
        self.object_poses: dict[str, list[float]] = {}
        self.reset_ack: Optional[dict[str, Any]] = None

        self.create_subscription(Image, "/camera/color/image_raw", self._on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, "/overview/image_raw", self._on_top, qos_profile_sensor_data)
        self.create_subscription(JointState, "/dsr01/joint_states", self._on_arm_js, 10)
        self.create_subscription(JointState, "/sim/rg2/joint_states", self._on_rg2_js, 10)
        self.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_force, 10)
        self.create_subscription(String, "/sim/debug/object_poses", self._on_obj, 10)
        self.create_subscription(String, "/sim/reset_done", self._on_reset_done, 10)

        self.arm_cmd_pub = self.create_publisher(JointState, "/sim/robot/joint_cmd", 10)
        self.rg2_pubs = {
            jn: self.create_publisher(Float64, f"/sim/rg2/{jn}/cmd_pos", 10)
            for jn in RG2_JOINT_MULTIPLIERS
        }
        self.reset_pub = self.create_publisher(String, "/sim/reset_scene", 10)

    def _on_wrist(self, msg: Image) -> None:
        arr = _img_msg_to_rgb(msg, self.img_size_wh)
        if arr is not None:
            self.wrist_rgb = arr

    def _on_top(self, msg: Image) -> None:
        arr = _img_msg_to_rgb(msg, self.img_size_wh)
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

    def _on_reset_done(self, msg: String) -> None:
        try:
            self.reset_ack = json.loads(msg.data)
        except Exception:
            self.reset_ack = {"ok": True}

    def wait_ready(self, timeout_s: float = 20.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.wrist_rgb is not None and self.top_rgb is not None and self.arm_q_rad is not None and self.object_poses:
                return True
        return False

    def reset_scene(self, payload: dict[str, Any], timeout_s: float = 15.0) -> bool:
        req_id = f"eval_{time.monotonic_ns()}"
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
                t_flush = time.monotonic() + 0.4
                while time.monotonic() < t_flush:
                    rclpy.spin_once(self, timeout_sec=0.05)
                return bool(self.reset_ack.get("ok", True))
        return False

    def publish_action7(self, q7: np.ndarray) -> None:
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(ARM_JOINTS)
        js.position = [float(v) for v in q7[:6]]
        self.arm_cmd_pub.publish(js)
        grip_q = float(np.clip(q7[6], -0.56, 0.785))
        for jn, mult in RG2_JOINT_MULTIPLIERS.items():
            self.rg2_pubs[jn].publish(Float64(data=grip_q * mult))


def _save_png(path: Path, rgb: Optional[np.ndarray]) -> None:
    if rgb is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--policy-url", default="http://127.0.0.1:18765")
    parser.add_argument("--scene-config", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--img-width", type=int, default=320)
    parser.add_argument("--img-height", type=int, default=240)
    parser.add_argument("--max-arm-step-rad", type=float, default=0.25, help="Per-tick safety clamp matching robot_safety_filter")
    parser.add_argument("--safety-max-force-n", type=float, default=60.0)
    parser.add_argument("--min-disp-mm", type=float, default=80.0)
    parser.add_argument("--max-goal-xy-err-mm", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--randomize-dr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--out-root", type=Path, default=Path("runs/eval"))
    args = parser.parse_args()

    health = _http_json(f"{args.policy_url}/health")
    print(f"[EVAL] Policy health: {health}", flush=True)

    scfg = yaml.safe_load(args.scene_config.read_text(encoding="utf-8")) or {}
    floor_z_m = float(scfg.get("scene", {}).get("floor_z_m", 0.099))
    drawer_top_z_m = float(scfg.get("scene", {}).get("drawer_top_z_m", floor_z_m))
    drop_top_z_m = float(scfg.get("scene", {}).get("drop_top_z_m", drawer_top_z_m))
    scene_sets = dict(scfg.get("object_sets", {}) or {})
    all_objs = [str(o["name"]) for o in scfg.get("objects", []) if "name" in o]
    set_names = list(scene_sets.keys())

    out_dir = args.out_root / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    img_wh = (int(args.img_width), int(args.img_height))
    dt = 1.0 / max(1.0, float(args.fps))

    rng = random.Random(args.seed)
    rclpy.init()
    node = PolicyEvalNode(img_wh)
    if not node.wait_ready():
        print("[ERROR] Isaac Sim topics unavailable.", flush=True)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    # Zero-noise baseline object order matching verify_drawer_sets_v9
    summary_rows: list[dict[str, Any]] = []
    for ep in range(args.episodes):
        set_name = set_names[ep % len(set_names)]
        active_set = scene_sets[set_name]
        set_objs = list(active_set.keys())
        target_obj = set_objs[(ep // len(set_names)) % len(set_objs)]
        entry = active_set[target_obj]
        sup_z = drawer_top_z_m if str(entry.get("support", "table")) == "drawer" else floor_z_m
        style = str(entry.get("style", "top"))

        tx = 0.49 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
        ty = -0.24 + (rng.uniform(-0.025, 0.025) if args.randomize_dr else 0.0)
        if style in ("side", "oblique"):
            tz = drop_top_z_m + max(0.032, OBJECT_GEOM_SPECS[target_obj].side_grasp_z_mm * 0.001) + 0.012
            yaw_deg = 0.0
        else:
            tz = drop_top_z_m + OBJECT_GEOM_SPECS[target_obj].grasp_z_above_floor_mm * 0.001 + 0.012
            yaw_deg = rng.uniform(-25.0, 25.0) if args.randomize_dr else 0.0
        env_state = [round(tx, 4), round(ty, 4), round(tz, 4), round(math.radians(yaw_deg), 4)]

        rst_payload = _build_set_reset_payload(rng, active_set, all_objs, floor_z_m, drawer_top_z_m, args.randomize_dr)
        if not node.reset_scene(rst_payload):
            print(f"[EP {ep}] RESET_TIMEOUT", flush=True)
            continue
        _http_json(f"{args.policy_url}/reset", {})

        obj_before = dict(node.object_poses)
        p_b = obj_before[target_obj]
        max_obj_z = float(p_b[2])
        peak_force = 0.0
        abort_reason = ""
        ep_dir = out_dir / f"ep_{ep:04d}_{target_obj}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        _save_png(ep_dir / "start_top.png", node.top_rgb)
        _save_png(ep_dir / "start_wrist.png", node.wrist_rgb)

        traj_rows: list[dict[str, Any]] = []
        prev_cmd: Optional[np.ndarray] = None
        max_cmd_dq = 0.0
        infer_ms_list: list[float] = []

        t_start = time.monotonic()
        next_t = t_start
        for step in range(args.max_steps):
            now = time.monotonic()
            while now < next_t:
                rclpy.spin_once(node, timeout_sec=min(0.02, next_t - now))
                now = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.0)

            cur_state = np.concatenate([node.arm_q_rad, np.array([node.rg2_q_rad], dtype=np.float32)])
            resp = _http_json(f"{args.policy_url}/predict", {
                "wrist_rgb": _encode_rgb_b64(node.wrist_rgb),
                "top_rgb": _encode_rgb_b64(node.top_rgb),
                "state": [float(v) for v in cur_state],
                "env_state": env_state,
            })
            raw_act = np.asarray(resp["action"], dtype=np.float64)
            infer_ms = float(resp["infer_ms"])
            infer_ms_list.append(infer_ms)

            # Safety step clamp matching robot_safety_filter
            cmd = raw_act.copy()
            delta_arm = cmd[:6] - cur_state[:6]
            cmd[:6] = cur_state[:6] + np.clip(delta_arm, -args.max_arm_step_rad, args.max_arm_step_rad)
            step_jump = float(np.max(np.abs(cmd[:6] - prev_cmd[:6]))) if prev_cmd is not None else 0.0
            max_cmd_dq = max(max_cmd_dq, step_jump)
            prev_cmd = cmd.copy()
            node.publish_action7(cmd)

            fn = float(np.linalg.norm(node.rt_force))
            peak_force = max(peak_force, fn)
            cur_p = node.object_poses.get(target_obj, p_b)
            max_obj_z = max(max_obj_z, float(cur_p[2]))

            if step == args.max_steps // 3:
                _save_png(ep_dir / "third_top.png", node.top_rgb)
                _save_png(ep_dir / "third_wrist.png", node.wrist_rgb)
            elif step == (2 * args.max_steps) // 3:
                _save_png(ep_dir / "twothirds_top.png", node.top_rgb)

            traj_rows.append({
                "step": step,
                "infer_ms": round(infer_ms, 2),
                "cmd_dq_max_rad": round(step_jump, 4),
                "force_n": round(fn, 2),
                "obj_x": round(float(cur_p[0]), 4),
                "obj_y": round(float(cur_p[1]), 4),
                "obj_z": round(float(cur_p[2]), 4),
                "grip_q": round(float(cur_state[6]), 4),
            })

            if fn > args.safety_max_force_n:
                abort_reason = f"FORCE_EXCEEDED({fn:.1f}N)"
                break
            next_t += dt

        t_flush = time.monotonic() + 0.5
        while time.monotonic() < t_flush:
            rclpy.spin_once(node, timeout_sec=0.04)
        _save_png(ep_dir / "end_top.png", node.top_rgb)
        _save_png(ep_dir / "end_wrist.png", node.wrist_rgb)

        p_a = node.object_poses.get(target_obj, p_b)
        disp_mm = math.dist(p_b[:2], p_a[:2]) * 1000.0
        lift_mm = (max_obj_z - float(p_b[2])) * 1000.0
        goal_err_mm = math.dist(p_a[:2], env_state[:2]) * 1000.0
        ok = (not abort_reason) and (disp_mm >= args.min_disp_mm) and (goal_err_mm <= args.max_goal_xy_err_mm)

        with (ep_dir / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
            w.writeheader()
            w.writerows(traj_rows)

        row = {
            "episode": ep,
            "scene_set": set_name,
            "object": target_obj,
            "style": style,
            "ok": ok,
            "abort_reason": abort_reason,
            "disp_mm": round(disp_mm, 1),
            "lift_mm": round(lift_mm, 1),
            "goal_xy_err_mm": round(goal_err_mm, 1),
            "peak_force_n": round(peak_force, 2),
            "max_cmd_dq_rad": round(max_cmd_dq, 4),
            "infer_ms_mean": round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0,
            "steps": len(traj_rows),
            "env_state": env_state,
        }
        summary_rows.append(row)
        print(
            f"[EP {ep}] {'PASS' if ok else 'FAIL'} {target_obj} ({style}) "
            f"disp={disp_mm:.1f}mm lift={lift_mm:.1f}mm goal_err={goal_err_mm:.1f}mm "
            f"peakF={peak_force:.1f}N max_dq={max_cmd_dq:.3f}rad infer={row['infer_ms_mean']:.1f}ms {abort_reason}",
            flush=True,
        )

    if summary_rows:
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    metrics = {
        "run_id": args.run_id,
        "episodes": len(summary_rows),
        "success_count": sum(1 for r in summary_rows if r["ok"]),
        "success_rate": round(sum(1 for r in summary_rows if r["ok"]) / max(1, len(summary_rows)), 4),
        "mean_goal_xy_err_mm": round(float(np.mean([r["goal_xy_err_mm"] for r in summary_rows])), 1) if summary_rows else None,
        "mean_infer_ms": round(float(np.mean([r["infer_ms_mean"] for r in summary_rows])), 2) if summary_rows else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[EVAL DONE]", json.dumps(metrics), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
