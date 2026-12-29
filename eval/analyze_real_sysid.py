#!/usr/bin/env python3
"""Extract Real-to-Sim calibration & SysID metrics from cobot2 MCAP bags.

Outputs:
  - <out-dir>/metrics.json
  - <out-dir>/ft_noise_and_hysteresis.png
  - <out-dir>/rg2_width_velocity_curves.png
  - <out-dir>/tcp_and_joint_motion.png
  - <out-dir>/d435i_depth_plane_residual.png

Run under ROS 2 Jazzy Python 3.12 with doosan_ws sourced:
  source /opt/ros/jazzy/setup.bash && source ~/workspace/doosan_ws/install/setup.bash
  python3 eval/analyze_real_sysid.py --sysid-bag ... --scene-bag ... --out-dir runs/real_sysid_fit
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from onrobot_rg_msgs.msg import OnRobotRGInput
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import Float64MultiArray


def _default_bag_root() -> Path:
    common_ws = Path(os.environ.get("COMMON_ROS_WS", str(Path.home() / "workspace" / "common_ros_ws")))
    return common_ws / "bag"


def _open_reader(bag_dir: Path) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    return reader


def _fit_table_plane(depth_mm: np.ndarray, k: tuple[float, float, float, float], rng: np.random.Generator):
    """Fit dominant flat plane (tabletop) on strided depth image using RANSAC + SVD."""
    fx, fy, cx, cy = k
    step = 4
    ys, xs = np.mgrid[0:depth_mm.shape[0]:step, 0:depth_mm.shape[1]:step]
    z = depth_mm[::step, ::step].astype(np.float64)
    mask = (z > 200.0) & (z < 1200.0)
    if mask.sum() < 2000:
        return None
    pts = np.stack([(xs[mask] - cx) * z[mask] / fx, (ys[mask] - cy) * z[mask] / fy, z[mask]], axis=-1)
    sample = pts[rng.choice(len(pts), min(6000, len(pts)), replace=False)]

    best_inliers = None
    best_model = None
    for _ in range(120):
        idx = rng.choice(len(sample), 3, replace=False)
        a, b, c = sample[idx]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-3:
            continue
        n /= norm
        d = np.abs((sample - a) @ n)
        inl = d < 5.0
        if best_inliers is None or inl.sum() > best_inliers.sum():
            best_inliers = inl
            best_model = (a, n)

    if best_inliers is None or best_inliers.sum() < 500:
        return None
    inlier_pts = sample[best_inliers]
    origin = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - origin, full_matrices=False)
    normal = vt[2]
    if normal[2] > 0:
        normal = -normal
    # Refine residual across all points within 6 mm of dominant plane
    dists_all = (pts - origin) @ normal
    plane_mask = np.abs(dists_all) < 6.0
    resid = dists_all[plane_mask]
    tilt_deg = float(math.degrees(math.acos(np.clip(abs(normal[2]), 0.0, 1.0))))
    return {
        "inlier_count": int(plane_mask.sum()),
        "inlier_ratio": float(plane_mask.mean()),
        "rms_mm": float(np.sqrt(np.mean(resid ** 2))),
        "std_mm": float(np.std(resid)),
        "p95_abs_mm": float(np.percentile(np.abs(resid), 95)),
        "tilt_deg": tilt_deg,
        "plane_dist_mm": float(abs(origin @ normal)),
        "residuals_mm": resid,
    }


def analyze_sysid_bag(bag_dir: Path, out_dir: Path) -> dict[str, Any]:
    reader = _open_reader(bag_dir)
    posx_t, posx = [], []
    vel_t, vel = [], []
    posj_t, posj = [], []
    ft_t, ft = [], []
    state_t, state = [], []
    rg2_t, rg2_w, rg2_set, rg2_force, rg2_sta = [], [], [], [], []
    t0_ns = None

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if t0_ns is None:
            t0_ns = t_ns
        t = (t_ns - t0_ns) * 1e-9

        if topic == "/rt_topic/actual_tcp_position":
            m = deserialize_message(data, Float64MultiArray)
            if len(m.data) >= 6:
                posx_t.append(t)
                posx.append(m.data[:6])
        elif topic == "/rt_topic/actual_tcp_velocity":
            m = deserialize_message(data, Float64MultiArray)
            if len(m.data) >= 6:
                vel_t.append(t)
                vel.append(m.data[:6])
        elif topic == "/rt_topic/actual_joint_position":
            m = deserialize_message(data, Float64MultiArray)
            if len(m.data) >= 6:
                posj_t.append(t)
                posj.append(m.data[:6])
        elif topic == "/rt_topic/external_tcp_force":
            m = deserialize_message(data, Float64MultiArray)
            if len(m.data) >= 3:
                ft_t.append(t)
                ft.append(m.data[:6] if len(m.data) >= 6 else list(m.data[:3]) + [0.0, 0.0, 0.0])
        elif topic == "/rt_topic/robot_state":
            m = deserialize_message(data, Float64MultiArray)
            if len(m.data) >= 1:
                state_t.append(t)
                state.append(int(round(m.data[0])))
        elif topic == "/onrobot/status":
            m = deserialize_message(data, OnRobotRGInput)
            rg2_t.append(t)
            # gwdf = width WITH fingertip offset (real pad-to-pad); ggwd = raw aluminum finger width
            rg2_w.append(float(m.gwdf) * 0.1)
            rg2_set.append(float(m.ggwd) * 0.1)
            rg2_force.append(float(getattr(m, "gfof", 0)) * 0.1)
            rg2_sta.append(int(m.gsta))

    posx_t, posx = np.asarray(posx_t), np.asarray(posx)
    vel_t, vel = np.asarray(vel_t), np.asarray(vel)
    posj_t, posj = np.asarray(posj_t), np.asarray(posj)
    ft_t, ft = np.asarray(ft_t), np.asarray(ft)
    state_t, state = np.asarray(state_t), np.asarray(state)
    rg2_t = np.asarray(rg2_t)
    rg2_w = np.asarray(rg2_w)
    rg2_sta = np.asarray(rg2_sta)

    # RT timing stats
    dt_ms = np.diff(posx_t) * 1000.0
    rt_hz = 1000.0 / float(np.median(dt_ms)) if dt_ms.size else 0.0

    # Joint kinematics
    j_ranges_deg = (posj.max(axis=0) - posj.min(axis=0)).tolist()
    j_dt = np.diff(posj_t)
    j_vel_deg_s = np.abs(np.diff(posj, axis=0) / np.maximum(j_dt[:, None], 1e-4))
    j_vel_p99 = np.percentile(j_vel_deg_s, 99, axis=0).tolist()
    j_vel_max = j_vel_deg_s.max(axis=0).tolist()

    # Align TCP speed onto FT timestamps to separate stationary vs moving segments
    tcp_speed = np.linalg.norm(vel[:, :3], axis=1)
    tcp_speed_on_ft = np.interp(ft_t, vel_t, tcp_speed)
    vz_on_ft = np.interp(ft_t, vel_t, vel[:, 2])
    stat_mask = tcp_speed_on_ft < 1.0  # < 1 mm/s

    # Compute high-frequency stationary noise using 1st difference / sqrt(2) (removes slow hysteresis)
    ft_stat_diff = np.diff(ft[:, :3], axis=0)
    both_stat = stat_mask[1:] & stat_mask[:-1] & (np.abs(np.diff(ft_t)) < 0.05)
    hf_noise_std = (np.std(ft_stat_diff[both_stat], axis=0) / math.sqrt(2.0)).tolist() if both_stat.sum() > 20 else [0.0, 0.0, 0.0]

    # Hysteresis: stationary Fz right after upward (+Z) vs downward (-Z) motion
    fz_after_up, fz_after_down = [], []
    last_dir = 0
    for i in range(len(ft_t)):
        if vz_on_ft[i] > 10.0:
            last_dir = 1
        elif vz_on_ft[i] < -10.0:
            last_dir = -1
        elif stat_mask[i] and abs(ft[i, 2]) < 6.0:
            if last_dir == 1:
                fz_after_up.append(ft[i, 2])
            elif last_dir == -1:
                fz_after_down.append(ft[i, 2])

    hyst_up_med = float(np.median(fz_after_up)) if fz_after_up else 0.0
    hyst_down_med = float(np.median(fz_after_down)) if fz_after_down else 0.0

    # RG2 width & velocity statistics (prefer ggwd if gwd absent)
    rg2_dt = np.diff(rg2_t)
    rg2_spd = np.abs(np.diff(rg2_w) / np.maximum(rg2_dt, 1e-4))
    moving_rg2 = (rg2_spd > 5.0) & (rg2_spd < 200.0)
    signed_spd = np.diff(rg2_w) / np.maximum(rg2_dt, 1e-4)
    closing_spd = np.abs(signed_spd[moving_rg2 & (signed_spd < 0)])
    opening_spd = signed_spd[moving_rg2 & (signed_spd > 0)]

    rg2_set_arr = np.asarray(rg2_set)
    # Stationary RG2 grip flag check when fingertip width <= 3 mm (empty closed)
    grip_bit = (rg2_sta & 0x02) != 0
    empty_closed = (rg2_w < 3.0) & (~((np.abs(np.gradient(rg2_w)) > 0.2)))
    empty_grip_ratio = float(grip_bit[empty_closed].mean()) if empty_closed.sum() > 10 else None
    empty_closed_samples = int(empty_closed.sum())

    # ---- Save individual high-res plots ----
    # 1. F/T noise & hysteresis plot
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    ax.plot(ft_t, ft[:, 0], lw=0.7, alpha=0.8, label="Fx (N)")
    ax.plot(ft_t, ft[:, 1], lw=0.7, alpha=0.8, label="Fy (N)")
    ax.plot(ft_t, ft[:, 2], lw=0.9, alpha=0.9, label="Fz (N)")
    ax.axhline(hyst_up_med, color="tab:blue", ls="--", lw=0.9, label=f"Fz post +Z med ({hyst_up_med:+.2f} N)")
    ax.axhline(hyst_down_med, color="tab:red", ls="--", lw=0.9, label=f"Fz post -Z med ({hyst_down_med:+.2f} N)")
    ax.set_title(f"Real M0609 F/T External Force (HF std={np.round(hf_noise_std, 3)} N, hyst={hyst_down_med - hyst_up_med:.2f} N)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (N)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "ft_noise_and_hysteresis.png")
    plt.close(fig)

    # 2. RG2 width & speed curve
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), dpi=130, sharex=True)
    ax1.plot(rg2_t, rg2_w, lw=0.9, color="tab:green", label="RG2 Width (mm)")
    ax1.axhline(float(rg2_w.max()), color="gray", ls=":", lw=0.8, label=f"Max={rg2_w.max():.1f} mm")
    ax1.axhline(float(rg2_w.min()), color="gray", ls="--", lw=0.8, label=f"Min={rg2_w.min():.1f} mm")
    ax1.set_ylabel("Width (mm)")
    ax1.set_title("Real OnRobot RG2 Stroke & Speed Profile")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.plot(rg2_t[1:], np.clip(signed_spd, -120, 120), lw=0.6, color="tab:orange", label="Signed Speed (mm/s)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Speed (mm/s)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "rg2_width_velocity_curves.png")
    plt.close(fig)

    # 3. TCP trajectory & joint excitation
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), dpi=130, sharex=True)
    ax1.plot(posx_t, posx[:, 0], lw=0.8, label="TCP X (mm)")
    ax1.plot(posx_t, posx[:, 1], lw=0.8, label="TCP Y (mm)")
    ax1.plot(posx_t, posx[:, 2], lw=0.8, label="TCP Z (mm)")
    ax1.set_ylabel("Position (mm)")
    ax1.set_title(f"Real M0609 TCP & Joint Excitation (RT={rt_hz:.1f} Hz, dt_med={float(np.median(dt_ms)):.1f} ms)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8, ncol=3)

    for j in range(6):
        ax2.plot(posj_t, posj[:, j], lw=0.7, label=f"J{j+1} (Δ{j_ranges_deg[j]:.1f}°)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Joint Angle (deg)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "tcp_and_joint_motion.png")
    plt.close(fig)

    return {
        "duration_s": round(float(posx_t[-1] - posx_t[0]), 2),
        "rt_topic": {
            "median_hz": round(rt_hz, 2),
            "dt_median_ms": round(float(np.median(dt_ms)), 2),
            "dt_p95_ms": round(float(np.percentile(dt_ms, 95)), 2),
            "dt_max_ms": round(float(np.max(dt_ms)), 2),
        },
        "tcp_bounds_mm": {
            "x": [round(float(posx[:, 0].min()), 1), round(float(posx[:, 0].max()), 1)],
            "y": [round(float(posx[:, 1].min()), 1), round(float(posx[:, 1].max()), 1)],
            "z": [round(float(posx[:, 2].min()), 1), round(float(posx[:, 2].max()), 1)],
            "max_linear_speed_mm_s": round(float(tcp_speed.max()), 1),
        },
        "joints": {
            "excitation_range_deg": [round(v, 2) for v in j_ranges_deg],
            "vel_p99_deg_s": [round(v, 2) for v in j_vel_p99],
            "vel_max_deg_s": [round(v, 2) for v in j_vel_max],
        },
        "ft_sensor": {
            "stationary_samples": int(both_stat.sum()),
            "hf_noise_std_n": [round(v, 4) for v in hf_noise_std],
            "raw_range_n": {
                "fx": [round(float(ft[:, 0].min()), 2), round(float(ft[:, 0].max()), 2)],
                "fy": [round(float(ft[:, 1].min()), 2), round(float(ft[:, 1].max()), 2)],
                "fz": [round(float(ft[:, 2].min()), 2), round(float(ft[:, 2].max()), 2)],
            },
            "hysteresis_fz_post_up_med_n": round(hyst_up_med, 3),
            "hysteresis_fz_post_down_med_n": round(hyst_down_med, 3),
            "hysteresis_fz_band_n": round(hyst_down_med - hyst_up_med, 3),
        },
        "rg2_gripper": {
            "min_width_gwdf_mm": round(float(rg2_w.min()), 2),
            "max_width_gwdf_mm": round(float(rg2_w.max()), 2),
            "min_width_ggwd_mm": round(float(rg2_set_arr.min()), 2),
            "max_width_ggwd_mm": round(float(rg2_set_arr.max()), 2),
            "closing_speed_med_mm_s": round(float(np.median(closing_spd)), 1) if closing_spd.size else None,
            "opening_speed_med_mm_s": round(float(np.median(opening_spd)), 1) if opening_spd.size else None,
            "empty_closed_samples": empty_closed_samples,
            "empty_closed_grip_bit_ratio": round(empty_grip_ratio, 3) if empty_grip_ratio is not None else None,
        },
    }


def analyze_scene_bag(bag_dir: Path, out_dir: Path) -> dict[str, Any]:
    reader = _open_reader(bag_dir)
    cam_info = None
    depth_sample = None
    rng = np.random.default_rng(42)
    depth_seen = 0

    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/camera/color/camera_info" and cam_info is None:
            m = deserialize_message(data, CameraInfo)
            cam_info = (int(m.width), int(m.height), m.header.frame_id,
                        float(m.k[0]), float(m.k[4]), float(m.k[2]), float(m.k[5]))
        elif topic == "/camera/aligned_depth_to_color/image_raw/compressedDepth":
            depth_seen += 1
            if depth_seen == 150:
                m = deserialize_message(data, CompressedImage)
                raw = np.frombuffer(m.data, dtype=np.uint8)[12:]
                depth_sample = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
                if cam_info is not None:
                    break

    if cam_info is None or depth_sample is None:
        return {"error": "missing_camera_info_or_depth"}

    w, h, frame_id, fx, fy, cx, cy = cam_info
    valid = depth_sample > 0
    plane = _fit_table_plane(depth_sample, (fx, fy, cx, cy), rng)
    out: dict[str, Any] = {
        "resolution": [w, h],
        "frame_id": frame_id,
        "intrinsics": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
        "sample_valid_ratio": round(float(valid.mean()), 4),
    }

    if plane is not None:
        resid = plane.pop("residuals_mm")
        out["table_plane"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in plane.items()}

        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
        ax.hist(resid, bins=60, range=(-6.0, 6.0), color="tab:blue", alpha=0.8, edgecolor="none")
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_title(
            f"Real D435i Tabletop Depth Residuals (RMS={plane['rms_mm']:.2f} mm, tilt={plane['tilt_deg']:.2f} deg, n={plane['inlier_count']})"
        )
        ax.set_xlabel("Plane Residual (mm)")
        ax.set_ylabel("Pixel Count (stride=4)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "d435i_depth_plane_residual.png")
        plt.close(fig)

    return out


def main() -> int:
    bag_root = _default_bag_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sysid-bag", type=Path, default=bag_root / "isaac_cal_02_sysid_20261227_174347")
    parser.add_argument("--scene-bag", type=Path, default=bag_root / "isaac_cal_01_scene_20261227_174001")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/real_sysid_fit"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "sysid_bag": str(args.sysid_bag),
        "scene_bag": str(args.scene_bag),
        "sysid": analyze_sysid_bag(args.sysid_bag, args.out_dir),
        "scene_camera": analyze_scene_bag(args.scene_bag, args.out_dir),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
