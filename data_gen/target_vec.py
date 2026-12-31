"""Pure-NumPy TCP-relative target vector conditioning & offline perception noise injection.

Converts real-sensor `GraspTarget` metadata (recorded in `/cobot2/episode_context`) plus live
`tcp_pose` (`[x_m, y_m, z_m, A_rad, B_rad, C_rad]`, Doosan intrinsic ZYZ) into a 7D TCP-frame
vector suitable for `observation.environment_state`:

    [dp_x_m, dp_y_m, dp_z_m, app_x, app_y, app_z, est_width_m]

Zero simulator GT, `rclpy`, or `torch` dependencies — identical math runs on real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Optional, Sequence

import numpy as np

from data_gen.action_space import zyz_rad_to_rotmat

TARGET_VEC7_NAMES: tuple[str, ...] = (
    "dp_x_m",
    "dp_y_m",
    "dp_z_m",
    "app_x",
    "app_y",
    "app_z",
    "est_width_m",
)


@dataclass(frozen=True)
class TargetNoiseConfig:
    """Offline perception-error simulation applied to `target_vec7` (never to ground-truth actions)."""

    bias_pos_m: float = 0.0       # Episode-fixed uniform radius/per-axis bound [m]
    bias_rot_deg: float = 0.0     # Episode-fixed random-axis tilt bound [deg]
    jitter_pos_m: float = 0.0     # Small per-step residual (e.g. lag/TF) bound [m]
    jitter_rot_deg: float = 0.0   # Small per-step angular residual bound [deg]
    dropout_prob: float = 0.0     # Probability of zeroing the full vector for an episode


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = a / n
    K = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _sample_unit_axis(rng: random.Random) -> np.ndarray:
    z = rng.uniform(-1.0, 1.0)
    phi = rng.uniform(0.0, 2.0 * math.pi)
    s = math.sqrt(max(0.0, 1.0 - z * z))
    return np.array([s * math.cos(phi), s * math.sin(phi), z], dtype=np.float64)


def _sample_uniform_ball(radius: float, rng: random.Random) -> np.ndarray:
    if radius <= 0.0:
        return np.zeros(3, dtype=np.float64)
    axis = _sample_unit_axis(rng)
    r = radius * (rng.random() ** (1.0 / 3.0))
    return axis * r


def quat_xyzw_to_approach_axis(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Extract unit `+Z` approach axis in `base_link` from a `GraspTarget` quaternion."""
    if len(quat_xyzw) != 4:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x, y, z, w = (float(v) for v in quat_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n < 1e-8:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    app = np.array(
        [
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=np.float64,
    )
    an = float(np.linalg.norm(app))
    return app / an if an > 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float64)


def compute_target_vec7(
    tcp_pose_m_zyz: np.ndarray,
    target_pos_base_m: Sequence[float],
    approach_dir_base: Sequence[float],
    est_width_m: float,
    *,
    noise_cfg: TargetNoiseConfig = TargetNoiseConfig(),
    rng: Optional[random.Random] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute `(T, 7)` float32 TCP-frame target vectors with optional offline noise.

    Returns `(vec7, diagnostics)` where `diagnostics` records exact sampled episode bias/dropout.
    """
    poses = np.asarray(tcp_pose_m_zyz, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 6:
        raise ValueError(f"Expected tcp_pose shape (T, 6), got {poses.shape}")
    T = int(poses.shape[0])
    out = np.zeros((T, 7), dtype=np.float32)

    r = rng if rng is not None else random.Random(0)
    if noise_cfg.dropout_prob > 0.0 and r.random() < float(noise_cfg.dropout_prob):
        return out, {"dropped": True, "bias_pos_mm": 0.0, "bias_rot_deg": 0.0}

    p_base = np.asarray(target_pos_base_m, dtype=np.float64).reshape(3)
    d_base = np.asarray(approach_dir_base, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d_base))
    d_base = (d_base / dn) if dn > 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    bias_p = _sample_uniform_ball(float(noise_cfg.bias_pos_m), r)
    bias_ang_rad = math.radians(r.uniform(-float(noise_cfg.bias_rot_deg), float(noise_cfg.bias_rot_deg))) if noise_cfg.bias_rot_deg > 0.0 else 0.0
    R_bias = _rodrigues(_sample_unit_axis(r), bias_ang_rad)
    p_biased = p_base + bias_p
    d_biased = R_bias @ d_base

    width_val = float(est_width_m) if math.isfinite(est_width_m) else 0.0
    for t in range(T):
        p_t = p_biased
        d_t = d_biased
        if noise_cfg.jitter_pos_m > 0.0:
            p_t = p_t + _sample_uniform_ball(float(noise_cfg.jitter_pos_m), r)
        if noise_cfg.jitter_rot_deg > 0.0:
            jit_rad = math.radians(r.uniform(-float(noise_cfg.jitter_rot_deg), float(noise_cfg.jitter_rot_deg)))
            d_t = _rodrigues(_sample_unit_axis(r), jit_rad) @ d_t
            d_t = d_t / max(1e-9, float(np.linalg.norm(d_t)))

        R_tcp = zyz_rad_to_rotmat(float(poses[t, 3]), float(poses[t, 4]), float(poses[t, 5]))
        dp_tcp = R_tcp.T @ (p_t - poses[t, :3])
        app_tcp = R_tcp.T @ d_t
        out[t, 0:3] = dp_tcp.astype(np.float32)
        out[t, 3:6] = app_tcp.astype(np.float32)
        out[t, 6] = width_val

    diag = {
        "dropped": False,
        "bias_pos_mm": round(float(np.linalg.norm(bias_p)) * 1000.0, 2),
        "bias_rot_deg": round(abs(math.degrees(bias_ang_rad)), 2),
    }
    return out, diag
