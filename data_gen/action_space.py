"""Pure-NumPy SO(3) / Doosan ZYZ utilities and action-space encoders (`abs_q`, `delta_q`, `delta_tcp`).

Shared domain module designed for both `cobot2_isaac` offline conversion and future `cobot2`
`cobot2_control` runtime integration (zero `rclpy`, `omni.*`, or `torch` dependencies).

Conventions:
  - `tcp_pose` rows: `[x_m, y_m, z_m, A_rad, B_rad, C_rad]` (Doosan intrinsic ZYZ Euler in `base_link`).
  - `delta_tcp` actions: `[dx_m, dy_m, dz_m, rx_rad, ry_rad, rz_rad, rg2_finger_joint_rad]`, where
    `[rx, ry, rz] = rotvec(R_{t+1} @ R_t^T)` avoids Euler wrap/gimbal discontinuity at `B=0/180 deg`.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

ActionSpace = Literal["abs_q", "delta_q", "delta_tcp", "delta_tcp_local"]

VALID_ACTION_SPACES: tuple[str, ...] = ("abs_q", "delta_q", "delta_tcp", "delta_tcp_local")

ABS_Q_NAMES: tuple[str, ...] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "rg2_finger_joint",
)

DELTA_Q_NAMES: tuple[str, ...] = (
    "dj1_rad",
    "dj2_rad",
    "dj3_rad",
    "dj4_rad",
    "dj5_rad",
    "dj6_rad",
    "rg2_finger_joint",
)

DELTA_TCP_NAMES: tuple[str, ...] = (
    "dx_m",
    "dy_m",
    "dz_m",
    "drx_rad",
    "dry_rad",
    "drz_rad",
    "rg2_finger_joint",
)

DELTA_TCP_LOCAL_NAMES: tuple[str, ...] = (
    "dx_tcp_m",
    "dy_tcp_m",
    "dz_tcp_m",
    "drx_tcp_rad",
    "dry_tcp_rad",
    "drz_tcp_rad",
    "rg2_finger_joint",
)


def action_names_for(space: str) -> tuple[str, ...]:
    s = str(space).strip().lower()
    if s == "abs_q":
        return ABS_Q_NAMES
    if s == "delta_q":
        return DELTA_Q_NAMES
    if s == "delta_tcp":
        return DELTA_TCP_NAMES
    if s == "delta_tcp_local":
        return DELTA_TCP_LOCAL_NAMES
    raise ValueError(f"Unsupported action_space={space!r}; expected one of {VALID_ACTION_SPACES}")


def zyz_rad_to_rotmat(a: float, b: float, c: float) -> np.ndarray:
    """Intrinsic ZYZ Euler angles [rad] -> 3x3 rotation matrix."""
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    return np.array([
        [ca * cb * cc - sa * sc, -ca * cb * sc - sa * cc, ca * sb],
        [sa * cb * cc + ca * sc, -sa * cb * sc + ca * cc, sa * sb],
        [-sb * cc,               sb * sc,                cb],
    ], dtype=np.float64)


def rotmat_to_zyz_rad(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 rotation matrix -> intrinsic ZYZ Euler angles `(A, B, C)` [rad]."""
    cb = float(np.clip(R[2, 2], -1.0, 1.0))
    b = math.acos(cb)
    sb = math.sin(b)
    if abs(sb) < 1e-8:
        if cb > 0.0:
            return math.atan2(float(R[1, 0]), float(R[0, 0])), 0.0, 0.0
        return math.atan2(float(-R[1, 0]), float(-R[0, 0])), math.pi, 0.0
    a = math.atan2(float(R[1, 2]), float(R[0, 2]))
    c = math.atan2(float(R[2, 1]), float(-R[2, 0]))
    return a, b, c


def rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    """Axis-angle rotation vector [rad] -> 3x3 rotation matrix (Rodrigues formula)."""
    v = np.asarray(rv, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = v / theta
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> axis-angle rotation vector [rad] in [0, pi]."""
    cos_val = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_val)
    skew = 0.5 * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ], dtype=np.float64)
    sin_norm = float(np.linalg.norm(skew))
    if theta < 1e-9 or sin_norm < 1e-9:
        if cos_val < 0.0:
            # At theta == pi: R + I = 2 k k^T, so the largest-diagonal column is parallel to signed k.
            S = R + np.eye(3, dtype=np.float64)
            col = S[:, int(np.argmax(np.diag(S)))]
            nrm = float(np.linalg.norm(col))
            axis = (col / nrm) if nrm > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return axis * math.pi
        return np.zeros(3, dtype=np.float64)
    return (skew / sin_norm) * theta


def compute_delta_tcp6(pose_cur: np.ndarray, pose_next: np.ndarray) -> np.ndarray:
    """Compute base-frame SE(3) delta `[dx, dy, dz, rx, ry, rz]` from two ZYZ poses."""
    dp = np.asarray(pose_next[:3], dtype=np.float64) - np.asarray(pose_cur[:3], dtype=np.float64)
    R_cur = zyz_rad_to_rotmat(float(pose_cur[3]), float(pose_cur[4]), float(pose_cur[5]))
    R_nxt = zyz_rad_to_rotmat(float(pose_next[3]), float(pose_next[4]), float(pose_next[5]))
    R_delta = R_nxt @ R_cur.T
    rv = rotmat_to_rotvec(R_delta)
    return np.concatenate([dp, rv]).astype(np.float64)


def apply_delta_tcp_to_pose(
    p_cur: np.ndarray,
    R_cur: np.ndarray,
    delta_tcp6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose base-frame `[dx, dy, dz, rx, ry, rz]` onto `(p_cur, R_cur)`."""
    d = np.asarray(delta_tcp6, dtype=np.float64)
    p_des = np.asarray(p_cur, dtype=np.float64) + d[:3]
    R_des = rotvec_to_rotmat(d[3:6]) @ np.asarray(R_cur, dtype=np.float64)
    return p_des, R_des


def compute_delta_tcp_local6(pose_cur: np.ndarray, pose_next: np.ndarray) -> np.ndarray:
    """Compute TCP-local SE(3) delta `[dx_t, dy_t, dz_t, rx_t, ry_t, rz_t]` matching `target_vec7`."""
    dp_base = np.asarray(pose_next[:3], dtype=np.float64) - np.asarray(pose_cur[:3], dtype=np.float64)
    R_cur = zyz_rad_to_rotmat(float(pose_cur[3]), float(pose_cur[4]), float(pose_cur[5]))
    R_nxt = zyz_rad_to_rotmat(float(pose_next[3]), float(pose_next[4]), float(pose_next[5]))
    dp_local = R_cur.T @ dp_base
    R_delta_local = R_cur.T @ R_nxt
    rv_local = rotmat_to_rotvec(R_delta_local)
    return np.concatenate([dp_local, rv_local]).astype(np.float64)


def apply_delta_tcp_local_to_pose(
    p_cur: np.ndarray,
    R_cur: np.ndarray,
    delta_tcp_local6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose TCP-local `[dx_t, dy_t, dz_t, rx_t, ry_t, rz_t]` onto `(p_cur, R_cur)`."""
    d = np.asarray(delta_tcp_local6, dtype=np.float64)
    R0 = np.asarray(R_cur, dtype=np.float64)
    p_des = np.asarray(p_cur, dtype=np.float64) + R0 @ d[:3]
    R_des = R0 @ rotvec_to_rotmat(d[3:6])
    return p_des, R_des


def compute_actions(
    state_q7: np.ndarray,
    tcp_pose6_zyz: np.ndarray,
    action_space: str = "abs_q",
) -> np.ndarray:
    """Build `(T, 7)` action array from `(T, 7)` states and `(T, 6)` Doosan ZYZ TCP poses."""
    space = str(action_space).strip().lower()
    st = np.asarray(state_q7, dtype=np.float32)
    T = int(st.shape[0])
    if T == 0:
        return np.zeros((0, 7), dtype=np.float32)

    if space == "abs_q":
        return np.vstack([st[1:], st[-1:]]).astype(np.float32)

    if space == "delta_q":
        dq = np.zeros((T, 7), dtype=np.float32)
        if T > 1:
            dq[:-1, :6] = st[1:, :6] - st[:-1, :6]
            dq[:-1, 6] = st[1:, 6]
        dq[-1, 6] = st[-1, 6]
        return dq

    if space in ("delta_tcp", "delta_tcp_local"):
        tcp = np.asarray(tcp_pose6_zyz, dtype=np.float64)
        if tcp.shape[0] != T or tcp.shape[1] < 6:
            raise ValueError(f"{space} requires tcp_pose shape ({T}, 6), got {tcp.shape}")
        if not np.all(np.isfinite(tcp[:, :6])):
            raise ValueError(f"Non-finite tcp_pose encountered during {space} encoding")
        encoder = compute_delta_tcp_local6 if space == "delta_tcp_local" else compute_delta_tcp6
        out = np.zeros((T, 7), dtype=np.float32)
        for i in range(T - 1):
            out[i, :6] = encoder(tcp[i], tcp[i + 1]).astype(np.float32)
            out[i, 6] = st[i + 1, 6]
        out[-1, 6] = st[-1, 6]
        return out

    raise ValueError(f"Unsupported action_space={action_space!r}; expected one of {VALID_ACTION_SPACES}")
