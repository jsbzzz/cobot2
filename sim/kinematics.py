"""Pure-NumPy URDF Forward/Inverse Kinematics for Doosan M0609 + OnRobot RG2.

ROS-free and Isaac-free so it runs identically under Python 3.11 (Isaac Sim)
and Python 3.12 (ROS 2 Jazzy adapters / unit tests).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")

# RG2 gripper mimic multipliers relative to rg2_finger_joint (from URDF)
RG2_MIMIC_MAP: dict[str, float] = {
    "rg2_finger_joint": 1.0,
    "rg2_left_inner_knuckle_joint": -1.0,
    "rg2_left_inner_finger_joint": 1.0,
    "rg2_right_outer_knuckle_joint": -1.0,
    "rg2_right_inner_knuckle_joint": -1.0,
    "rg2_right_inner_finger_joint": 1.0,
}

# Verified RG2 joint limits [rad] and opening width bounds [m]
RG2_Q_OPEN_RAD = -0.558505   # -32 deg -> ~0.110 m open
RG2_Q_CLOSED_RAD = 0.785398  # +45 deg -> ~0.000 m closed
RG2_MAX_WIDTH_M = 0.110


def _rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


def _make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _rotmat_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Orientation error vector in world/base frame (approx axis-angle from R_cur to R_des)."""
    R_err = R_des @ R_cur.T
    # Skew-symmetric extraction is smooth and accurate for small/moderate errors
    skew = 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])
    sin_norm = float(np.linalg.norm(skew))
    cos_val = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
    angle = math.atan2(sin_norm, cos_val)
    if sin_norm < 1e-8:
        if cos_val < 0.0:
            # 180-deg flip fallback: pick largest diagonal axis of R_err + I
            diag = np.maximum(np.diag(R_err) + 1.0, 0.0)
            k = int(np.argmax(diag))
            axis = np.zeros(3)
            axis[k] = 1.0
            return axis * math.pi
        return np.zeros(3)
    return (skew / sin_norm) * angle


def width_to_rg2_joints(width_m: float) -> dict[str, float]:
    """Map desired RG2 opening width [m] in [0.0, 0.110] to all 6 RG2 joint angles [rad]."""
    w = float(np.clip(width_m, 0.0, RG2_MAX_WIDTH_M))
    ratio = w / RG2_MAX_WIDTH_M  # 1.0 = open, 0.0 = closed
    q_finger = RG2_Q_CLOSED_RAD + ratio * (RG2_Q_OPEN_RAD - RG2_Q_CLOSED_RAD)
    return {name: q_finger * mult for name, mult in RG2_MIMIC_MAP.items()}


def rg2_joint_to_width(q_finger_rad: float) -> float:
    """Invert rg2_finger_joint angle [rad] to approximate RG2 opening width [m]."""
    denom = RG2_Q_OPEN_RAD - RG2_Q_CLOSED_RAD
    ratio = (float(q_finger_rad) - RG2_Q_CLOSED_RAD) / denom
    return float(np.clip(ratio, 0.0, 1.0) * RG2_MAX_WIDTH_M)


@dataclass
class _JointSpec:
    name: str
    joint_type: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class M0609Kinematics:
    """Kinematic chain from base_link -> end_link -> TCP (+Z_tcp = approach).

    Use end_link="link_6", tcp_z_offset_m=0.222 to match Doosan DRCF GripperDA_v2 TCP
    (`posx` ZYZ Euler convention used by cobot2_control/m0609_arm.py).
    Use end_link="rg2_base_link", tcp_z_offset_m=0.215 for direct RG2-aligned doosan_z poses.
    """

    def __init__(
        self,
        urdf_path: str | Path,
        tcp_z_offset_m: float = 0.215,
        end_link: str = "rg2_base_link",
    ):
        self.urdf_path = Path(urdf_path)
        self.tcp_z_offset_m = float(tcp_z_offset_m)
        self.end_link = str(end_link)
        self._chain, self._T_end_tcp = self._parse_chain(
            self.urdf_path, self.tcp_z_offset_m, self.end_link
        )
        self._arm_indices = [i for i, j in enumerate(self._chain) if j.joint_type == "revolute"]
        if len(self._arm_indices) != 6:
            raise ValueError(f"Expected 6 revolute arm joints, got {len(self._arm_indices)}")
        self.lower_limits = np.array([self._chain[i].lower for i in self._arm_indices], dtype=np.float64)
        self.upper_limits = np.array([self._chain[i].upper for i in self._arm_indices], dtype=np.float64)

    @staticmethod
    def _parse_chain(
        urdf_path: Path, tcp_z_offset_m: float, end_link: str
    ) -> tuple[list[_JointSpec], np.ndarray]:
        root = ET.parse(urdf_path).getroot()
        by_child: dict[str, tuple[str, _JointSpec]] = {}
        for j in root.findall("joint"):
            name = j.attrib["name"]
            jtype = j.attrib["type"]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            origin_el = j.find("origin")
            xyz = [float(v) for v in origin_el.attrib.get("xyz", "0 0 0").split()] if origin_el is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in origin_el.attrib.get("rpy", "0 0 0").split()] if origin_el is not None else [0.0, 0.0, 0.0]
            axis_el = j.find("axis")
            axis = np.array([float(v) for v in axis_el.attrib.get("xyz", "0 0 1").split()], dtype=np.float64) if axis_el is not None else np.array([0.0, 0.0, 1.0])
            lim_el = j.find("limit")
            lower = float(lim_el.attrib.get("lower", -2 * math.pi)) if lim_el is not None else -2 * math.pi
            upper = float(lim_el.attrib.get("upper", 2 * math.pi)) if lim_el is not None else 2 * math.pi
            spec = _JointSpec(
                name=name,
                joint_type=jtype,
                T_origin=_make_se3(_rpy_to_rotmat(*rpy), np.array(xyz, dtype=np.float64)),
                axis=axis,
                lower=lower,
                upper=upper,
            )
            by_child[child] = (parent, spec)

        chain: list[_JointSpec] = []
        cur = end_link
        while cur != "base_link":
            if cur not in by_child:
                raise RuntimeError(f"Broken URDF chain at link '{cur}' in {urdf_path}")
            parent, spec = by_child[cur]
            chain.append(spec)
            cur = parent
        chain.reverse()

        T_end_tcp = _make_se3(np.eye(3), np.array([0.0, 0.0, tcp_z_offset_m], dtype=np.float64))
        return chain, T_end_tcp

    def fk_tcp(self, q_rad: np.ndarray) -> np.ndarray:
        """Return 4x4 SE(3) transform T_base_tcp for 6 arm joint angles [rad]."""
        q = np.asarray(q_rad, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        qi = 0
        for spec in self._chain:
            T = T @ spec.T_origin
            if spec.joint_type == "revolute":
                T = T @ _make_se3(_axis_angle_to_rotmat(spec.axis, float(q[qi])), np.zeros(3))
                qi += 1
        return T @ self._T_end_tcp

    def jacobian_tcp(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_base_tcp, J_6x6) geometric Jacobian [linear_vel; angular_vel] in base_link."""
        q = np.asarray(q_rad, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        joint_origins = []
        joint_axes = []
        qi = 0
        for spec in self._chain:
            T = T @ spec.T_origin
            if spec.joint_type == "revolute":
                joint_origins.append(T[:3, 3].copy())
                joint_axes.append(T[:3, :3] @ spec.axis)
                T = T @ _make_se3(_axis_angle_to_rotmat(spec.axis, float(q[qi])), np.zeros(3))
                qi += 1
        T_tcp = T @ self._T_end_tcp
        p_tcp = T_tcp[:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z_i = joint_axes[i]
            p_i = joint_origins[i]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return T_tcp, J

    def ik_tcp(
        self,
        target_pos_m: np.ndarray,
        target_R: np.ndarray,
        q_seed_rad: np.ndarray,
        max_iters: int = 120,
        pos_tol_m: float = 1e-3,
        rot_tol_rad: float = 5e-3,
        damping: float = 0.03,
        step_limit_rad: float = 0.25,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Damped Least-Squares IK for T_base_tcp.

        Returns (q_sol_rad, pos_err_m, rot_err_rad, converged).
        """
        q = np.clip(np.asarray(q_seed_rad, dtype=np.float64).copy(), self.lower_limits, self.upper_limits)
        p_des = np.asarray(target_pos_m, dtype=np.float64)
        R_des = np.asarray(target_R, dtype=np.float64)

        pos_err = float("inf")
        rot_err = float("inf")
        eye6 = np.eye(6, dtype=np.float64)

        for _ in range(max_iters):
            T_cur, J = self.jacobian_tcp(q)
            e_pos = p_des - T_cur[:3, 3]
            e_rot = _rotmat_error_vec(T_cur[:3, :3], R_des)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                return q, pos_err, rot_err, True

            err = np.concatenate([e_pos, e_rot])
            # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            jjt = J @ J.T + (damping ** 2) * eye6
            dq = J.T @ np.linalg.solve(jjt, err)
            max_step = float(np.max(np.abs(dq)))
            if max_step > step_limit_rad:
                dq *= step_limit_rad / max_step
            q = np.clip(q + dq, self.lower_limits, self.upper_limits)

        T_cur = self.fk_tcp(q)
        pos_err = float(np.linalg.norm(p_des - T_cur[:3, 3]))
        rot_err = float(np.linalg.norm(_rotmat_error_vec(T_cur[:3, :3], R_des)))
        return q, pos_err, rot_err, (pos_err <= pos_tol_m and rot_err <= rot_tol_rad)


if __name__ == "__main__":
    urdf = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"
    kin = M0609Kinematics(urdf)
    q_ready = np.radians([0.0, -10.0, 100.0, 0.0, 90.0, 0.0])
    T0 = kin.fk_tcp(q_ready)
    print(f"[FK tabletop_ready] pos={np.round(T0[:3, 3], 4)}, z_axis={np.round(T0[:3, 2], 4)}")

    # Test top-down grasp pose at (0.42, -0.10, 0.12) with yaw=30 deg (doosan_z convention)
    yaw = math.radians(30.0)
    z_tcp = np.array([0.0, 0.0, -1.0])
    y_tcp = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x_tcp = np.cross(y_tcp, z_tcp)
    R_des = np.column_stack([x_tcp, y_tcp, z_tcp])
    p_des = np.array([0.42, -0.10, 0.12])
    q_sol, pe, re, ok = kin.ik_tcp(p_des, R_des, q_ready)
    print(f"[IK test] ok={ok}, pos_err={pe*1000:.3f} mm, rot_err={math.degrees(re):.3f} deg, q_deg={np.round(np.degrees(q_sol), 1)}")
    assert ok, "IK self-test failed!"
    print("[PASS] M0609Kinematics self-test passed.")
