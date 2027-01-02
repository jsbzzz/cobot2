"""Shared pure-NumPy safety wrapper converting policy `ΔTCP 6D + rg2` actions to safe joint targets.

Designed to live unchanged in BOTH:
  - `cobot2_isaac` offline/sim evaluation (`sim/kinematics.py` `M0609Kinematics`), and
  - `cobot2` `cobot2_control` (`ControllerType.SERVO_STREAM` slot after upstream merge).

Zero `rclpy`, `omni.*`, or `torch` dependencies. Any kinematics object providing:
  `fk_tcp(q_rad) -> (4, 4)`, `jacobian_tcp(q_rad) -> ((4, 4), (6, 6))`,
  `lower_limits: (6,)`, `upper_limits: (6,)` satisfies the `KinematicsProtocol`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

from data_gen.action_space import (
    apply_delta_tcp_local_to_pose,
    apply_delta_tcp_to_pose,
    rotmat_to_rotvec,
)


class KinematicsProtocol(Protocol):
    lower_limits: np.ndarray
    upper_limits: np.ndarray

    def fk_tcp(self, q_rad: np.ndarray) -> np.ndarray: ...

    def jacobian_tcp(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class ServoSafetyConfig:
    """Safety envelope & adaptive singularity damping for 10 Hz `ΔTCP 6D` servoing."""

    max_lin_step_m: float = 0.025       # 25 mm / tick (= 250 mm/s @ 10 Hz)
    max_rot_step_rad: float = 0.25      # ~14.3 deg / tick
    max_joint_step_rad: float = 0.20    # ~11.5 deg / tick
    workspace_min_m: tuple[float, float, float] = (0.12, -0.65, 0.031)
    workspace_max_m: tuple[float, float, float] = (0.78, 0.65, 0.75)
    # Base-centered radial workspace envelope (supports full 360-deg azimuth including rear scenes)
    use_radial_workspace: bool = True
    workspace_min_radius_m: float = 0.12
    workspace_max_radius_m: float = 0.78
    workspace_min_z_m: float = 0.031
    workspace_max_z_m: float = 0.75
    damping_nominal: float = 0.02
    damping_singular: float = 0.12
    j5_singularity_rad: float = 0.18    # ~10.3 deg: ramp damping smoothly below this
    manip_singularity_thresh: float = 0.015
    ik_iters: int = 12
    ik_pos_tol_m: float = 2e-4
    ik_rot_tol_rad: float = 2e-3
    rg2_min_rad: float = -0.5585        # fully open
    rg2_max_rad: float = 0.8497         # real RG2 full close (~1.2 mm)
    max_rg2_step_rad: float = 0.06      # ~0.567 rad/s @ 10 Hz
    max_rg2_squeeze_rad: float | None = None  # optional cap above rg2_actual_rad (models RG2 force-limited grip)
    action_frame: str = "base"          # "base" (legacy delta_tcp) | "tcp_local" (delta_tcp_local)


@dataclass(frozen=True)
class DeltaTcpSafetyResult:
    """Single-tick safe joint command and internal diagnostics."""

    q_cmd_rad: np.ndarray
    rg2_cmd_rad: float
    p_target_m: np.ndarray
    R_target: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    manipulability: float
    damping_used: float
    clamped_flags: tuple[str, ...]
    ok: bool
    reason: str = ""


class DeltaTcpSafetyWrapper:
    """Applies step/workspace clamps + adaptive DLS IK around `q_actual_rad` each policy tick."""

    def __init__(self, kin: KinematicsProtocol, cfg: ServoSafetyConfig = ServoSafetyConfig()) -> None:
        self.kin = kin
        self.cfg = cfg
        self._last_rg2_cmd: float | None = None
        self._eye6 = np.eye(6, dtype=np.float64)

    def reset(self, rg2_init_rad: float | None = None) -> None:
        """Reset internal gripper rate-limit memory cleanly between episodes."""
        self._last_rg2_cmd = float(rg2_init_rad) if rg2_init_rad is not None else None

    def _adaptive_damping(self, q_rad: np.ndarray, J: np.ndarray) -> tuple[float, float, bool]:
        """Compute manipulability and adaptive DLS lambda near `j5 = 0` or kinematic singularities."""
        jjt = J @ J.T
        det_val = float(np.linalg.det(jjt))
        manip = math.sqrt(max(0.0, det_val))
        j5_abs = abs(math.sin(float(q_rad[4])))
        s_j5 = 1.0 - min(1.0, j5_abs / max(1e-6, self.cfg.j5_singularity_rad))
        s_man = 1.0 - min(1.0, manip / max(1e-6, self.cfg.manip_singularity_thresh))
        alpha = max(s_j5, s_man)
        lam = self.cfg.damping_nominal + alpha * (self.cfg.damping_singular - self.cfg.damping_nominal)
        return manip, lam, (alpha > 0.0)

    def step(
        self,
        action7: np.ndarray,
        q_actual_rad: np.ndarray,
        rg2_actual_rad: float,
        *,
        min_z_override_m: float | None = None,
    ) -> DeltaTcpSafetyResult:
        """Convert `[dx, dy, dz, rx, ry, rz, rg2_target]` into a safe joint target."""
        q_act = np.asarray(q_actual_rad, dtype=np.float64)
        a = np.asarray(action7, dtype=np.float64)
        T_act = self.kin.fk_tcp(q_act)
        rg2_ref = float(rg2_actual_rad) if self._last_rg2_cmd is None else self._last_rg2_cmd

        if a.shape[0] < 7 or not np.all(np.isfinite(a[:7])) or not np.all(np.isfinite(q_act[:6])) or not math.isfinite(rg2_actual_rad):
            return DeltaTcpSafetyResult(
                q_cmd_rad=q_act[:6].copy(),
                rg2_cmd_rad=float(rg2_actual_rad) if math.isfinite(rg2_actual_rad) else 0.0,
                p_target_m=T_act[:3, 3].copy(),
                R_target=T_act[:3, :3].copy(),
                pos_err_m=0.0,
                rot_err_rad=0.0,
                manipulability=0.0,
                damping_used=self.cfg.damping_singular,
                clamped_flags=("NON_FINITE_HOLD",),
                ok=False,
                reason="NON_FINITE_ACTION",
            )

        flags: list[str] = []
        dp = a[:3].copy()
        drv = a[3:6].copy()

        dp_norm = float(np.linalg.norm(dp))
        if dp_norm > self.cfg.max_lin_step_m:
            dp *= self.cfg.max_lin_step_m / dp_norm
            flags.append("LIN_CLAMP")

        drv_norm = float(np.linalg.norm(drv))
        if drv_norm > self.cfg.max_rot_step_rad:
            drv *= self.cfg.max_rot_step_rad / drv_norm
            flags.append("ROT_CLAMP")

        if self.cfg.action_frame == "tcp_local":
            p_des, R_des = apply_delta_tcp_local_to_pose(T_act[:3, 3], T_act[:3, :3], np.concatenate([dp, drv]))
        elif self.cfg.action_frame == "base":
            p_des, R_des = apply_delta_tcp_to_pose(T_act[:3, 3], T_act[:3, :3], np.concatenate([dp, drv]))
        else:
            raise ValueError(f"Unsupported action_frame={self.cfg.action_frame!r}; expected 'base' or 'tcp_local'")

        if self.cfg.use_radial_workspace:
            p_clamped = p_des.copy()
            r_xy = math.hypot(float(p_clamped[0]), float(p_clamped[1]))
            if r_xy < self.cfg.workspace_min_radius_m:
                if r_xy < 1e-6:
                    p_clamped[0] = self.cfg.workspace_min_radius_m
                    p_clamped[1] = 0.0
                else:
                    s = self.cfg.workspace_min_radius_m / r_xy
                    p_clamped[0] *= s
                    p_clamped[1] *= s
            elif r_xy > self.cfg.workspace_max_radius_m:
                s = self.cfg.workspace_max_radius_m / r_xy
                p_clamped[0] *= s
                p_clamped[1] *= s
            eff_min_z = self.cfg.workspace_min_z_m
            if min_z_override_m is not None and math.isfinite(float(min_z_override_m)):
                eff_min_z = max(eff_min_z, float(min_z_override_m))
            p_clamped[2] = float(np.clip(p_clamped[2], eff_min_z, self.cfg.workspace_max_z_m))
        else:
            lo = np.asarray(self.cfg.workspace_min_m, dtype=np.float64)
            if min_z_override_m is not None and math.isfinite(float(min_z_override_m)):
                lo = lo.copy()
                lo[2] = max(float(lo[2]), float(min_z_override_m))
            hi = np.asarray(self.cfg.workspace_max_m, dtype=np.float64)
            p_clamped = np.clip(p_des, lo, hi)
        if not np.allclose(p_clamped, p_des, atol=1e-9):
            if min_z_override_m is not None and p_des[2] < float(min_z_override_m) - 1e-9:
                flags.append("SURFACE_Z_CLAMP")
            flags.append("WORKSPACE_CLAMP")
        p_des = p_clamped

        # Warm-started adaptive DLS IK from measured joint state (prevents integral drift)
        q = np.clip(q_act[:6].copy(), self.kin.lower_limits, self.kin.upper_limits)
        damping_used = self.cfg.damping_nominal
        manip = 0.0
        pos_err = 0.0
        rot_err = 0.0
        damped_flagged = False

        for _ in range(max(1, int(self.cfg.ik_iters))):
            T_cur, J = self.kin.jacobian_tcp(q)
            e_pos = p_des - T_cur[:3, 3]
            e_rot = rotmat_to_rotvec(R_des @ T_cur[:3, :3].T)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            manip, lam, is_sing = self._adaptive_damping(q, J)
            damping_used = max(damping_used, lam)
            if is_sing and not damped_flagged:
                flags.append("SINGULARITY_DAMPED")
                damped_flagged = True
            if pos_err <= self.cfg.ik_pos_tol_m and rot_err <= self.cfg.ik_rot_tol_rad:
                break
            err = np.concatenate([e_pos, e_rot])
            jjt = J @ J.T + (lam * lam) * self._eye6
            dq_iter = J.T @ np.linalg.solve(jjt, err)
            max_i = float(np.max(np.abs(dq_iter)))
            if max_i > self.cfg.max_joint_step_rad:
                dq_iter *= self.cfg.max_joint_step_rad / max_i
            q = np.clip(q + dq_iter, self.kin.lower_limits, self.kin.upper_limits)

        # Final per-tick joint step limit relative to measured q_actual
        dq_total = q - q_act[:6]
        max_dq = float(np.max(np.abs(dq_total)))
        if max_dq > self.cfg.max_joint_step_rad:
            dq_total *= self.cfg.max_joint_step_rad / max_dq
            q = np.clip(q_act[:6] + dq_total, self.kin.lower_limits, self.kin.upper_limits)
            flags.append("JOINT_STEP_CLAMP")

        T_final = self.kin.fk_tcp(q)
        pos_err = float(np.linalg.norm(p_des - T_final[:3, 3]))
        rot_err = float(np.linalg.norm(rotmat_to_rotvec(R_des @ T_final[:3, :3].T)))

        rg2_tgt = float(np.clip(a[6], self.cfg.rg2_min_rad, self.cfg.rg2_max_rad))
        rg2_delta = rg2_tgt - rg2_ref
        if abs(rg2_delta) > self.cfg.max_rg2_step_rad:
            rg2_cmd = rg2_ref + math.copysign(self.cfg.max_rg2_step_rad, rg2_delta)
            flags.append("RG2_RATE_CLAMP")
        else:
            rg2_cmd = rg2_tgt
        # Force-limited RG2 invariant: prevent unbounded position-PD crush once fingers stall on object
        if self.cfg.max_rg2_squeeze_rad is not None and self.cfg.max_rg2_squeeze_rad > 0.0:
            max_allowed = float(rg2_actual_rad) + float(self.cfg.max_rg2_squeeze_rad)
            if rg2_cmd > max_allowed:
                rg2_cmd = max_allowed
                flags.append("RG2_SQUEEZE_CLAMP")
        self._last_rg2_cmd = rg2_cmd

        return DeltaTcpSafetyResult(
            q_cmd_rad=q,
            rg2_cmd_rad=rg2_cmd,
            p_target_m=p_des,
            R_target=R_des,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            manipulability=manip,
            damping_used=damping_used,
            clamped_flags=tuple(flags),
            ok=True,
        )
