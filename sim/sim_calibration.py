"""Pure-Python Real-to-Sim calibration helpers for Isaac Sim (no Omniverse dependency).

Provides:
  - ``resolve_physics_material_params``: derives table & gripper friction coefficients
    from ``scene_cfg.physics`` overrides, ``robot_cfg.physics_dr_bounds`` midpoints,
    or legacy defaults so non-real profiles remain unchanged.
  - ``CommandDelayBuffer``: fixed-tick FIFO transport-delay buffer modeling controller
    and servo command latency (e.g. measured M0609 20 Hz ``ServojStream`` lag = 170 ms).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

DEFAULT_GRIP_MU: Tuple[float, float] = (1.2, 1.0)
DEFAULT_FLOOR_MU: Tuple[float, float] = (0.65, 0.55)


@dataclass(frozen=True)
class PhysicsMaterialParams:
    """Static and dynamic friction coefficients for gripper pads and tabletop."""

    grip_static_mu: float
    grip_dynamic_mu: float
    floor_static_mu: float
    floor_dynamic_mu: float
    source: str


def _midpoint(bounds: Sequence[float]) -> float:
    if len(bounds) != 2:
        raise ValueError(f"Expected [min, max] friction bounds, got {bounds!r}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo < 0.0 or hi < lo:
        raise ValueError(f"Invalid friction bounds [{lo}, {hi}]")
    return 0.5 * (lo + hi)


def resolve_physics_material_params(
    robot_cfg: Dict[str, Any],
    scene_cfg: Dict[str, Any],
) -> PhysicsMaterialParams:
    """Resolve tabletop and RG2 pad friction from scene overrides or robot DR bounds."""
    s_phys = scene_cfg.get("physics") or {}
    dr = robot_cfg.get("physics_dr_bounds") or {}
    sources = []

    if "grip_mu_static" in s_phys or "grip_mu_kinetic" in s_phys:
        g_s = float(s_phys.get("grip_mu_static", DEFAULT_GRIP_MU[0]))
        g_d = float(s_phys.get("grip_mu_kinetic", DEFAULT_GRIP_MU[1]))
        sources.append("scene.physics.grip")
    elif "rg2_pad_mu" in dr:
        g_mid = _midpoint(dr["rg2_pad_mu"])
        g_s = max(g_mid, DEFAULT_GRIP_MU[0]) if g_mid >= 1.0 else round(g_mid * 1.1, 4)
        g_d = round(min(g_s, g_mid), 4)
        sources.append("robot.physics_dr_bounds.rg2_pad_mu")
    else:
        g_s, g_d = DEFAULT_GRIP_MU
        sources.append("default.grip")

    if "table_mu_static" in s_phys or "table_mu_kinetic" in s_phys:
        f_s = float(s_phys.get("table_mu_static", DEFAULT_FLOOR_MU[0]))
        f_d = float(s_phys.get("table_mu_kinetic", DEFAULT_FLOOR_MU[1]))
        sources.append("scene.physics.table")
    elif "table_mu_static" in dr and "table_mu_kinetic" in dr:
        f_s = round(_midpoint(dr["table_mu_static"]), 4)
        f_d = round(_midpoint(dr["table_mu_kinetic"]), 4)
        sources.append("robot.physics_dr_bounds.table_mu")
    else:
        f_s, f_d = DEFAULT_FLOOR_MU
        sources.append("default.floor")

    if f_d > f_s:
        f_d = f_s
    if g_d > g_s:
        g_d = g_s

    return PhysicsMaterialParams(
        grip_static_mu=g_s,
        grip_dynamic_mu=g_d,
        floor_static_mu=f_s,
        floor_dynamic_mu=f_d,
        source="+".join(sources),
    )


def resolve_arm_delay_seconds(robot_cfg: Dict[str, Any], cli_override_s: float = -1.0) -> float:
    """Return non-negative arm command transport delay in seconds.

    ``cli_override_s < 0`` auto-reads ``robot.arm_dynamics.cmd_to_actual_lag_s`` when present,
    defaulting to ``0.0`` for legacy profiles.
    """
    if float(cli_override_s) >= 0.0:
        return float(cli_override_s)
    arm_dyn = (robot_cfg.get("robot") or {}).get("arm_dynamics") or {}
    val = arm_dyn.get("cmd_to_actual_lag_s")
    if val is None:
        return 0.0
    return max(0.0, float(val))


def compute_arm_delay_ticks(delay_s: float, sim_hz: float) -> int:
    """Convert delay duration (s) to discrete simulation ticks at ``sim_hz``."""
    if delay_s < 0.0 or sim_hz <= 0.0:
        raise ValueError(f"Invalid delay_s={delay_s}, sim_hz={sim_hz}")
    return max(0, int(round(float(delay_s) * float(sim_hz))))


class CommandDelayBuffer:
    """Discrete FIFO command delay line enforcing clean reset semantics."""

    def __init__(self, delay_ticks: int, initial_cmd: Sequence[float]) -> None:
        if delay_ticks < 0:
            raise ValueError(f"delay_ticks must be >= 0, got {delay_ticks}")
        self.delay_ticks = int(delay_ticks)
        init = np.asarray(initial_cmd, dtype=np.float64)
        if init.ndim != 1 or not np.all(np.isfinite(init)):
            raise ValueError(f"initial_cmd must be a finite 1D array, got {initial_cmd!r}")
        self._dim = int(init.shape[0])
        self._buf: Deque[np.ndarray] = deque()
        self.reset(init)

    def reset(self, initial_cmd: Sequence[float]) -> None:
        """Clear buffered commands and prefill with ``initial_cmd`` (zero leakage on reset)."""
        arr = np.asarray(initial_cmd, dtype=np.float64)
        if arr.shape != (self._dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite shape ({self._dim},), got {arr!r}")
        self._buf.clear()
        for _ in range(self.delay_ticks):
            self._buf.append(arr.copy())

    def push_and_pop(self, cmd: Sequence[float]) -> np.ndarray:
        """Enqueue latest command and return the delayed command for the current physics tick."""
        arr = np.asarray(cmd, dtype=np.float64)
        if arr.shape != (self._dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite shape ({self._dim},), got {arr!r}")
        if self.delay_ticks == 0:
            return arr.copy()
        self._buf.append(arr.copy())
        return self._buf.popleft()
