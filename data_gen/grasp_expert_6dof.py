"""Privileged geometric 6-DoF grasp expert for Isaac Sim demo generation (harness-only).

Uses live object poses (`pos_m`, `quat_xyzw`) published strictly by the simulator harness
(`/sim/debug/object_states`) to synthesize collision-aware 6-DoF `GraspTarget` messages
compatible with `cobot2_control/planners.py#compute_pick_plan` (`+Z = approach`, `+Y = closing`).

Core robot nodes and student policies never import or see this module (Sim-to-Real boundary).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ObjectGeomSpec:
    width_mm: float
    height_mm: float
    spawn_major_yaw_deg: float
    spawn_quat_xyzw: tuple[float, float, float, float]
    grasp_z_above_floor_mm: float
    max_tilt_deg: float
    mode: str = "center"  # "center" | "symmetric" | "mug_rim"
    rim_radius_mm: float = 0.0
    closing_along_major: bool = False
    side_width_mm: float = 0.0
    side_grasp_z_mm: float = 0.0


# Grounded in measured YCB world mesh OBBs from configs/scenes/assistive_room_pbr.yaml
OBJECT_GEOM_SPECS: dict[str, ObjectGeomSpec] = {
    "banana": ObjectGeomSpec(
        width_mm=34.0,
        height_mm=74.1,
        spawn_major_yaw_deg=66.1,
        spawn_quat_xyzw=(0.0, 0.0, 0.5373, 0.84339),
        grasp_z_above_floor_mm=30.0,
        max_tilt_deg=22.0,
        mode="center",
        side_width_mm=34.0,
        side_grasp_z_mm=30.0,
    ),
    "tomato_soup_can": ObjectGeomSpec(
        width_mm=67.7,
        height_mm=101.9,
        spawn_major_yaw_deg=89.4,
        spawn_quat_xyzw=(-0.70106, 0.0923, -0.0923, 0.70106),
        grasp_z_above_floor_mm=68.0,
        max_tilt_deg=8.0,
        mode="symmetric",
        side_width_mm=67.7,
        side_grasp_z_mm=52.0,
    ),
    "pudding_box": ObjectGeomSpec(
        width_mm=86.0,
        height_mm=38.5,
        spawn_major_yaw_deg=167.4,
        spawn_quat_xyzw=(0.0, 0.0, -0.15643, 0.98769),
        grasp_z_above_floor_mm=14.0,
        max_tilt_deg=5.0,
        mode="center",
        side_width_mm=86.0,
        side_grasp_z_mm=20.0,
    ),
    "mug": ObjectGeomSpec(
        width_mm=14.0,
        height_mm=81.3,
        spawn_major_yaw_deg=-142.7,
        spawn_quat_xyzw=(-0.67438, -0.21263, 0.21263, 0.67438),
        grasp_z_above_floor_mm=68.0,
        max_tilt_deg=20.0,
        mode="mug_rim",
        rim_radius_mm=38.0,
        side_width_mm=82.0,
        side_grasp_z_mm=44.0,
    ),
    "mustard_bottle": ObjectGeomSpec(
        width_mm=58.2,
        height_mm=191.3,
        spawn_major_yaw_deg=-160.5,
        spawn_quat_xyzw=(-0.6984, -0.11062, 0.11062, 0.6984),
        grasp_z_above_floor_mm=115.0,
        max_tilt_deg=28.0,
        mode="center",
        side_width_mm=58.2,
        side_grasp_z_mm=96.0,
    ),
    "large_marker": ObjectGeomSpec(
        width_mm=19.3,
        height_mm=19.5,
        spawn_major_yaw_deg=162.4,
        spawn_quat_xyzw=(0.0, 0.0, 0.58779, 0.80902),
        grasp_z_above_floor_mm=10.0,
        max_tilt_deg=10.0,
        mode="center",
        side_width_mm=19.3,
        side_grasp_z_mm=12.0,
    ),
    "cracker_box": ObjectGeomSpec(
        width_mm=72.4,
        height_mm=213.4,
        spawn_major_yaw_deg=-167.0,
        spawn_quat_xyzw=(-0.70184, -0.08617, 0.08617, 0.70184),
        grasp_z_above_floor_mm=130.0,
        max_tilt_deg=28.0,
        mode="center",
        side_width_mm=72.4,
        side_grasp_z_mm=106.0,
    ),
}


@dataclass(frozen=True)
class GraspCandidate6DoF:
    pos_base_m: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    width_m: float
    height_m: float
    grasp_z_m: float
    approach_distance_m: float
    tilt_deg: float
    label: str
    style: str = "top"
    score: float = 100.0


def _world_yaw_delta_rad(cur_quat_xyzw: tuple[float, float, float, float], ref_quat_xyzw: tuple[float, float, float, float]) -> float:
    """Extract world Z rotation delta from `ref` orientation to `cur` orientation."""
    R_cur = Rotation.from_quat(list(cur_quat_xyzw)).as_matrix()
    R_ref = Rotation.from_quat(list(ref_quat_xyzw)).as_matrix()
    R_delta = R_cur @ R_ref.T
    # Project delta onto XY plane (object X' = R_delta @ [1, 0, 0])
    v = R_delta @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return float(math.atan2(v[1], v[0]))


def _build_grasp_rotmat(approach_axis: np.ndarray, closing_hint: np.ndarray) -> np.ndarray:
    """Construct right-handed grasp frame `[x, y, z]` where `z=approach`, `y=closing`."""
    z_ax = np.asarray(approach_axis, dtype=np.float64)
    z_ax = z_ax / max(1e-9, float(np.linalg.norm(z_ax)))
    y_h = np.asarray(closing_hint, dtype=np.float64)
    y_ax = y_h - float(np.dot(y_h, z_ax)) * z_ax
    if float(np.linalg.norm(y_ax)) < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, z_ax))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        y_ax = fallback - float(np.dot(fallback, z_ax)) * z_ax
    y_ax = y_ax / float(np.linalg.norm(y_ax))
    x_ax = np.cross(y_ax, z_ax)
    x_ax = x_ax / float(np.linalg.norm(x_ax))
    return np.column_stack([x_ax, y_ax, z_ax])


def sample_6dof_grasp(
    name: str,
    obj_pos_m: tuple[float, float, float],
    obj_quat_xyzw: tuple[float, float, float, float],
    *,
    floor_z_m: float = 0.099,
    support_z_m: Optional[float] = None,
    floor_gap_m: float = 0.008,
    pad_half_width_m: float = 0.014,
    style: str = "top",  # "top" | "oblique" | "side"
    max_tilt_deg: float = 28.0,
    force_tilt_deg: Optional[float] = None,
    azimuth_jitter_deg: float = 0.0,
    approach_distance_m: float = 0.115,
    rng: Optional[random.Random] = None,
) -> GraspCandidate6DoF:
    """Generate a collision-aware 6-DoF grasp candidate (`top` / `oblique` / `side`)."""
    if name not in OBJECT_GEOM_SPECS:
        raise KeyError(f"Unknown object spec: {name!r} (known: {sorted(OBJECT_GEOM_SPECS)})")
    spec = OBJECT_GEOM_SPECS[name]
    r = rng if rng is not None else random.Random(0)
    sup_z = float(floor_z_m if support_z_m is None else support_z_m)

    # Track live world orientation relative to spawn OBB
    dyaw_rad = _world_yaw_delta_rad(obj_quat_xyzw, spec.spawn_quat_xyzw)
    major_yaw_rad = math.radians(spec.spawn_major_yaw_deg) + dyaw_rad
    pos = np.asarray(obj_pos_m, dtype=np.float64).copy()

    if style == "side":
        # Radial-horizontal approach with bounded azimuth jitter (preserves M0609 IK & drawer clearance)
        tilt_deg = float(force_tilt_deg) if force_tilt_deg is not None else r.uniform(76.0, 86.0)
        tilt_deg = max(72.0, min(89.0, tilt_deg))
        tilt_rad = math.radians(tilt_deg)
        az_jit = math.radians(r.uniform(-azimuth_jitter_deg, azimuth_jitter_deg)) if azimuth_jitter_deg > 0.0 else 0.0
        az = math.atan2(pos[1], max(0.15, pos[0])) + az_jit
        approach_axis = np.array([
            math.sin(tilt_rad) * math.cos(az),
            math.sin(tilt_rad) * math.sin(az),
            -math.cos(tilt_rad),
        ], dtype=np.float64)
        closing_hint = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        grasp_pos = pos.copy()
        eff_width_mm = spec.side_width_mm if spec.side_width_mm > 0.0 else spec.width_mm
        grasp_z_m = sup_z + (spec.side_grasp_z_mm if spec.side_grasp_z_mm > 0.0 else spec.grasp_z_above_floor_mm) * 0.001
        grasp_z_m = max(sup_z + 0.028, grasp_z_m)  # clear lower RG2 jaw housing from support surface
    elif style == "oblique":
        tilt_deg = float(force_tilt_deg) if force_tilt_deg is not None else r.uniform(40.0, 60.0)
        tilt_deg = max(35.0, min(65.0, tilt_deg))
        tilt_rad = math.radians(tilt_deg)
        az_jit = math.radians(r.uniform(-azimuth_jitter_deg, azimuth_jitter_deg)) if azimuth_jitter_deg > 0.0 else 0.0
        az = math.atan2(pos[1], max(0.15, pos[0])) + az_jit
        approach_axis = np.array([
            math.sin(tilt_rad) * math.cos(az),
            math.sin(tilt_rad) * math.sin(az),
            -math.cos(tilt_rad),
        ], dtype=np.float64)
        closing_hint = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        grasp_pos = pos.copy()
        eff_width_mm = spec.side_width_mm if (spec.mode == "mug_rim" and spec.side_width_mm > 0.0) else spec.width_mm
        base_gz = spec.side_grasp_z_mm if spec.side_grasp_z_mm > 0.0 else spec.grasp_z_above_floor_mm
        min_grasp_z_m = sup_z + floor_gap_m + pad_half_width_m * abs(math.sin(tilt_rad))
        grasp_z_m = max(min_grasp_z_m, sup_z + base_gz * 0.001)
    else:
        eff_max_tilt = min(float(max_tilt_deg), float(spec.max_tilt_deg))
        tilt_deg = float(force_tilt_deg) if force_tilt_deg is not None else r.uniform(0.0, eff_max_tilt)
        tilt_deg = max(0.0, min(eff_max_tilt, tilt_deg))
        tilt_rad = math.radians(tilt_deg)
        eff_width_mm = spec.width_mm

        if spec.mode == "symmetric":
            close_yaw = r.uniform(0.0, math.pi)
            closing_hint = np.array([math.cos(close_yaw), math.sin(close_yaw), 0.0], dtype=np.float64)
            az = math.atan2(-pos[1], -pos[0]) + r.uniform(-0.7, 0.7)
            approach_axis = np.array([
                -math.sin(tilt_rad) * math.cos(az),
                -math.sin(tilt_rad) * math.sin(az),
                -math.cos(tilt_rad),
            ], dtype=np.float64)
            grasp_pos = pos.copy()
        elif spec.mode == "mug_rim":
            side = r.choice([-1.0, 1.0])
            rim_yaw = major_yaw_rad + side * (math.pi * 0.5)
            radial = np.array([math.cos(rim_yaw), math.sin(rim_yaw), 0.0], dtype=np.float64)
            grasp_pos = pos + (spec.rim_radius_mm * 0.001) * radial
            closing_hint = radial
            approach_axis = np.array([
                -math.sin(tilt_rad) * radial[0],
                -math.sin(tilt_rad) * radial[1],
                -math.cos(tilt_rad),
            ], dtype=np.float64)
        else:
            close_yaw = major_yaw_rad if spec.closing_along_major else (major_yaw_rad + math.pi * 0.5)
            closing_hint = np.array([math.cos(close_yaw), math.sin(close_yaw), 0.0], dtype=np.float64)
            tilt_sign = r.choice([-1.0, 1.0])
            t_dir = np.array([math.cos(major_yaw_rad), math.sin(major_yaw_rad), 0.0], dtype=np.float64) * tilt_sign
            approach_axis = np.array([
                math.sin(tilt_rad) * t_dir[0],
                math.sin(tilt_rad) * t_dir[1],
                -math.cos(tilt_rad),
            ], dtype=np.float64)
            grasp_pos = pos.copy()

        min_grasp_z_m = sup_z + floor_gap_m + pad_half_width_m * abs(math.sin(tilt_rad))
        grasp_z_m = max(min_grasp_z_m, sup_z + spec.grasp_z_above_floor_mm * 0.001)

    top_z_m = sup_z + spec.height_mm * 0.001
    grasp_pos[2] = top_z_m

    R_grasp = _build_grasp_rotmat(approach_axis, closing_hint)
    q = Rotation.from_matrix(R_grasp).as_quat()
    return GraspCandidate6DoF(
        pos_base_m=(float(grasp_pos[0]), float(grasp_pos[1]), float(grasp_pos[2])),
        quat_xyzw=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
        width_m=float(eff_width_mm) * 0.001,
        height_m=float(top_z_m - floor_z_m),
        grasp_z_m=float(grasp_z_m),
        approach_distance_m=float(approach_distance_m),
        tilt_deg=round(tilt_deg, 2),
        label=name,
        style=style,
    )


# Physical fixed rotation from Doosan `link_6` TCP to `rg2_base_link` (`+Z=approach, +Y=closing`).
# Matches `cobot2_control/m0609_arm.py#R_LINK6_TO_RG2`: `grasp_pose` is expressed in RG2 frame
# (converted via `@ R_LINK6_TO_RG2.T`), whereas `destination_pose` is directly in `link_6` TCP frame.
R_LINK6_TO_RG2 = (
    Rotation.from_euler("xyz", [math.pi, -0.5 * math.pi, 0.0]).as_matrix()
    @ Rotation.from_euler("xyz", [0.5 * math.pi, 0.0, 0.5 * math.pi]).as_matrix()
)


def upright_side_dest_quat_xyzw(
    dest_xy_m: tuple[float, float],
    tilt_deg: float = 84.0,
    *,
    flip_jaw_180: bool = False,
) -> tuple[float, float, float, float]:
    """Compute a radial destination **TCP (`link_6`)** quaternion for `side` or `oblique` placements.

    Applies `R_LINK6_TO_RG2.T` so the physical RG2 jaws stay horizontal (`z=0`) during transport & release,
    matching the frame produced by `cobot2_control/m0609_arm.py#grasp_quat_to_doosan_zyz`.
    """
    dx, dy = float(dest_xy_m[0]), float(dest_xy_m[1])
    az = math.atan2(dy, max(0.15, dx))
    th = math.radians(max(35.0, min(89.0, float(tilt_deg))))
    approach = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), -math.cos(th)], dtype=np.float64)
    closing = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
    R_grasp = _build_grasp_rotmat(approach, closing)
    if flip_jaw_180:
        R_grasp = R_grasp @ np.diag([-1.0, -1.0, 1.0])
    R_tcp = R_grasp @ R_LINK6_TO_RG2.T
    q = Rotation.from_matrix(R_tcp).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
