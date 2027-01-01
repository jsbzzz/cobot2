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
    major_axis_span_m: float = 0.0  # object-frame anchor slide along local major axis (m)
    major_axis_offset_m: float = 0.0  # fixed object-frame offset along local major axis (m)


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
        major_axis_span_m=0.016,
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
        major_axis_span_m=0.008,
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
        grasp_z_above_floor_mm=14.0,
        max_tilt_deg=10.0,
        mode="center",
        side_width_mm=19.3,
        side_grasp_z_mm=14.0,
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
    # --- v3 domain expansion (verified via scripts/prepare_v3_simready_usds.py & runs/v3_asset_check/) ---
    "sugar_box": ObjectGeomSpec(
        width_mm=45.1,
        height_mm=176.3,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(-0.70711, 0.0, 0.0, 0.70711),
        grasp_z_above_floor_mm=110.0,
        max_tilt_deg=22.0,
        mode="center",
        side_width_mm=45.1,
        side_grasp_z_mm=88.0,
        major_axis_span_m=0.015,
    ),
    "potted_meat_can": ObjectGeomSpec(
        width_mm=57.6,
        height_mm=83.5,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(-0.70711, 0.0, 0.0, 0.70711),
        grasp_z_above_floor_mm=48.0,
        max_tilt_deg=16.0,
        mode="center",
        side_width_mm=57.6,
        side_grasp_z_mm=42.0,
        major_axis_span_m=0.014,
    ),
    "bowl": ObjectGeomSpec(
        width_mm=14.0,
        height_mm=55.0,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(-0.70711, 0.0, 0.0, 0.70711),
        grasp_z_above_floor_mm=46.0,
        max_tilt_deg=18.0,
        mode="mug_rim",
        rim_radius_mm=72.0,
        side_width_mm=14.0,
        side_grasp_z_mm=46.0,
    ),
    "bleach_cleanser": ObjectGeomSpec(
        width_mm=67.7,
        height_mm=250.6,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(-0.70711, 0.0, 0.0, 0.70711),
        grasp_z_above_floor_mm=140.0,
        max_tilt_deg=24.0,
        mode="center",
        side_width_mm=67.7,
        side_grasp_z_mm=115.0,
        major_axis_span_m=0.012,
    ),
    "bottled_water": ObjectGeomSpec(
        width_mm=68.2,
        height_mm=245.3,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=125.0,
        max_tilt_deg=22.0,
        mode="symmetric",
        side_width_mm=68.2,
        side_grasp_z_mm=118.0,
    ),
    "computer_mouse": ObjectGeomSpec(
        width_mm=63.1,
        height_mm=39.7,
        spawn_major_yaw_deg=90.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=18.0,
        max_tilt_deg=14.0,
        mode="center",
        side_width_mm=63.1,
        side_grasp_z_mm=18.0,
        major_axis_span_m=0.012,
    ),
    "screwdriver_ph2": ObjectGeomSpec(
        width_mm=33.9,
        height_mm=32.4,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=16.0,
        max_tilt_deg=14.0,
        mode="center",
        side_width_mm=33.9,
        side_grasp_z_mm=16.0,
        major_axis_span_m=0.012,
        major_axis_offset_m=-0.055,  # thickest orange handle: x=[-70.5, -23.5] mm
    ),
    "rubber_mallet": ObjectGeomSpec(
        width_mm=32.0,
        height_mm=71.0,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=26.0,
        max_tilt_deg=16.0,
        mode="center",
        side_width_mm=32.0,
        side_grasp_z_mm=26.0,
        major_axis_span_m=0.030,
    ),
    "wrench_adj": ObjectGeomSpec(
        width_mm=55.8,
        height_mm=13.9,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=10.5,
        max_tilt_deg=8.0,
        mode="center",
        side_width_mm=55.8,
        side_grasp_z_mm=10.5,
        major_axis_span_m=0.008,
        major_axis_offset_m=0.068,  # thick steel head: x=[+52.4, +78.6] mm, z=13.8 mm
    ),
    "doughnut": ObjectGeomSpec(
        width_mm=85.5,
        height_mm=34.3,
        spawn_major_yaw_deg=0.0,
        spawn_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        grasp_z_above_floor_mm=16.0,
        max_tilt_deg=14.0,
        mode="symmetric",
        side_width_mm=85.5,
        side_grasp_z_mm=16.0,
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


@dataclass(frozen=True)
class ConeSampleConfig:
    """Parameters for uniform solid-angle 6-DoF cone sampling + safety filters."""

    mode: str = "hybrid"  # "camera_cone" | "world_z_cone" | "hybrid"
    half_angle_deg: float = 22.0
    num_samples: int = 32
    surface_anchor_mode: str = "object_frame"  # "object_frame" | "none"
    anchor_z_jitter_m: float = 0.012
    box_major_span_m: float = 0.018  # offset strictly along object's own major axis (never camera plane)
    mug_rim_azimuth_span_deg: float = 32.0  # angular span along mug's circular rim
    closing_yaw_jitter_deg: float = 12.0
    floor_gap_m: float = 0.008
    pad_half_width_m: float = 0.014
    body_clearance_back_m: float = 0.095  # RG2 housing behind fingertips along -approach
    body_radius_m: float = 0.042
    corridor_radius_m: float = 0.048
    min_j5_deg: float = 8.0
    approach_distance_m: float = 0.125
    approach_distance_range_m: Optional[tuple[float, float]] = None  # e.g. (0.115, 0.155)
    ik_pos_tol_m: float = 0.003
    ik_rot_tol_rad: float = 0.035


def _sample_unit_vec_in_cone(axis: np.ndarray, half_angle_rad: float, rng: random.Random) -> np.ndarray:
    """Uniform spherical-cap sampling around unit `axis` (equal probability per solid angle)."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    cos_min = math.cos(max(0.0, min(math.pi * 0.49, float(half_angle_rad))))
    cos_th = rng.uniform(cos_min, 1.0)
    sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u[0])) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    v = cos_th * u + sin_th * (math.cos(phi) * e1 + math.sin(phi) * e2)
    return v / max(1e-9, float(np.linalg.norm(v)))


def _point_to_segment_dist(pt: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(pt - seg_a))
    t = max(0.0, min(1.0, float(np.dot(pt - seg_a, ab)) / denom))
    return float(np.linalg.norm(pt - (seg_a + t * ab)))


def sample_cone_6dof_grasps(
    name: str,
    obj_pos_m: tuple[float, float, float],
    obj_quat_xyzw: tuple[float, float, float, float],
    *,
    cam_pos_m: Optional[tuple[float, float, float]] = None,
    neighbor_obstacles: Optional[list[tuple[np.ndarray, float]]] = None,
    kin: Optional[object] = None,
    q_seed_rad: Optional[np.ndarray] = None,
    floor_z_m: float = 0.099,
    support_z_m: Optional[float] = None,
    cfg: ConeSampleConfig = ConeSampleConfig(),
    rng: Optional[random.Random] = None,
    out_trace: Optional[list[dict]] = None,
) -> tuple[list[GraspCandidate6DoF], dict[str, int]]:
    """Sample diverse 6-DoF grasp candidates inside `camera_cone`/`world_z_cone`/`hybrid`.

    Returns `(accepted_candidates_sorted_desc, reject_reason_counts)`.
    """
    if name not in OBJECT_GEOM_SPECS:
        raise KeyError(f"Unknown object spec: {name!r} (known: {sorted(OBJECT_GEOM_SPECS)})")
    spec = OBJECT_GEOM_SPECS[name]
    r = rng if rng is not None else random.Random(0)
    sup_z = float(floor_z_m if support_z_m is None else support_z_m)
    pos = np.asarray(obj_pos_m, dtype=np.float64)
    dyaw_rad = _world_yaw_delta_rad(obj_quat_xyzw, spec.spawn_quat_xyzw)
    major_yaw_rad = math.radians(spec.spawn_major_yaw_deg) + dyaw_rad

    world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cam_axis = None
    if cam_pos_m is not None:
        dv = pos - np.asarray(cam_pos_m, dtype=np.float64)
        nrm = float(np.linalg.norm(dv))
        if nrm > 1e-4:
            cam_axis = dv / nrm

    half_rad = math.radians(max(1.0, min(80.0, float(cfg.half_angle_deg))))
    mode = str(cfg.mode).strip().lower()
    if mode not in ("camera_cone", "world_z_cone", "hybrid"):
        raise ValueError(f"Unknown cone mode={cfg.mode!r}")

    q_seed = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0]) if q_seed_rad is None else np.asarray(q_seed_rad, dtype=np.float64)
    obstacles = neighbor_obstacles or []
    rejects: dict[str, int] = {
        "UPWARD_APPROACH": 0,
        "SUPPORT_CLEARANCE": 0,
        "NEIGHBOR_COLLISION": 0,
        "IK_UNREACHABLE": 0,
        "SINGULARITY_J5": 0,
    }
    accepted: list[GraspCandidate6DoF] = []
    top_z_m = sup_z + spec.height_mm * 0.001

    for idx in range(max(1, int(cfg.num_samples))):
        is_flat = spec.height_mm < 50.0
        if is_flat:
            # Flat tabletop objects (e.g. pudding_box, large_marker) slam jaws into the table at steep tilts
            center_ax = world_down
            eff_half_rad = min(half_rad, math.radians(max(4.0, spec.max_tilt_deg)))
            src_tag = "world_z_cone"
        elif mode == "camera_cone" and cam_axis is not None:
            center_ax = cam_axis
            eff_half_rad = half_rad
            src_tag = "camera_cone"
        elif mode == "hybrid" and cam_axis is not None and (idx % 2 == 0):
            center_ax = cam_axis
            eff_half_rad = half_rad
            src_tag = "camera_cone"
        else:
            center_ax = world_down
            eff_half_rad = half_rad
            src_tag = "world_z_cone"

        app_ax = _sample_unit_vec_in_cone(center_ax, eff_half_rad, r)
        # Reject upward approaches that drive from below the table
        if float(app_ax[2]) > -0.08:
            rejects["UPWARD_APPROACH"] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": "UPWARD_APPROACH", "app_ax": app_ax.tolist(), "tilt_deg": None, "score": None, "j5_deg": None})
            continue

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(app_ax[2])))))
        tilt_rad = math.radians(tilt_deg)
        eff_width_mm = (
            spec.side_width_mm
            if (tilt_deg >= 38.0 and spec.side_width_mm > 0.0)
            else spec.width_mm
        )
        base_gz_mm = (
            spec.side_grasp_z_mm
            if (tilt_deg >= 38.0 and spec.side_grasp_z_mm > 0.0)
            else spec.grasp_z_above_floor_mm
        )
        eff_z_jit = min(cfg.anchor_z_jitter_m, 0.004) if is_flat else cfg.anchor_z_jitter_m
        gz_jitter = r.uniform(-eff_z_jit, 0.0 if (spec.mode == "mug_rim" and tilt_deg < 38.0) else eff_z_jit)
        grasp_z_m = sup_z + base_gz_mm * 0.001 + gz_jitter
        top_margin_m = 0.012 if spec.height_mm >= 35.0 else 0.005
        grasp_z_m = min(top_z_m - top_margin_m, grasp_z_m)

        use_obj_surface = str(cfg.surface_anchor_mode).strip().lower() == "object_frame"
        if cfg.approach_distance_range_m is not None:
            lo_d, hi_d = float(cfg.approach_distance_range_m[0]), float(cfg.approach_distance_range_m[1])
            eff_app_dist = r.uniform(min(lo_d, hi_d), max(lo_d, hi_d))
        else:
            eff_app_dist = float(cfg.approach_distance_m)

        if spec.mode == "symmetric":
            close_yaw = r.uniform(0.0, math.pi)
            closing_hint = np.array([math.cos(close_yaw), math.sin(close_yaw), 0.0], dtype=np.float64)
            anchor = pos.copy()
        elif spec.mode == "mug_rim" and tilt_deg < 38.0:
            side = r.choice([-1.0, 1.0])
            rim_jit = math.radians(r.uniform(-cfg.mug_rim_azimuth_span_deg, cfg.mug_rim_azimuth_span_deg)) if use_obj_surface else 0.0
            rim_yaw = major_yaw_rad + side * (math.pi * 0.5) + rim_jit
            radial = np.array([math.cos(rim_yaw), math.sin(rim_yaw), 0.0], dtype=np.float64)
            anchor = pos + (spec.rim_radius_mm * 0.001) * radial
            closing_hint = radial
        else:
            yaw_jit = math.radians(r.uniform(-cfg.closing_yaw_jitter_deg, cfg.closing_yaw_jitter_deg))
            base_yaw = major_yaw_rad if spec.closing_along_major else (major_yaw_rad + math.pi * 0.5)
            closing_hint = np.array([math.cos(base_yaw + yaw_jit), math.sin(base_yaw + yaw_jit), 0.0], dtype=np.float64)
            anchor = pos.copy()
            # Slide strictly along the object's own local major axis when object is elongated & top/oblique
            if use_obj_surface and not spec.closing_along_major and name in ("banana", "pudding_box"):
                span = cfg.box_major_span_m if name == "banana" else min(0.008, cfg.box_major_span_m)
                maj_dir = np.array([math.cos(major_yaw_rad), math.sin(major_yaw_rad), 0.0], dtype=np.float64)
                anchor = anchor + r.uniform(-span, span) * maj_dir

        anchor[2] = grasp_z_m
        R_grasp = _build_grasp_rotmat(app_ax, closing_hint)

        # 1) Support-surface clearance check (fingertip pad lower rim + RG2 housing back)
        pad_min_z = grasp_z_m - cfg.pad_half_width_m * abs(math.sin(tilt_rad))
        body_pt = anchor - app_ax * cfg.body_clearance_back_m
        body_min_z = float(body_pt[2]) - cfg.body_radius_m * math.sin(tilt_rad)
        clearance_m = min(pad_min_z, body_min_z) - sup_z
        if clearance_m < cfg.floor_gap_m:
            rejects["SUPPORT_CLEARANCE"] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": "SUPPORT_CLEARANCE", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": (anchor - app_ax * eff_app_dist).tolist(), "tilt_deg": round(tilt_deg, 2), "clearance_m": round(clearance_m, 4)})
            continue

        # 2) Neighbor obstacle approach-corridor check
        pre_pt = anchor - app_ax * eff_app_dist
        hit_neighbor = False
        for obs_pos, obs_r in obstacles:
            d_seg = _point_to_segment_dist(np.asarray(obs_pos, dtype=np.float64), anchor, pre_pt)
            if d_seg < (float(obs_r) + cfg.corridor_radius_m):
                hit_neighbor = True
                break
        if hit_neighbor:
            rejects["NEIGHBOR_COLLISION"] += 1
            if out_trace is not None:
                out_trace.append({"idx": idx, "src": src_tag, "status": "NEIGHBOR_COLLISION", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": pre_pt.tolist(), "tilt_deg": round(tilt_deg, 2)})
            continue

        # 3) Optional IK reachability & wrist singularity (|j5| >= min_j5_deg) check
        j5_margin_deg = 45.0
        if kin is not None:
            R_tcp = R_grasp @ R_LINK6_TO_RG2.T
            q_pre, pe_pre, re_pre, ok_pre = kin.ik_tcp(
                pre_pt, R_tcp, q_seed, pos_tol_m=cfg.ik_pos_tol_m, rot_tol_rad=cfg.ik_rot_tol_rad
            )
            if not ok_pre:
                rejects["IK_UNREACHABLE"] += 1
                if out_trace is not None:
                    out_trace.append({"idx": idx, "src": src_tag, "status": "IK_UNREACHABLE", "stage": "pre_grasp", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": pre_pt.tolist(), "tilt_deg": round(tilt_deg, 2)})
                continue
            q_gr, pe_gr, re_gr, ok_gr = kin.ik_tcp(
                anchor, R_tcp, q_pre, pos_tol_m=cfg.ik_pos_tol_m, rot_tol_rad=cfg.ik_rot_tol_rad
            )
            if not ok_gr:
                rejects["IK_UNREACHABLE"] += 1
                if out_trace is not None:
                    out_trace.append({"idx": idx, "src": src_tag, "status": "IK_UNREACHABLE", "stage": "grasp", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": pre_pt.tolist(), "tilt_deg": round(tilt_deg, 2)})
                continue
            j5_deg_min = min(abs(math.degrees(float(q_pre[4]))), abs(math.degrees(float(q_gr[4]))))
            if j5_deg_min < cfg.min_j5_deg:
                rejects["SINGULARITY_J5"] += 1
                if out_trace is not None:
                    out_trace.append({"idx": idx, "src": src_tag, "status": "SINGULARITY_J5", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": pre_pt.tolist(), "tilt_deg": round(tilt_deg, 2), "j5_deg": round(j5_deg_min, 2)})
                continue
            j5_margin_deg = min(45.0, j5_deg_min)

        align_cam = float(np.dot(app_ax, cam_axis)) if cam_axis is not None else float(np.dot(app_ax, world_down))
        score = 50.0 + 25.0 * max(0.0, align_cam) + 15.0 * min(1.0, clearance_m / 0.05) + 10.0 * (j5_margin_deg / 45.0)
        if out_trace is not None:
            out_trace.append({"idx": idx, "src": src_tag, "status": "ACCEPTED", "app_ax": app_ax.tolist(), "anchor": anchor.tolist(), "pre_pt": pre_pt.tolist(), "tilt_deg": round(tilt_deg, 2), "score": round(score, 2), "clearance_m": round(clearance_m, 4), "j5_deg": round(j5_margin_deg, 2)})
        q = Rotation.from_matrix(R_grasp).as_quat()
        accepted.append(
            GraspCandidate6DoF(
                pos_base_m=(float(anchor[0]), float(anchor[1]), float(top_z_m)),
                quat_xyzw=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                width_m=float(eff_width_mm) * 0.001,
                height_m=float(top_z_m - floor_z_m),
                grasp_z_m=float(grasp_z_m),
                approach_distance_m=float(eff_app_dist),
                tilt_deg=round(tilt_deg, 2),
                label=name,
                style=src_tag,
                score=round(score, 2),
            )
        )

    accepted.sort(key=lambda c: c.score, reverse=True)
    return accepted, rejects


def pick_cone_6dof_grasp(
    name: str,
    obj_pos_m: tuple[float, float, float],
    obj_quat_xyzw: tuple[float, float, float, float],
    *,
    select_mode: str = "weighted_random",  # "top" | "weighted_random"
    rng: Optional[random.Random] = None,
    **kwargs,
) -> tuple[Optional[GraspCandidate6DoF], dict[str, int], int]:
    """Sample cone candidates and return `(selected_candidate_or_None, reject_counts, num_accepted)`."""
    r = rng if rng is not None else random.Random(0)
    cands, rejects = sample_cone_6dof_grasps(name, obj_pos_m, obj_quat_xyzw, rng=r, **kwargs)
    if not cands:
        return None, rejects, 0
    if select_mode == "top" or len(cands) == 1:
        return cands[0], rejects, len(cands)
    # Softmax-like positive weights encourage genuine 6-DoF approach diversity
    min_s = min(c.score for c in cands)
    weights = [max(1.0, (c.score - min_s) + 5.0) for c in cands]
    return r.choices(cands, weights=weights, k=1)[0], rejects, len(cands)
