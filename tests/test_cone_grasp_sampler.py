"""Unit tests for 6-DoF cone sampling and safety filters in `data_gen/grasp_expert_6dof.py`."""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from data_gen.grasp_expert_6dof import (
    ConeSampleConfig,
    OBJECT_GEOM_SPECS,
    pick_cone_6dof_grasp,
    sample_cone_6dof_grasps,
)
from sim.kinematics import M0609Kinematics

URDF_PATH = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"


def _make_kin() -> M0609Kinematics:
    return M0609Kinematics(URDF_PATH, tcp_z_offset_m=0.21043, end_link="link_6")


@pytest.mark.parametrize("mode", ("camera_cone", "world_z_cone", "hybrid"))
def test_cone_modes_produce_diverse_valid_ik_candidates(mode: str):
    kin = _make_kin()
    spec = OBJECT_GEOM_SPECS["banana"]
    cfg = ConeSampleConfig(mode=mode, half_angle_deg=32.0, num_samples=28, min_j5_deg=8.0)
    cands, rej = sample_cone_6dof_grasps(
        "banana",
        (0.36, 0.08, 0.136),
        spec.spawn_quat_xyzw,
        cam_pos_m=(0.297, 0.068, 0.479),
        kin=kin,
        floor_z_m=0.099,
        support_z_m=0.099,
        cfg=cfg,
        rng=random.Random(7),
    )
    assert len(cands) >= 5, f"mode={mode} too few accepted: {len(cands)}, rejects={rej}"
    tilts = [c.tilt_deg for c in cands]
    assert (max(tilts) - min(tilts)) > 10.0, f"expected diverse tilt spread, got {tilts}"
    # Every candidate's approach vector must point downward
    for c in cands:
        R = Rotation.from_quat(list(c.quat_xyzw)).as_matrix()
        assert R[2, 2] < -0.08


def test_cone_neighbor_obstacle_filter_blocks_obstructed_corridor():
    spec = OBJECT_GEOM_SPECS["tomato_soup_can"]
    cfg = ConeSampleConfig(mode="world_z_cone", half_angle_deg=25.0, num_samples=20)
    # Place a giant blocking obstacle directly above the target along [0, 0, -1]
    cands, rej = sample_cone_6dof_grasps(
        "tomato_soup_can",
        (0.40, 0.00, 0.15),
        spec.spawn_quat_xyzw,
        neighbor_obstacles=[(np.array([0.40, 0.00, 0.25]), 0.10)],
        floor_z_m=0.099,
        support_z_m=0.099,
        cfg=cfg,
        rng=random.Random(1),
    )
    assert rej["NEIGHBOR_COLLISION"] > 0
    assert len(cands) == 0


def test_cone_support_clearance_rejects_low_tilted_grasp():
    spec = OBJECT_GEOM_SPECS["banana"]
    # Huge cone half-angle + low anchor forces many shallow/tilted candidates into the table
    cfg = ConeSampleConfig(mode="world_z_cone", half_angle_deg=78.0, num_samples=40, anchor_z_jitter_m=0.0, floor_gap_m=0.020)
    cands, rej = sample_cone_6dof_grasps(
        "banana",
        (0.38, 0.02, 0.136),
        spec.spawn_quat_xyzw,
        floor_z_m=0.099,
        support_z_m=0.099,
        cfg=cfg,
        rng=random.Random(3),
    )
    assert rej["SUPPORT_CLEARANCE"] > 0
    assert all(c.grasp_z_m > 0.099 for c in cands)


def test_flat_pudding_box_respects_max_tilt_cap():
    spec = OBJECT_GEOM_SPECS["pudding_box"]
    cands, _ = sample_cone_6dof_grasps(
        "pudding_box",
        (0.36, 0.06, 0.118),
        spec.spawn_quat_xyzw,
        cam_pos_m=(0.28, 0.01, 0.39),
        floor_z_m=0.099,
        support_z_m=0.099,
        cfg=ConeSampleConfig(mode="hybrid", half_angle_deg=32.0, num_samples=32),
        rng=random.Random(21),
    )
    assert len(cands) >= 20
    assert all(c.tilt_deg <= spec.max_tilt_deg + 0.05 for c in cands)


def test_pick_cone_weighted_random_produces_multiple_distinct_picks():
    kin = _make_kin()
    spec = OBJECT_GEOM_SPECS["banana"]
    cfg = ConeSampleConfig(mode="hybrid", half_angle_deg=35.0, num_samples=24)
    rng = random.Random(42)
    picked_tilts = set()
    for _ in range(8):
        cand, _rej, n_ok = pick_cone_6dof_grasp(
            "banana",
            (0.36, 0.08, 0.136),
            spec.spawn_quat_xyzw,
            cam_pos_m=(0.297, 0.068, 0.479),
            kin=kin,
            floor_z_m=0.099,
            support_z_m=0.099,
            cfg=cfg,
            select_mode="weighted_random",
            rng=rng,
        )
        assert cand is not None and n_ok > 3
        picked_tilts.add(cand.tilt_deg)
    assert len(picked_tilts) >= 4


def test_mug_rim_bite_depth_and_small_marker_acceptance():
    floor_z = 0.099
    mug = OBJECT_GEOM_SPECS["mug"]
    mug_cands, _ = sample_cone_6dof_grasps(
        "mug",
        (0.35, 0.08, floor_z + mug.height_mm * 0.0005),
        mug.spawn_quat_xyzw,
        cam_pos_m=(0.28, 0.01, 0.39),
        floor_z_m=floor_z,
        support_z_m=floor_z,
        cfg=ConeSampleConfig(mode="world_z_cone", half_angle_deg=25.0, num_samples=24),
        rng=random.Random(11),
    )
    assert mug_cands
    top_z_mug = floor_z + mug.height_mm * 0.001
    assert all((top_z_mug - c.grasp_z_m) >= 0.0119 for c in mug_cands)

    marker = OBJECT_GEOM_SPECS["large_marker"]
    mk_cands, mk_rej = sample_cone_6dof_grasps(
        "large_marker",
        (0.36, -0.02, floor_z + marker.height_mm * 0.0005),
        marker.spawn_quat_xyzw,
        floor_z_m=floor_z,
        support_z_m=floor_z,
        cfg=ConeSampleConfig(mode="world_z_cone", half_angle_deg=15.0, num_samples=24),
        rng=random.Random(13),
    )
    assert mk_cands, f"small marker lost all cone candidates: {mk_rej}"
