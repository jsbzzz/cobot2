"""Unit tests for `data_gen/clean_6dof_teacher.py`."""

from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from data_gen.clean_6dof_teacher import (
    CleanTeacherConfig,
    evaluate_clean_demo_gate,
    sample_clean_6dof_plans,
    update_live_target_from_plan,
)
from data_gen.grasp_expert_6dof import OBJECT_GEOM_SPECS
from sim.kinematics import M0609Kinematics

URDF_PATH = Path(__file__).resolve().parent.parent / "assets" / "m0609_rg2_d435i.urdf"


def _kin_and_cam():
    kin = M0609Kinematics(URDF_PATH, tcp_z_offset_m=0.21043, end_link="link_6")
    q_look = np.radians([0.0, -5.0, 80.0, 0.0, 105.0, 0.0])
    cam_pos = tuple((kin.fk_tcp(q_look)[:3, 3] + np.array([-0.04, 0.0, 0.08])).tolist())
    return kin, q_look, cam_pos


def test_clean_plans_enforce_single_j6_branch_across_drawer_and_table():
    kin, q_look, cam_pos = _kin_and_cam()
    for name, pos, sup_z in [
        ("banana", (0.35, 0.08, 0.136), 0.099),
        ("cracker_box", (0.60, 0.20, 0.366), 0.259),
        ("tomato_soup_can", (0.59, 0.14, 0.310), 0.259),
        ("mug", (0.38, 0.12, 0.140), 0.099),
    ]:
        spec = OBJECT_GEOM_SPECS[name]
        plans, rej = sample_clean_6dof_plans(
            name,
            pos,
            spec.spawn_quat_xyzw,
            kin=kin,
            q_lookout_rad=q_look,
            cam_pos_m=cam_pos,
            floor_z_m=0.099,
            support_z_m=sup_z,
            cfg=CleanTeacherConfig(mode="hybrid", half_angle_deg=22.0, num_samples=36, max_j6_abs_deg=95.0),
            rng=random.Random(42),
        )
        assert plans, f"{name} got 0 clean plans; rejects={rej}"
        assert all(abs(p.j6_deg) <= 95.0 + 1e-2 for p in plans), f"{name} exceeded j6 cap: {[p.j6_deg for p in plans]}"
        assert all(abs(math.degrees(float(p.q_pre_rad[5]))) <= 95.0 + 1e-2 for p in plans)
        assert all(abs(math.degrees(float(p.q_grasp_rad[5]))) <= 95.0 + 1e-2 for p in plans)


def test_swept_jaw_filter_blocks_neighbor_in_open_jaw_path():
    kin, q_look, cam_pos = _kin_and_cam()
    spec = OBJECT_GEOM_SPECS["banana"]
    # Place obstacle directly alongside banana so swept open jaw collides
    plans, rej = sample_clean_6dof_plans(
        "banana",
        (0.35, 0.08, 0.136),
        spec.spawn_quat_xyzw,
        kin=kin,
        q_lookout_rad=q_look,
        cam_pos_m=cam_pos,
        neighbor_obstacles=[(np.array([0.35, 0.13, 0.15]), 0.055)],
        floor_z_m=0.099,
        support_z_m=0.099,
        cfg=CleanTeacherConfig(mode="world_z_cone", half_angle_deg=20.0, num_samples=20),
        rng=random.Random(7),
    )
    assert rej["NEIGHBOR_COLLISION"] > 0
    assert len(plans) == 0


def test_live_object_reprojection_tracks_translation_and_rotation():
    kin, q_look, cam_pos = _kin_and_cam()
    spec = OBJECT_GEOM_SPECS["cracker_box"]
    plans, _ = sample_clean_6dof_plans(
        "cracker_box",
        (0.60, 0.20, 0.366),
        spec.spawn_quat_xyzw,
        kin=kin,
        q_lookout_rad=q_look,
        cam_pos_m=cam_pos,
        floor_z_m=0.099,
        support_z_m=0.259,
        cfg=CleanTeacherConfig(mode="camera_cone", half_angle_deg=18.0, num_samples=16),
        rng=random.Random(3),
    )
    assert plans
    p0 = plans[0]
    new_pos = (0.62, 0.19, 0.366)
    a_new, Rt_new = update_live_target_from_plan(p0, new_pos, spec.spawn_quat_xyzw)
    assert np.allclose(a_new - p0.anchor_base_m, [0.02, -0.01, 0.0], atol=1e-6)
    assert np.allclose(Rt_new, p0.R_tcp, atol=1e-6)


def test_clean_demo_gate_rejects_pre_grasp_bump_and_j6_flip():
    ok_clean, r_clean = evaluate_clean_demo_gate(
        descend_peak_force_n=0.4,
        descend_obj_disp_m=0.0005,
        descend_obj_tilt_deg=0.2,
        max_j6_abs_deg=42.0,
        grasp_secured=True,
        lift_succeeded=True,
        max_other_disp_m=0.0,
        peak_force_n=28.0,
    )
    assert ok_clean and r_clean == ()

    ok_bad, r_bad = evaluate_clean_demo_gate(
        descend_peak_force_n=5.2,
        descend_obj_disp_m=0.008,
        descend_obj_tilt_deg=4.5,
        max_j6_abs_deg=134.0,
        grasp_secured=True,
        lift_succeeded=True,
        max_other_disp_m=0.0,
        peak_force_n=28.0,
    )
    assert not ok_bad
    assert any("J6_FLIP" in x for x in r_bad)
    assert any("PRE_GRASP_FORCE" in x for x in r_bad)
    assert any("PRE_GRASP_PUSH" in x for x in r_bad)
    assert any("PRE_GRASP_TILT" in x for x in r_bad)
