"""Unit tests for `data_gen/clean_6dof_teacher.py` (no arbitrary j4/j6 caps or name hardcoding)."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np

from data_gen.clean_6dof_teacher import (
    CleanTeacherConfig,
    camera_mount_metrics,
    optical_cam_up_z,
    rg2_tip_below_tcp_m,
    rg2_width_to_q_rad,
    sample_clean_6dof_plans,
    triage_clean_demo,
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


def test_clean_plans_enforce_upright_optical_camera_on_side_and_oblique():
    kin, q_look, cam_pos = _kin_and_cam()
    for name, pos, sup_z in [
        ("banana", (0.35, 0.08, 0.136), 0.099),
        ("cracker_box", (0.60, 0.20, 0.366), 0.259),
        ("mustard_bottle", (0.60, 0.22, 0.354), 0.259),
        ("tomato_soup_can", (0.59, 0.14, 0.310), 0.259),
        ("mug", (0.59, 0.04, 0.300), 0.259),
        ("pudding_box", (0.36, 0.06, 0.118), 0.099),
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
            cfg=CleanTeacherConfig(mode="hybrid", half_angle_deg=22.0, num_samples=36),
            rng=random.Random(42),
        )
        assert plans, f"{name} got 0 clean plans; rejects={rej}"
        for p in plans:
            if p.tilt_deg >= 25.0:
                assert p.cam_up_z >= 0.15, f"{name} inverted camera: cam_up_z={p.cam_up_z}"
                assert optical_cam_up_z(kin.fk_tcp(p.q_pre_rad)[:3, :3]) >= 0.15
            else:
                T_pre = kin.fk_tcp(p.q_pre_rad)
                R_l6 = T_pre[:3, :3]
                p_l6 = T_pre[:3, 3] - R_l6[:, 2] * 0.21043
                _u_sc, _cz, torso_deg = camera_mount_metrics(p_l6, R_l6)
                assert torso_deg <= 115.0, f"{name} top-down camera faces torso: {torso_deg:.1f} deg"


def test_swept_jaw_filter_blocks_neighbor_in_open_jaw_path():
    kin, q_look, cam_pos = _kin_and_cam()
    spec = OBJECT_GEOM_SPECS["banana"]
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
    a_new, Rt_new = update_live_target_from_plan(p0, (0.62, 0.19, 0.366), spec.spawn_quat_xyzw)
    assert np.allclose(a_new - p0.anchor_base_m, [0.02, -0.01, 0.0], atol=1e-6)
    assert np.allclose(Rt_new, p0.R_tcp, atol=1e-6)


def test_triage_separates_accepted_review_and_reject():
    s_ok, r_ok = triage_clean_demo(
        descend_peak_force_n=0.5, descend_obj_disp_m=0.0005, descend_obj_tilt_deg=0.2,
        min_cam_up_z_seen=0.96, grasp_tilt_deg=75.0,
        descend_ticks=80, grasp_ticks=12, lift_ticks=40,
        grasp_secured=True, lift_succeeded=True, max_other_disp_m=0.0, peak_force_n=28.0,
    )
    assert s_ok == "ACCEPTED" and r_ok == ()

    # Minor force blip with 0 mm push -> REVIEW (human inspection), not hard REJECT
    s_rev, r_rev = triage_clean_demo(
        descend_peak_force_n=2.4, descend_obj_disp_m=0.0, descend_obj_tilt_deg=0.0,
        min_cam_up_z_seen=0.95, grasp_tilt_deg=80.0,
        descend_ticks=90, grasp_ticks=14, lift_ticks=45,
        grasp_secured=True, lift_succeeded=True, max_other_disp_m=0.0, peak_force_n=30.0,
    )
    assert s_rev == "REVIEW" and any("PRE_GRASP_FORCE_MINOR" in x for x in r_rev)

    # Inverted camera or push -> hard REJECT
    s_rej, r_rej = triage_clean_demo(
        descend_peak_force_n=0.4, descend_obj_disp_m=0.005, descend_obj_tilt_deg=0.1,
        min_cam_up_z_seen=-0.98, grasp_tilt_deg=80.0,
        descend_ticks=80, grasp_ticks=12, lift_ticks=40,
        grasp_secured=True, lift_succeeded=True, max_other_disp_m=0.0, peak_force_n=25.0,
    )
    assert s_rej == "REJECT"
    assert any("CAM_UP_INVERTED" in x for x in r_rej)
    assert any("PRE_GRASP_PUSH" in x for x in r_rej)

    # Accidental grasp that only closes after LIFT pulls off the surface -> hard REJECT
    s_acc, r_acc = triage_clean_demo(
        descend_peak_force_n=0.5, descend_obj_disp_m=0.0, descend_obj_tilt_deg=0.0,
        min_cam_up_z_seen=0.20, grasp_tilt_deg=5.0,
        descend_ticks=50, grasp_ticks=12, lift_ticks=40,
        grasp_secured=True, lift_succeeded=True, max_other_disp_m=0.0, peak_force_n=35.0,
        lift_extra_rg2_close_rad=0.22,
    )
    assert s_acc == "REJECT"
    assert any("LIFT_ACCIDENTAL_GRASP" in x for x in r_acc)


def test_rg2_closed_fingertip_z_clearance_protects_thin_objects():
    # URDF 4-bar check: closing from wide open (-0.30) to thin marker (+0.65) extends tip by ~29.6 mm
    ext_open = rg2_tip_below_tcp_m(-0.30)
    ext_thin = rg2_tip_below_tcp_m(rg2_width_to_q_rad(16.0))
    assert ext_thin > 0.025 and (ext_thin - ext_open) > 0.028

    kin, q_look, cam_pos = _kin_and_cam()
    spec = OBJECT_GEOM_SPECS["large_marker"]
    sup_z = 0.259
    plans, rej = sample_clean_6dof_plans(
        "large_marker",
        (0.49, 0.06, sup_z + 0.008),
        spec.spawn_quat_xyzw,
        kin=kin,
        q_lookout_rad=q_look,
        cam_pos_m=cam_pos,
        floor_z_m=0.099,
        support_z_m=sup_z,
        cfg=CleanTeacherConfig(mode="world_z_cone", half_angle_deg=18.0, num_samples=24),
        rng=random.Random(11),
    )
    assert plans, f"large_marker got 0 plans; rejects={rej}"
    for p in plans:
        q_cls = rg2_width_to_q_rad(p.width_m * 1000.0)
        tip_z_closed = float(p.anchor_base_m[2]) - rg2_tip_below_tcp_m(q_cls) * (-float(p.R_grasp[2, 2]))
        assert tip_z_closed >= sup_z + 0.0029, f"closed tip penetrates drawer: tip_z={tip_z_closed:.4f} vs sup_z={sup_z}"
