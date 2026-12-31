"""Unit tests for `target_vec7` offline noise/dropout, ledger cross-filtering, and object-frame anchor sampling."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from data_gen.grasp_expert_6dof import ConeSampleConfig, OBJECT_GEOM_SPECS, sample_cone_6dof_grasps
from data_gen.mcap_to_npz import _load_attempts_ledger
from data_gen.target_vec import (
    TargetNoiseConfig,
    compute_target_vec7,
    quat_xyzw_to_approach_axis,
)


def test_target_vec7_tcp_frame_transform_is_exact():
    # TCP rotated 90 deg around base Z from identity -> base +X aligns with TCP -Y
    R_tcp = Rotation.from_euler("ZYZ", [math.pi * 0.5, 0.0, 0.0]).as_matrix()
    a, b, c = math.pi * 0.5, 0.0, 0.0
    tcp_pose = np.array(
        [
            [0.40, 0.10, 0.30, a, b, c],
            [0.45, 0.10, 0.25, a, b, c],
        ],
        dtype=np.float64,
    )
    target_base = (0.50, 0.10, 0.20)
    app_base = (0.0, 0.0, -1.0)
    vec7, diag = compute_target_vec7(tcp_pose, target_base, app_base, 0.064)
    assert vec7.shape == (2, 7)
    assert diag["dropped"] is False
    assert np.allclose(vec7[0, :3], R_tcp.T @ (np.array(target_base) - tcp_pose[0, :3]), atol=1e-6)
    assert np.allclose(vec7[0, 3:6], [0.0, 0.0, -1.0], atol=1e-6)
    assert abs(vec7[0, 6] - 0.064) < 1e-6
    # Moving +0.05 m in base X reduces distance along TCP -Y
    assert np.allclose(vec7[1, :3], [0.0, -0.05, -0.05], atol=1e-6)


def test_target_vec7_bias_jitter_and_dropout_bounds():
    tcp_pose = np.tile(np.array([[0.40, 0.0, 0.30, 0.0, math.pi, 0.0]]), (200, 1))
    target_base = (0.40, 0.0, 0.15)
    app_base = (0.0, 0.0, -1.0)

    clean, _ = compute_target_vec7(tcp_pose, target_base, app_base, 0.05)
    bias_only, d_bias = compute_target_vec7(
        tcp_pose,
        target_base,
        app_base,
        0.05,
        noise_cfg=TargetNoiseConfig(bias_pos_m=0.012, bias_rot_deg=6.0),
        rng=random.Random(3),
    )
    # Episode-fixed bias keeps every frame identical when TCP doesn't move
    assert np.allclose(bias_only, bias_only[:1], atol=1e-6)
    pos_err_m = float(np.linalg.norm(bias_only[0, :3] - clean[0, :3]))
    assert 0.0 < pos_err_m <= 0.012 + 1e-6
    assert 0.0 < d_bias["bias_rot_deg"] <= 6.0 + 1e-2

    bj, _ = compute_target_vec7(
        tcp_pose,
        target_base,
        app_base,
        0.05,
        noise_cfg=TargetNoiseConfig(bias_pos_m=0.012, bias_rot_deg=6.0, jitter_pos_m=0.0015, jitter_rot_deg=0.8),
        rng=random.Random(3),
    )
    # Small step jitter varies across frames without blowing past bias + jitter bound
    assert float(np.std(bj[:, 0])) > 1e-4
    max_tot_err = float(np.max(np.linalg.norm(bj[:, :3] - clean[:, :3], axis=1)))
    assert max_tot_err <= (0.012 + 0.0015) + 1e-5

    dropped, d_drop = compute_target_vec7(
        tcp_pose,
        target_base,
        app_base,
        0.05,
        noise_cfg=TargetNoiseConfig(dropout_prob=1.0),
        rng=random.Random(1),
    )
    assert d_drop["dropped"] is True
    assert np.allclose(dropped, 0.0)


def test_quat_xyzw_to_approach_axis_handles_invalid_and_tilted():
    assert np.allclose(quat_xyzw_to_approach_axis((0.0, 0.0, 0.0, 0.0)), [0.0, 0.0, -1.0])
    # 90 deg rotation around Y sends +Z to +X
    q = Rotation.from_euler("y", 90.0, degrees=True).as_quat()
    assert np.allclose(quat_xyzw_to_approach_axis(q), [1.0, 0.0, 0.0], atol=1e-6)


def test_object_frame_anchor_stays_on_banana_major_axis_and_mug_rim():
    floor_z = 0.099
    banana = OBJECT_GEOM_SPECS["banana"]
    maj_yaw = math.radians(banana.spawn_major_yaw_deg)
    maj_dir = np.array([math.cos(maj_yaw), math.sin(maj_yaw)])
    min_dir = np.array([-math.sin(maj_yaw), math.cos(maj_yaw)])
    center = np.array([0.35, 0.08])

    cands, _ = sample_cone_6dof_grasps(
        "banana",
        (center[0], center[1], floor_z + 0.037),
        banana.spawn_quat_xyzw,
        floor_z_m=floor_z,
        support_z_m=floor_z,
        cfg=ConeSampleConfig(
            mode="world_z_cone",
            half_angle_deg=22.0,
            num_samples=32,
            surface_anchor_mode="object_frame",
            box_major_span_m=0.018,
            approach_distance_range_m=(0.115, 0.155),
        ),
        rng=random.Random(5),
    )
    assert len(cands) >= 20
    # Offset must lie strictly along banana's local major axis (zero perpendicular drift)
    maj_offsets = []
    app_dists = []
    for c in cands:
        dxy = np.array(c.pos_base_m[:2]) - center
        assert abs(float(np.dot(dxy, min_dir))) < 1e-6
        maj_off = float(np.dot(dxy, maj_dir))
        assert abs(maj_off) <= 0.018 + 1e-6
        maj_offsets.append(maj_off)
        app_dists.append(c.approach_distance_m)
    assert (max(maj_offsets) - min(maj_offsets)) > 0.015
    assert min(app_dists) >= 0.115 and max(app_dists) <= 0.155

    # Mug rim anchors must stay on exact circle of radius rim_radius_mm
    mug = OBJECT_GEOM_SPECS["mug"]
    mc = np.array([0.36, 0.04])
    mcands, _ = sample_cone_6dof_grasps(
        "mug",
        (mc[0], mc[1], floor_z + 0.041),
        mug.spawn_quat_xyzw,
        floor_z_m=floor_z,
        support_z_m=floor_z,
        cfg=ConeSampleConfig(mode="world_z_cone", half_angle_deg=22.0, num_samples=28, mug_rim_azimuth_span_deg=32.0),
        rng=random.Random(9),
    )
    assert len(mcands) >= 15
    radii_mm = [float(np.linalg.norm(np.array(c.pos_base_m[:2]) - mc)) * 1000.0 for c in mcands]
    assert all(abs(r - mug.rim_radius_mm) < 1e-3 for r in radii_mm)


def test_load_attempts_ledger_parses_task_ids(tmp_path: Path):
    run_dir = tmp_path / "cone_smoke"
    run_dir.mkdir()
    ledger = run_dir / "attempts.jsonl"
    ledger.write_text(
        "\n".join(
            [
                json.dumps({"attempt": 1, "ok": False, "error": "ARM_ERROR"}),
                json.dumps({"attempt": 2, "ok": True, "error": ""}),
                json.dumps({"attempt": 3, "ok": False, "error": "GOAL_MISS"}),
            ]
        ),
        encoding="utf-8",
    )
    m = _load_attempts_ledger([ledger])
    assert m["cone_smoke_ep0001"] == (False, "ARM_ERROR")
    assert m["cone_smoke_ep0002"] == (True, "REJECTED") or m["cone_smoke_ep0002"][0] is True
    assert m["cone_smoke_ep0003"] == (False, "GOAL_MISS")
