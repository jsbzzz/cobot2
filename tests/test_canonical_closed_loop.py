"""Canonical ROS 2 Option A tests: 6-DoF ZYZ mapping, corridor clearance, 2-step closed-loop, Actions & Dynamic Params."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_control.bag_recorder import default_bag_root
from cobot2_control.m0609_arm import R_LINK6_TO_RG2, grasp_quat_to_doosan_zyz, rotation_matrix_to_doosan_zyz
from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskExecutor,
    TaskStatus,
    _FakeArmBackend,
    _FakeGripperBackend,
    compute_minimal_open_width_mm,
    compute_pick_plan,
    load_zone_config,
)
from cobot2_perception.grasp_math import (
    GraspEstimate,
    build_topdown_grasp_quat,
    compute_corridor_clearance_m,
    compute_minimal_open_width_m,
    depth_image_to_meters,
    estimate_grasp_from_rgbd_click,
    refine_grasp_from_close_rgbd,
)
from cobot2_perception.urdf_self_filter import (
    RG2_LINK_NAMES,
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
    sample_points_on_rg2_links,
)
from cobot2_perception.experiment_viz import (
    _build_scenarios,
    _run_scenario,
    render_mcap_episode_dashboard,
)


def test_6dof_grasp_quat_to_doosan_zyz_aligns_physical_rg2_fingers():
    """Verify absolute 6-DoF grasp rotation -> Doosan ZYZ aligns physical RG2 closing/approach axes
    regardless of starting wrist angle `cur_zyz_deg` (eliminates relative `cur_pose[5] + angle_deg` bug)."""
    for cur_zyz in [(0.0, 180.0, 0.0), (35.0, 175.0, -72.0), (-120.0, 180.0, 48.0)]:
        for yaw_deg in [0.0, 30.0, 45.0, -45.0, 90.0]:
            quat = build_topdown_grasp_quat(yaw_deg)
            zyz = grasp_quat_to_doosan_zyz(quat, cur_zyz_deg=cur_zyz, symmetric_jaw=True)
            R_tcp = Rotation.from_euler("ZYZ", zyz, degrees=True).as_matrix()
            rg2_close = R_tcp @ R_LINK6_TO_RG2[:, 1]
            rg2_appr = R_tcp @ R_LINK6_TO_RG2[:, 2]

            # Approach must point straight down [0, 0, -1]
            assert np.allclose(rg2_appr, [0.0, 0.0, -1.0], atol=1e-4)
            # Closing axis must be parallel (±1) to [cos(yaw), sin(yaw), 0]
            desired = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
            assert abs(float(np.dot(rg2_close, desired))) > 0.9999

    # Non-vertical tilted 6-DoF grasp (25 deg tilt toward +X)
    tilt = Rotation.from_euler("y", 25.0, degrees=True).as_matrix()
    R_grasp_tilted = tilt @ Rotation.from_quat(build_topdown_grasp_quat(15.0)).as_matrix()
    q_tilted = Rotation.from_matrix(R_grasp_tilted).as_quat()
    zyz_t = grasp_quat_to_doosan_zyz(q_tilted, cur_zyz_deg=(0.0, 180.0, 0.0), symmetric_jaw=True)
    R_tcp_t = Rotation.from_euler("ZYZ", zyz_t, degrees=True).as_matrix()
    assert np.allclose(R_tcp_t @ R_LINK6_TO_RG2[:, 2], R_grasp_tilted[:, 2], atol=1e-4)
    assert abs(float(np.dot(R_tcp_t @ R_LINK6_TO_RG2[:, 1], R_grasp_tilted[:, 1]))) > 0.9999


def test_corridor_clearance_and_minimal_pre_open_clamping():
    """Neighbor obstacles along ±u_close must clamp W_open and block impossible corridors."""
    # Unconstrained 50 mm object -> 50 + 2*11 = 72 mm (NOT wide-open 95 mm!)
    w_open, blocked = compute_minimal_open_width_m(0.050, 0.0)
    assert not blocked and abs(w_open - 0.072) < 1e-4

    # Neighbor walls at ±41 mm (clearance_width=82 mm) -> cap = 82 - 18 = 64 mm
    w_clamped, blocked = compute_minimal_open_width_m(0.050, 0.082)
    assert not blocked and abs(w_clamped - 0.064) < 1e-4

    # Too tight (clearance=68 mm -> cap=50 mm < 50+8=58 mm) -> blocked!
    _, blocked_tight = compute_minimal_open_width_m(0.050, 0.068)
    assert blocked_tight

    # Synthetic 3D cloud check for compute_corridor_clearance_m
    floor_z = 0.099
    # Object centered at (0.40, 0.0), diameter 44 mm
    ox = np.linspace(-0.022, 0.022, 10)
    oy = np.linspace(-0.022, 0.022, 10)
    oxx, oyy = np.meshgrid(ox, oy)
    pts_obj = np.column_stack([0.40 + oxx.ravel(), oyy.ravel(), np.full(oxx.size, floor_z + 0.08)])
    # Neighbor obstacle along +X (yaw=0 closing axis) at x = 0.40 + 0.042 m
    nx = np.linspace(0.042, 0.055, 6)
    ny = np.linspace(-0.012, 0.012, 6)
    nxx, nyy = np.meshgrid(nx, ny)
    pts_obs = np.column_stack([0.40 + nxx.ravel(), nyy.ravel(), np.full(nxx.size, floor_z + 0.08)])
    all_roi = np.vstack([pts_obj, pts_obs])

    clr, _ = compute_corridor_clearance_m(all_roi, pts_obj, np.array([0.40, 0.0]), 0.044, 0.0, floor_z, z_top_m=floor_z + 0.08)
    assert 0.080 <= clr <= 0.088


def test_2step_close_rgbd_refine_recenters_and_excludes_gripper_fingers():
    """Pre-grasp Look-again must correct a 16 mm XY bias while ignoring RG2 fingers hanging 100 mm above."""
    floor_z = 0.099
    intr = (600.0, 600.0, 320.0, 240.0)
    T_close = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.42], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    depth = np.full((480, 640), 0.42 - floor_z, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    # True object cylinder at base (0.400, 0.000), radius ~27 mm (diameter ~54 mm), height 85 mm
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 50 ** 2] = 0.42 - (floor_z + 0.085)
    # Inject simulated RG2 fingertip patches 100 mm ABOVE the object (z = floor_z + 0.185) — must be excluded!
    depth[210:270, 290:305] = 0.42 - (floor_z + 0.185)

    biased_init = GraspEstimate(
        grasp_ok=True,
        name="mug",
        source="rgbd_click_pca2d",
        position_m=(0.416, -0.006, floor_z + 0.085),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.068,
        height_m=0.085,
    )
    out = refine_grasp_from_close_rgbd(
        depth_image_to_meters(depth), intr, T_close, biased_init, floor_z_m=floor_z
    )
    assert out.success and out.refined is not None
    assert abs(out.refined.position_m[0] - 0.400) < 0.006
    assert abs(out.refined.position_m[1] - 0.000) < 0.006
    assert out.center_shift_m >= 0.012
    assert 0.050 <= out.recommended_open_width_m <= 0.075

    # Huge drift (> 65 mm) must fail safely with DRIFT_EXCEEDED
    far_init = GraspEstimate(
        grasp_ok=True,
        name="mug",
        source="rgbd_click_pca2d",
        position_m=(0.485, 0.000, floor_z + 0.085),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.055,
        height_m=0.085,
    )
    out_far = refine_grasp_from_close_rgbd(
        depth_image_to_meters(depth), intr, T_close, far_init, floor_z_m=floor_z, roi_radius_m=0.12, max_drift_m=0.04
    )
    assert not out_far.success and out_far.error_code == "DRIFT_EXCEEDED"


def test_task_executor_narrow_transit_and_2step_pre_grasp_order():
    """Verify strict MTC-style execution order:
    transit_narrow (20 mm) -> pick_up/over/above -> pre_grasp_refine -> pick_recenter -> pre_open (minimal) -> pick_descend -> pick_grasp."""
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    arm.pose = [350.0, 0.0, 420.0, 0.0, 180.0, 0.0]
    grip = _FakeGripperBackend(virtual_object_mm=None)  # In mid-air: no object between fingers yet
    grip.width_mm = 95.0  # Starts wide open!
    events = []
    refine_calls = []

    def on_ev(ev):
        events.append(ev)
        if ev.event == "close_gripper":
            grip.virtual_object_mm = 52.0  # Object now sits between fingers after descend

    def fake_refiner(init_t: GraspTarget, c: Constraints) -> RefineResult:
        refine_calls.append(init_t)
        # During transit & at pre-grasp arrival BEFORE refine, gripper MUST still be narrow (~20 mm)!
        assert grip.get_width_mm() <= 25.0, f"Gripper opened prematurely before refine: {grip.get_width_mm()}"
        refined = GraspTarget(
            grasp_ok=True,
            name=init_t.name,
            base_mm=[430.0, 12.0, 185.0],
            quat_xyzw=list(build_topdown_grasp_quat(20.0)),
            height_mm=86.0,
            width_mm=52.0,
            angle_deg=20.0,
            clearance_width_mm=90.0,
            source="refined(test)",
        )
        return RefineResult(
            success=True,
            refined_target=refined,
            center_shift_mm=12.0,
            yaw_shift_deg=20.0,
            recommended_open_width_mm=70.0,
        )

    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=on_ev, grasp_refiner=fake_refiner)
    target = GraspTarget(
        grasp_ok=True,
        name="cup",
        base_mm=[420.0, 0.0, 185.0],
        quat_xyzw=list(build_topdown_grasp_quat(0.0)),
        height_mm=86.0,
        width_mm=55.0,
        angle_deg=0.0,
        source="test",
    )
    cmd = TaskCommand(
        task_id="t_2step_order",
        action="PLACE_AT",
        target=target,
        destination=DestinationSpec(zone="place_default"),
        constraints=Constraints(enable_closed_loop_refine=True),
    )
    res = ex.run(cmd)
    assert res.status == TaskStatus.SUCCEEDED, res.message
    assert len(refine_calls) == 1

    ev_names = [e.event for e in events]
    assert "narrow_gripper_transit" in ev_names
    assert "move_to_pre_grasp" in ev_names
    assert "pre_grasp_refined" in ev_names
    assert "pre_open_gripper" in ev_names
    assert ev_names.index("narrow_gripper_transit") < ev_names.index("move_to_pre_grasp")
    assert ev_names.index("move_to_pre_grasp") < ev_names.index("pre_grasp_refined")
    assert ev_names.index("pre_grasp_refined") < ev_names.index("pre_open_gripper")
    assert ev_names.index("pre_open_gripper") < ev_names.index("descend_to_grasp")

    step_labels = [s.label for s in res.step_history]
    assert "transit_narrow" in step_labels
    assert "pick_recenter" in step_labels
    pre_open_step = next(s for s in res.step_history if s.label == "pre_open")
    assert abs(float(pre_open_step.final_width_mm) - 70.0) < 1.0


def test_default_bag_root_points_to_workspace_bag():
    p = default_bag_root()
    assert p.name == "bag"


def test_urdf_mesh_self_filter_loads_all_7_rg2_links_and_masks_surface():
    """Canonical URDF collision STL ConvexHull self-filter must load all 7 RG2 links,
    keep 4-bar parallel finger pads aligned, mask 100% of RG2 surface points, and preserve 100% of object points."""
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.008)
    assert tuple(sf.hulls.keys()) == RG2_LINK_NAMES
    for lname, hull in sf.hulls.items():
        assert hull.num_stl_triangles >= 500, f"Unexpected STL triangle count for {lname}: {hull.num_stl_triangles}"

    # Verify 4-bar parallelogram keeps both inner_finger pads parallel to rg2_base_link across openings
    T0 = np.eye(4, dtype=np.float64)
    for w_m in (0.015, 0.055, 0.100):
        tfs = compute_rg2_link_transforms(T0, width_m=w_m)
        assert np.allclose(tfs["rg2_left_inner_finger"][:3, :3], np.eye(3), atol=1e-6)
        R_z_pi = np.diag([-1.0, -1.0, 1.0])
        assert np.allclose(tfs["rg2_right_inner_finger"][:3, :3], R_z_pi, atol=1e-6)

    # Top-down gripper hovering above object: 100% robot removed, 0% object clipped
    T_rg2 = np.array(
        [[0.0, 1.0, 0.0, 0.40], [1.0, 0.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.52], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tfs = compute_rg2_link_transforms(T_rg2, width_m=0.025)
    rob_pts = sample_points_on_rg2_links(sf, tfs, points_per_link=80, seed=7)
    rng = np.random.default_rng(7)
    obj_pts = np.column_stack(
        [
            rng.uniform(0.37, 0.43, 200),
            rng.uniform(-0.03, 0.03, 200),
            rng.uniform(0.11, 0.22, 200),
        ]
    )
    mask_rob, per_link = sf.filter_points_base(rob_pts, tfs)
    mask_obj, _ = sf.filter_points_base(obj_pts, tfs)
    assert float(mask_rob.mean()) == 1.0
    assert int(mask_obj.sum()) == 0
    assert sum(per_link.values()) == rob_pts.shape[0]


def test_exp01_before_zslice_vs_after_urdf_mesh_scenarios_b_and_c():
    """Quantitative regression gate for Exp 01:
    - Scenario B (tall +75 mm protrusion): Z-slice clips object top; URDF STL mesh preserves >= 98% & recovers true top Z.
    - Scenario C (6-DoF horizontal side-grasp): Z-slice leaks RG2 fingers into target; URDF STL mesh removes 100% fingers."""
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.008)
    scenarios = {sc["id"]: sc for sc in _build_scenarios(sf, snapshot_npz=None)}

    # Scenario B: Tall protrusion
    _, m_b_before = _run_scenario(scenarios["B"], sf=None)
    _, m_b_after = _run_scenario(scenarios["B"], sf=sf)
    assert m_b_before["obj_preserved_pct"] < 90.0
    assert m_b_before["top_z_error_mm"] is not None and m_b_before["top_z_error_mm"] < -20.0
    assert m_b_after["success"]
    assert m_b_after["obj_preserved_pct"] >= 98.0
    assert m_b_after["robot_leakage_pct"] == 0.0
    assert m_b_after["top_z_error_mm"] is not None and abs(m_b_after["top_z_error_mm"]) < 18.0
    assert (m_b_after["top_z_error_mm"] - m_b_before["top_z_error_mm"]) > 20.0

    # Scenario C: 6-DoF horizontal side-grasp
    _, m_c_before = _run_scenario(scenarios["C"], sf=None)
    _, m_c_after = _run_scenario(scenarios["C"], sf=sf)
    assert (m_c_before["robot_leakage_pct"] > 5.0) or (not m_c_before["success"])
    assert m_c_after["success"]
    assert m_c_after["robot_removed_pct"] >= 99.0
    assert m_c_after["robot_leakage_pct"] == 0.0
    assert m_c_after["obj_preserved_pct"] >= 98.0
    assert m_c_after["center_error_xy_mm"] is not None and m_c_after["center_error_xy_mm"] < 6.0


def test_live_ros2_actions_services_and_dynamic_params(tmp_path):
    """Isolated ROS 2 integration test of canonical ExecuteTask.action, ManualMove.action,
    EstimateGrasp.srv, RefineGrasp.srv, QueryPoint3D.srv, and Dynamic SetParameters."""
    import rclpy
    from cobot2_control.task_executor_node import create_executor_node
    from cobot2_msgs.action import ExecuteTask, ManualMove
    from cobot2_msgs.srv import EstimateGrasp, QueryPoint3D, RefineGrasp
    from cobot2_perception.grasp_estimator_node import create_grasp_estimator_node
    from rcl_interfaces.msg import Parameter as RosParam, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    if not rclpy.ok():
        rclpy.init()

    arm = _FakeArmBackend()
    arm.pose = [350.0, 0.0, 420.0, 0.0, 180.0, 0.0]
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    grip.width_mm = 90.0
    est_node = create_grasp_estimator_node()
    exec_node = create_executor_node(
        arm_override=arm,
        gripper_override=grip,
        param_overrides={
            "environment": "mock",
            "use_rt_topics": False,
            "record_bag": True,
            "bag_dir": str(tmp_path / "bag"),
        },
    )
    client_node = Node("test_canonical_client")

    # Seed estimator with a synthetic close-range frame & TF lookup stub
    floor_z = 0.099
    depth = np.full((480, 640), 0.42 - floor_z, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 50 ** 2] = 0.42 - (floor_z + 0.085)
    T_cam = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.42], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    est_node._lookup_T_base_cam = lambda _frame: T_cam
    with est_node.depth_cond:
        est_node.latest_depth_m = depth_image_to_meters(depth)
        est_node.latest_depth_mono = time.monotonic() + 10.0  # Always fresh for unit test
        est_node.latest_info = (600.0, 600.0, 320.0, 240.0)

    ex = MultiThreadedExecutor(num_threads=6)
    for n in (est_node, exec_node, client_node):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    try:
        # 1) QueryPoint3D.srv
        q_cli = client_node.create_client(QueryPoint3D, "/cobot2/query_point_3d")
        assert q_cli.wait_for_service(timeout_sec=3.0)
        qf = q_cli.call_async(QueryPoint3D.Request(u=320, v=240))
        t0 = time.monotonic()
        while not qf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert qf.done() and qf.result().success
        assert abs(qf.result().point_base.point.x - 0.40) < 0.005

        # 2) EstimateGrasp.srv
        e_cli = client_node.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        assert e_cli.wait_for_service(timeout_sec=3.0)
        ef = e_cli.call_async(EstimateGrasp.Request(mode="click", role="primary", label="mug", u=320, v=240))
        t0 = time.monotonic()
        while not ef.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert ef.done() and ef.result().success
        est_target = ef.result().target

        # 3) Dynamic SetParameters on task_executor_node
        p_cli = client_node.create_client(SetParameters, "/cobot2_task_executor/set_parameters")
        assert p_cli.wait_for_service(timeout_sec=3.0)
        param = RosParam(
            name="safety_max_force_n",
            value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=32.0),
        )
        pf = p_cli.call_async(SetParameters.Request(parameters=[param]))
        t0 = time.monotonic()
        while not pf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert pf.done() and pf.result().results[0].successful
        assert exec_node._rt_params["safety_max_force_n"] == 32.0

        # 4) ExecuteTask.action with 2-step RefineGrasp.srv live RPC + MCAP bag recording!
        act_task = ActionClient(client_node, ExecuteTask, "/cobot2/execute_task")
        assert act_task.wait_for_server(timeout_sec=3.0)
        feedbacks = []
        goal = ExecuteTask.Goal()
        goal.goal.task_id = "int_2step_001"
        goal.goal.action = "PLACE_AT"
        goal.goal.target = est_target
        goal.goal.destination_zone = "place_default"
        goal.goal.enable_closed_loop_refine = True
        sf = act_task.send_goal_async(goal, feedback_callback=lambda m: feedbacks.append(m.feedback.step_label))
        t0 = time.monotonic()
        while not sf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        gh = sf.result()
        assert gh is not None and gh.accepted
        rf = gh.get_result_async()
        t0 = time.monotonic()
        while not rf.done() and time.monotonic() - t0 < 15.0:
            time.sleep(0.05)
        res = rf.result().result
        assert res.status == "SUCCEEDED", res.message
        assert "pre_grasp_refined" in feedbacks
        assert res.bag_path and Path(res.bag_path).is_dir()

        # 5) ManualMove.action (move_gripper + jog)
        grip.virtual_object_mm = None  # Free space gripper width test
        act_man = ActionClient(client_node, ManualMove, "/cobot2/manual_move")
        assert act_man.wait_for_server(timeout_sec=3.0)
        mg = ManualMove.Goal(command_type="move_gripper", gripper_width_m=0.045, gripper_force_n=15.0, force_guard=True)
        msf = act_man.send_goal_async(mg)
        t0 = time.monotonic()
        while not msf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        mgh = msf.result()
        assert mgh is not None and mgh.accepted
        mrf = mgh.get_result_async()
        t0 = time.monotonic()
        while not mrf.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        assert mrf.result().result.success
        assert abs(grip.get_width_mm() - 45.0) < 1.0

        # 6) Dynamic self_filter_mode toggle on cobot2_grasp_estimator + RViz2 debug MarkerArray/PointCloud2 + MCAP dashboard
        from sensor_msgs.msg import PointCloud2
        from visualization_msgs.msg import MarkerArray

        got_markers = []
        got_clouds = []
        client_node.create_subscription(MarkerArray, "/cobot2/self_filter_markers", lambda m: got_markers.append(m), 10)
        client_node.create_subscription(PointCloud2, "/cobot2/self_filter_cloud", lambda m: got_clouds.append(m), 10)

        T_rg2_stub = np.array(
            [[0.0, 1.0, 0.0, 0.40], [1.0, 0.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.52], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        est_node._lookup_rg2_link_transforms = lambda: compute_rg2_link_transforms(T_rg2_stub, width_m=0.020)

        ep_cli = client_node.create_client(SetParameters, "/cobot2_grasp_estimator/set_parameters")
        assert ep_cli.wait_for_service(timeout_sec=3.0)
        r_cli = client_node.create_client(RefineGrasp, "/cobot2/refine_grasp")
        assert r_cli.wait_for_service(timeout_sec=3.0)

        for mode_val, expected_tag in (("z_slice", "[z_slice]"), ("urdf_mesh", "[urdf_mesh]")):
            sp = RosParam(
                name="self_filter_mode",
                value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=mode_val),
            )
            spf = ep_cli.call_async(SetParameters.Request(parameters=[sp]))
            t0 = time.monotonic()
            while not spf.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            assert spf.done() and spf.result().results[0].successful

            rf_call = r_cli.call_async(RefineGrasp.Request(initial_target=est_target, roi_radius_m=0.085, max_drift_m=0.065))
            t0 = time.monotonic()
            while not rf_call.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            assert rf_call.done() and rf_call.result().success
            assert expected_tag in rf_call.result().message

        t0 = time.monotonic()
        while (not got_markers or not got_clouds) and time.monotonic() - t0 < 2.0:
            time.sleep(0.05)
        assert got_markers and len(got_markers[-1].markers) == 7
        assert got_clouds and got_clouds[-1].width > 0

        # Render contextual MCAP episode timeline PNG from the recorded bag!
        dash_png = tmp_path / "mcap_dashboard.png"
        dash_info = render_mcap_episode_dashboard(Path(res.bag_path), dash_png)
        assert dash_png.is_file() and dash_png.stat().st_size > 10_000
        assert dash_info["total_messages"] > 0
    finally:
        ex.shutdown()
        for n in (client_node, exec_node, est_node):
            n.destroy_node()
        rclpy.try_shutdown()
