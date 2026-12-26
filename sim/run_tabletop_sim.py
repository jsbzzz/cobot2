"""Isaac Sim 5.1.0 tabletop virtual hardware + ROS 2 Jazzy bridge (Doosan M0609 + RG2 + D435i).

Design boundaries (Sim-to-Real 3-layer separation):
  1. USD Stage     : Read-only initial blueprint. Static drive gains (stiffness/damping/maxForce)
                     are configured ONCE before timeline.play(); target positions are never written
                     back to USD during the simulation loop.
  2. PhysX Runtime : Joint control uses SingleArticulation + ArticulationAction tensor writes,
                     so GUI Stop cleanly rewinds the stage to its pristine initial state.
  3. Controller    : Timeline Stop -> Play emulates a robot controller reboot (re-initializes the
                     PhysX articulation view and clears queued command buffers). Task-level FSM
                     (place-back, return-home, retries) lives strictly in external ROS 2 nodes.

Runs under Isaac Sim Python 3.11 via:
  ./scripts/run_sim.sh sim/run_tabletop_sim.py --scene configs/scenes/tabletop_default.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from sim.kinematics import ARM_JOINTS, M0609Kinematics, rg2_joint_to_width, width_to_rg2_joints
from sim.world_builder import build_tabletop_world, load_yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROBOT_CFG = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i.yaml"
DEFAULT_SCENE_CFG = REPO_ROOT / "configs" / "scenes" / "tabletop_default.yaml"
DEFAULT_URDF = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CFG)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_CFG)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--pose", default="", help="Override scene robot_pose_preset")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to run (0 = until killed)")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-8:
        return np.eye(3)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _configure_static_drive_gains(
    stage,
    arm_stiffness: float,
    arm_damping: float,
    rg2_stiffness: float = 400.0,
    rg2_damping: float = 40.0,
    rg2_max_force: float = 50.0,
) -> None:
    """Configure static USD angular drive gains ONCE before simulation starts.

    Does NOT write runtime targetPosition back to USD, keeping the stage blueprint clean.
    """
    from pxr import UsdPhysics

    arm_names = set(ARM_JOINTS)
    rg2_names = set(width_to_rg2_joints(0.08).keys())
    for prim in stage.Traverse():
        name = prim.GetName()
        if name in arm_names:
            drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
            if drive.GetStiffnessAttr().Get() in (None, 0.0):
                drive.CreateStiffnessAttr(float(arm_stiffness))
            if drive.GetDampingAttr().Get() in (None, 0.0):
                drive.CreateDampingAttr(float(arm_damping))
        elif name in rg2_names:
            drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr(float(rg2_stiffness))
            drive.CreateDampingAttr(float(rg2_damping))
            drive.CreateMaxForceAttr(float(rg2_max_force))


def _set_initial_usd_joint_targets(stage, init_pose_deg: dict[str, float], init_rg2_deg: dict[str, float]) -> None:
    """Set initial pose ONLY once at scene creation so Stop rewinds cleanly to this pose."""
    from pxr import UsdPhysics

    targets = {}
    targets.update(init_pose_deg)
    targets.update(init_rg2_deg)
    for prim in stage.Traverse():
        name = prim.GetName()
        if name not in targets:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTargetPositionAttr(float(targets[name]))


def main() -> int:
    args = parse_args()
    robot_cfg = load_yaml(args.robot_config)
    scene_cfg = load_yaml(args.scene)
    kin = M0609Kinematics(args.urdf)

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    import omni.graph.core as og
    import omni.timeline
    import omni.usd
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Sdf, UsdGeom

    enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()

    # Import Isaac Sim's bundled Py 3.11 rclpy after enabling isaacsim.ros2.bridge
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32, String

    usd_ctx = omni.usd.get_context()
    usd_ctx.new_stage()
    stage = usd_ctx.get_stage()

    world = build_tabletop_world(stage, robot_cfg, scene_cfg, REPO_ROOT)
    simulation_app.update()

    # Initial pose values (set once on USD blueprint + used to flush controller buffer on reboot)
    preset_name = args.pose or scene_cfg["scene"].get("robot_pose_preset", "tabletop_ready")
    init_pose_deg = dict(robot_cfg["robot"]["poses_deg"][preset_name])
    init_q_rad = np.array([math.radians(init_pose_deg[j]) for j in ARM_JOINTS], dtype=np.float64)
    init_gripper_w = float(robot_cfg["gripper"]["max_open_width_m"])
    init_rg2_rad = width_to_rg2_joints(init_gripper_w)
    init_rg2_deg = {k: math.degrees(v) for k, v in init_rg2_rad.items()}

    drives = robot_cfg["robot"]["drive_defaults"]
    _configure_static_drive_gains(stage, drives["stiffness"], drives["damping"])
    _set_initial_usd_joint_targets(stage, init_pose_deg, init_rg2_deg)

    # Set up OmniGraph ROS 2 Bridge (Camera, Depth, CameraInfo, Overview, Clock, TF, JointState)
    topics = robot_cfg["topics"]
    cam_cfg = robot_cfg["camera"]
    keys = og.Controller.Keys
    create_nodes = [
        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
        ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("WristRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("RgbHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("DepthHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("CamInfoHelper", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ("ClockPub", "isaacsim.ros2.bridge.ROS2PublishClock"),
        ("TFPub", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
        ("JointPub", "isaacsim.ros2.bridge.ROS2PublishJointState"),
    ]
    set_values = [
        ("WristRP.inputs:cameraPrim", [Sdf.Path(world["wrist_cam_path"])]),
        ("WristRP.inputs:width", int(cam_cfg["width"])),
        ("WristRP.inputs:height", int(cam_cfg["height"])),
        ("WristRP.inputs:enabled", True),
        ("RgbHelper.inputs:topicName", topics["rgb"]),
        ("RgbHelper.inputs:frameId", cam_cfg["frame_id"]),
        ("RgbHelper.inputs:type", "rgb"),
        ("DepthHelper.inputs:topicName", topics["depth"]),
        ("DepthHelper.inputs:frameId", cam_cfg["frame_id"]),
        ("DepthHelper.inputs:type", "depth"),
        ("CamInfoHelper.inputs:topicName", topics["camera_info"]),
        ("CamInfoHelper.inputs:frameId", cam_cfg["frame_id"]),
        ("TFPub.inputs:targetPrims", [Sdf.Path(world["robot_root_path"])]),
        ("TFPub.inputs:topicName", topics["tf"]),
        ("JointPub.inputs:targetPrim", [Sdf.Path(world["robot_root_path"])]),
        ("JointPub.inputs:topicName", topics["joint_states"]),
    ]
    connect = [
        ("OnPlaybackTick.outputs:tick", "WristRP.inputs:execIn"),
        ("WristRP.outputs:execOut", "RgbHelper.inputs:execIn"),
        ("WristRP.outputs:execOut", "DepthHelper.inputs:execIn"),
        ("WristRP.outputs:execOut", "CamInfoHelper.inputs:execIn"),
        ("WristRP.outputs:renderProductPath", "RgbHelper.inputs:renderProductPath"),
        ("WristRP.outputs:renderProductPath", "DepthHelper.inputs:renderProductPath"),
        ("WristRP.outputs:renderProductPath", "CamInfoHelper.inputs:renderProductPath"),
        ("OnPlaybackTick.outputs:tick", "ClockPub.inputs:execIn"),
        ("ReadSimTime.outputs:simulationTime", "ClockPub.inputs:timeStamp"),
        ("OnPlaybackTick.outputs:tick", "TFPub.inputs:execIn"),
        ("ReadSimTime.outputs:simulationTime", "TFPub.inputs:timeStamp"),
        ("OnPlaybackTick.outputs:tick", "JointPub.inputs:execIn"),
        ("ReadSimTime.outputs:simulationTime", "JointPub.inputs:timeStamp"),
    ]
    if world["overview_cam_path"] is not None:
        ov_cfg = scene_cfg.get("overview_camera", {})
        create_nodes += [
            ("OverviewRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("OverviewHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ]
        set_values += [
            ("OverviewRP.inputs:cameraPrim", [Sdf.Path(world["overview_cam_path"])]),
            ("OverviewRP.inputs:width", int(ov_cfg.get("width", 640))),
            ("OverviewRP.inputs:height", int(ov_cfg.get("height", 480))),
            ("OverviewRP.inputs:enabled", True),
            ("OverviewHelper.inputs:topicName", topics["overview_rgb"]),
            ("OverviewHelper.inputs:frameId", "overview_cam"),
            ("OverviewHelper.inputs:type", "rgb"),
        ]
        connect += [
            ("OnPlaybackTick.outputs:tick", "OverviewRP.inputs:execIn"),
            ("OverviewRP.outputs:execOut", "OverviewHelper.inputs:execIn"),
            ("OverviewRP.outputs:renderProductPath", "OverviewHelper.inputs:renderProductPath"),
        ]

    og.Controller.edit(
        {"graph_path": "/World/ROS2BridgeGraph", "evaluator_name": "execution"},
        {keys.CREATE_NODES: create_nodes, keys.SET_VALUES: set_values, keys.CONNECT: connect},
    )

    # Lightweight rclpy virtual controller node (no task FSM logic here)
    rclpy.init()

    class SimBridgeNode(Node):
        def __init__(self):
            super().__init__("cobot2_isaac_bridge")
            self.arm_target_rad = init_q_rad.copy()
            self.measured_q_rad = init_q_rad.copy()
            self.measured_rg2_rad = init_rg2_rad["rg2_finger_joint"]
            self.gripper_target_w = init_gripper_w
            self.gripper_dirty = False
            self.accept_commands = True

            self.create_subscription(JointState, topics["joint_states"], self._on_joint_state, 10)
            self.create_subscription(JointState, topics["sim_joint_cmd"], self._on_joint_cmd, 10)
            self.create_subscription(PoseStamped, topics["sim_tcp_cmd"], self._on_tcp_cmd, 10)
            self.create_subscription(Float32, topics["sim_gripper_cmd"], self._on_gripper_cmd, 10)
            self.width_pub = self.create_publisher(Float32, topics["sim_gripper_width"], 10)
            self.obj_pub = self.create_publisher(String, "/sim/debug/object_poses", 10)

        def reset_controller_buffer(self) -> None:
            """Emulate robot controller reboot on timeline Stop -> Play."""
            self.arm_target_rad = init_q_rad.copy()
            self.measured_q_rad = init_q_rad.copy()
            self.measured_rg2_rad = init_rg2_rad["rg2_finger_joint"]
            self.gripper_target_w = init_gripper_w
            self.gripper_dirty = True

        def _on_joint_state(self, msg: JointState):
            by_name = dict(zip(msg.name, msg.position))
            for i, jn in enumerate(ARM_JOINTS):
                if jn in by_name:
                    self.measured_q_rad[i] = float(by_name[jn])
            if "rg2_finger_joint" in by_name:
                self.measured_rg2_rad = float(by_name["rg2_finger_joint"])

        def _on_joint_cmd(self, msg: JointState):
            if not self.accept_commands:
                return
            by_name = dict(zip(msg.name, msg.position))
            updated = False
            for i, jn in enumerate(ARM_JOINTS):
                if jn in by_name:
                    self.arm_target_rad[i] = float(by_name[jn])
                    updated = True
            if updated:
                print(f"[CMD] joint_cmd deg={np.round(np.degrees(self.arm_target_rad), 1)}", flush=True)

        def _on_tcp_cmd(self, msg: PoseStamped):
            if not self.accept_commands:
                return
            p = msg.pose.position
            q = msg.pose.orientation
            p_des = np.array([p.x, p.y, p.z], dtype=np.float64)
            R_des = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
            q_sol, pe, re, ok = kin.ik_tcp(p_des, R_des, self.measured_q_rad)
            if ok:
                self.arm_target_rad = q_sol
                print(
                    f"[CMD] tcp_cmd -> pos={np.round(p_des, 3)} OK (err={pe*1000:.2f}mm, {math.degrees(re):.2f}deg)",
                    flush=True,
                )
            else:
                print(
                    f"[WARN] tcp_cmd IK failed for pos={np.round(p_des, 3)} (err={pe*1000:.1f}mm, {math.degrees(re):.1f}deg)",
                    flush=True,
                )

        def _on_gripper_cmd(self, msg: Float32):
            if not self.accept_commands:
                return
            self.gripper_target_w = float(msg.data)
            self.gripper_dirty = True
            print(f"[CMD] gripper_cmd width={self.gripper_target_w*1000:.1f} mm", flush=True)

    bridge = SimBridgeNode()
    timeline = omni.timeline.get_timeline_interface()

    def init_articulation() -> tuple[SingleArticulation, np.ndarray, list[str], np.ndarray]:
        """Bind runtime PhysX SingleArticulation handle (must re-run after Stop -> Play)."""
        art = SingleArticulation(prim_path=world["robot_root_path"], name="m0609_rg2")
        art.initialize()
        dof_map = {name: idx for idx, name in enumerate(art.dof_names)}
        arm_indices = np.array([dof_map[j] for j in ARM_JOINTS], dtype=np.int32)
        rg2_names = list(init_rg2_rad.keys())
        rg2_indices = np.array([dof_map[j] for j in rg2_names], dtype=np.int32)
        return art, arm_indices, rg2_names, rg2_indices

    def apply_initial_physx_state(art, arm_indices, rg2_names, rg2_indices) -> np.ndarray:
        """Apply pristine startup pose directly to PhysX runtime (leaving USD untouched)."""
        rg2_q = np.array([init_rg2_rad[n] for n in rg2_names], dtype=np.float64)
        all_idx = np.concatenate([arm_indices, rg2_indices])
        all_q = np.concatenate([init_q_rad, rg2_q])
        art.set_joint_positions(all_q, joint_indices=all_idx)
        art.apply_action(ArticulationAction(joint_positions=all_q, joint_indices=all_idx))
        bridge.reset_controller_buffer()
        return init_q_rad.copy()

    # First Play & PhysX view binding
    timeline.play()
    simulation_app.update()
    articulation, arm_indices, rg2_names, rg2_indices = init_articulation()
    cmd_q_rad = apply_initial_physx_state(articulation, arm_indices, rg2_names, rg2_indices)

    for _ in range(90):
        simulation_app.update()
        rclpy.spin_once(bridge, timeout_sec=0.0)

    print(
        f"[INFO] SIM_READY scene={scene_cfg['scene']['name']} pose={preset_name} "
        f"objects={list(world['object_paths'].keys())} control=SingleArticulation",
        flush=True,
    )

    max_step_rad = math.radians(1.5)  # Smooth per-tick arm interpolation (~90 deg/s at 60Hz)
    step_idx = 0
    needs_reinit = False
    t0 = time.monotonic()

    while simulation_app.is_running():
        is_stopped = timeline.is_stopped()
        is_playing = timeline.is_playing()

        if is_stopped:
            if not needs_reinit:
                print("[INFO] Timeline STOPPED -> virtual controller powered off (buffer will reset on Play).", flush=True)
                needs_reinit = True
            bridge.accept_commands = False
            # Drain any commands sent while stopped so they don't fire on next Play.
            rclpy.spin_once(bridge, timeout_sec=0.0)
            simulation_app.update()
            continue

        if is_playing and needs_reinit:
            # Controller reboot on Stop -> Play: re-bind fresh PhysX view & clear command buffer.
            print("[INFO] Timeline PLAY after STOP -> re-initializing SingleArticulation & flushing controller buffer.", flush=True)
            bridge.accept_commands = False
            simulation_app.update()
            articulation, arm_indices, rg2_names, rg2_indices = init_articulation()
            cmd_q_rad = apply_initial_physx_state(articulation, arm_indices, rg2_names, rg2_indices)
            for _ in range(30):
                simulation_app.update()
                rclpy.spin_once(bridge, timeout_sec=0.0)
            # Clear anything received during warmup too.
            bridge.reset_controller_buffer()
            cmd_q_rad = init_q_rad.copy()
            bridge.accept_commands = True
            needs_reinit = False
            print("[INFO] SIM_REBOOT_READY (controller buffer clean).", flush=True)

        if not is_playing:
            # Paused state: keep UI responsive without stepping controller.
            bridge.accept_commands = False
            rclpy.spin_once(bridge, timeout_sec=0.0)
            simulation_app.update()
            continue

        bridge.accept_commands = True
        rclpy.spin_once(bridge, timeout_sec=0.0)

        # Smoothly step arm targets via PhysX runtime ArticulationAction (zero USD writes)
        delta = bridge.arm_target_rad - cmd_q_rad
        max_d = float(np.max(np.abs(delta)))
        if max_d > 1e-4:
            if max_d > max_step_rad:
                cmd_q_rad = cmd_q_rad + delta * (max_step_rad / max_d)
            else:
                cmd_q_rad = bridge.arm_target_rad.copy()
            articulation.apply_action(
                ArticulationAction(joint_positions=cmd_q_rad, joint_indices=arm_indices)
            )

        if bridge.gripper_dirty:
            rg2_map = width_to_rg2_joints(bridge.gripper_target_w)
            rg2_q = np.array([rg2_map[n] for n in rg2_names], dtype=np.float64)
            articulation.apply_action(
                ArticulationAction(joint_positions=rg2_q, joint_indices=rg2_indices)
            )
            bridge.gripper_dirty = False

        simulation_app.update()
        step_idx += 1

        if step_idx % 6 == 0:
            w_msg = Float32()
            w_msg.data = float(rg2_joint_to_width(bridge.measured_rg2_rad))
            bridge.width_pub.publish(w_msg)

        if step_idx % 15 == 0 and world["object_paths"]:
            xcache = UsdGeom.XformCache()
            poses = {}
            for name, path in world["object_paths"].items():
                prim = stage.GetPrimAtPath(path)
                if prim.IsValid():
                    t = xcache.GetLocalToWorldTransform(prim).ExtractTranslation()
                    poses[name] = [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)]
            bridge.obj_pub.publish(String(data=json.dumps(poses)))

        if args.duration > 0 and (time.monotonic() - t0) >= args.duration:
            break

    timeline.stop()
    bridge.destroy_node()
    rclpy.shutdown()
    simulation_app.close()
    print("[INFO] Clean shutdown.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
