"""Isaac Sim 5.1.0 virtual hardware + ROS 2 Jazzy bridge (Doosan M0609 + RG2 + D435i).

Drop-in hardware contract aligned with `cobot2_sim` (Gazebo) so `gz_rg2_bridge_node`,
`gz_ft_and_button_bridge`, `cobot2_perception`, `cobot2_control`, and `cobot2_hmi` run
with ZERO code changes:
  - Camera/TF/Clock : /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw,
                      /camera/color/camera_info, /overview/image_raw, /tf, /clock
  - Arm             : /dsr01/joint_states (pub), /sim/robot/joint_cmd & /sim/robot/tcp_cmd (sub)
  - RG2 6-axis      : /sim/rg2/joint_states (pub, 50 Hz), /sim/rg2/<joint>/cmd_pos (sub, Float64)
                      (plus /sim/gripper/cmd & /sim/gripper/width compatibility)
  - F/T & Switch    : /sim/wrist_wrench (WrenchStamped), /sim/switch_panel/joint_states (JointState)

Design boundaries (Sim-to-Real 3-layer separation):
  1. USD Stage     : Read-only initial blueprint. Static drive gains and initial targets are set
                     ONCE before timeline.play(); runtime never overwrites USD attributes.
  2. PhysX Runtime : Joint control uses SingleArticulation + ArticulationAction tensor writes.
  3. Controller    : Timeline Stop -> Play emulates a controller reboot (re-binds PhysX view &
                     flushes command buffer). Task FSM lives strictly in external ROS 2 nodes.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import time
from pathlib import Path

import numpy as np

from sim.kinematics import (
    ARM_JOINTS,
    M0609Kinematics,
    RG2_MIMIC_MAP,
    rg2_joint_to_width,
    width_to_rg2_joints,
)
from sim.world_builder import build_tabletop_world, load_yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROBOT_CFG = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i_real.yaml"
DEFAULT_SCENE_CFG = REPO_ROOT / "configs" / "scenes" / "assistive_room.yaml"
DEFAULT_URDF = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"
RG2_JOINT_NAMES = tuple(RG2_MIMIC_MAP.keys())
# Only the two outer knuckles are actuated; inner knuckles/fingers follow passively via USD closed-loop pins.
RG2_ACTIVE_JOINTS = ("rg2_finger_joint", "rg2_right_outer_knuckle_joint")
RG2_ACTIVE_INDICES_IN_RG2 = (RG2_JOINT_NAMES.index("rg2_finger_joint"), RG2_JOINT_NAMES.index("rg2_right_outer_knuckle_joint"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CFG)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_CFG)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--pose", default="", help="Override scene robot_pose_preset")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to run (0 = until killed)")
    parser.add_argument(
        "--arm-delay-s",
        type=float,
        default=-1.0,
        help="Arm command transport delay [s] (<0 auto-loads robot.arm_dynamics.cmd_to_actual_lag_s, else 0.0).",
    )
    parser.add_argument(
        "--ft-noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Inject stationary Gaussian F/T noise from robot_cfg.ft_sensor.hf_noise_std_n onto /sim/wrist_wrench (default: True for real_cal).",
    )
    parser.add_argument(
        "--rg2-max-speed-rad-s",
        type=float,
        default=-1.0,
        help="RG2 finger angular speed cap [rad/s] (<0 auto-loads gripper.closing_speed_m_s or calibrated ~0.567 rad/s; 0 disables ramp).",
    )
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
    rg2_stiffness: float = 80.0,
    rg2_damping: float = 4.0,
    rg2_max_force: float = 1.0,  # ~18.2 N/finger at 55 mm lever arm (matches OnRobot RG2 15-20 N continuous rating for side grasps)
) -> None:
    """Configure static USD angular drive gains ONCE before simulation starts."""
    from pxr import UsdPhysics

    arm_names = set(ARM_JOINTS)
    rg2_active = set(RG2_ACTIVE_JOINTS)
    for prim in stage.Traverse():
        name = prim.GetName()
        # Always override arm drive gains from robot config so stiff industrial PD tracking holds < 1 mm under gravity.
        if name in arm_names:
            drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr(float(arm_stiffness))
            drive.CreateDampingAttr(float(arm_damping))
        elif name in rg2_active:
            drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr(float(rg2_stiffness))
            drive.CreateDampingAttr(float(rg2_damping))
            drive.CreateMaxForceAttr(float(rg2_max_force))


def _set_initial_usd_joint_targets(stage, init_pose_deg: dict[str, float], init_rg2_deg: dict[str, float]) -> None:
    """Set initial pose ONLY once at scene creation so Stop rewinds cleanly to this pose."""
    from pxr import UsdPhysics

    targets = {}
    targets.update(init_pose_deg)
    for jn in RG2_ACTIVE_JOINTS:
        if jn in init_rg2_deg:
            targets[jn] = init_rg2_deg[jn]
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
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Sdf, UsdGeom

    enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()

    # Import Isaac Sim's bundled Py 3.11 rclpy after enabling isaacsim.ros2.bridge
    import rclpy
    from geometry_msgs.msg import PoseStamped, WrenchStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32, Float64, String

    usd_ctx = omni.usd.get_context()
    usd_ctx.new_stage()
    stage = usd_ctx.get_stage()

    world = build_tabletop_world(stage, robot_cfg, scene_cfg, REPO_ROOT)
    # Apply robot_cfg camera intrinsics/aperture at runtime so switching between
    # 640x480 default and real 1280x720 D435i profiles requires no USD rebuild.
    cam_cfg = robot_cfg["camera"]
    wrist_cam_prim = stage.GetPrimAtPath(world["wrist_cam_path"])
    if wrist_cam_prim.IsValid():
        wcam = UsdGeom.Camera(wrist_cam_prim)
        if "horizontal_aperture_mm" in cam_cfg:
            wcam.CreateHorizontalApertureAttr(float(cam_cfg["horizontal_aperture_mm"]))
        if "vertical_aperture_mm" in cam_cfg:
            wcam.CreateVerticalApertureAttr(float(cam_cfg["vertical_aperture_mm"]))
        if "focal_length_mm" in cam_cfg:
            wcam.CreateFocalLengthAttr(float(cam_cfg["focal_length_mm"]))
    simulation_app.update()

    # Initial pose values (set once on USD blueprint + used to flush controller buffer on reboot)
    preset_name = args.pose or scene_cfg["scene"].get("robot_pose_preset", "lookout")
    init_pose_deg = dict(robot_cfg["robot"]["poses_deg"][preset_name])
    # Rotate initial J1 with scene azimuth so link_2 clears rotated tabletop fixtures on spawn & reset.
    base_azimuth_deg = float(scene_cfg["scene"].get("base_azimuth_deg", 0.0))
    if abs(base_azimuth_deg) > 1e-6:
        j1_deg = ((float(init_pose_deg["joint_1"]) + base_azimuth_deg + 180.0) % 360.0) - 180.0
        init_pose_deg["joint_1"] = j1_deg
        print(
            f"[INFO] Scene base_azimuth_deg={base_azimuth_deg:+.1f} -> init joint_1={j1_deg:+.1f} deg",
            flush=True,
        )
    init_q_rad = np.array([math.radians(init_pose_deg[j]) for j in ARM_JOINTS], dtype=np.float64)
    init_gripper_w = float(robot_cfg["gripper"]["max_open_width_m"])
    init_rg2_map = width_to_rg2_joints(init_gripper_w)
    init_rg2_q = np.array([init_rg2_map[n] for n in RG2_JOINT_NAMES], dtype=np.float64)
    init_rg2_deg = {k: math.degrees(v) for k, v in init_rg2_map.items()}

    drives = robot_cfg["robot"]["drive_defaults"]
    _configure_static_drive_gains(stage, drives["stiffness"], drives["damping"])
    _set_initial_usd_joint_targets(stage, init_pose_deg, init_rg2_deg)

    # Set up OmniGraph ROS 2 Bridge (Camera, Depth, CameraInfo, Overview, Clock, TF, JointState)
    topics = robot_cfg.get("topics", {
        "rgb": "/camera/color/image_raw",
        "depth": "/camera/aligned_depth_to_color/image_raw",
        "camera_info": "/camera/color/camera_info",
        "overview_rgb": "/overview/image_raw",
        "tf": "/tf",
        "clock": "/clock",
        "joint_states": "/dsr01/joint_states",
        "sim_joint_cmd": "/sim/robot/joint_cmd",
        "sim_tcp_cmd": "/sim/robot/tcp_cmd",
        "sim_gripper_cmd": "/sim/gripper/cmd",
        "sim_gripper_width": "/sim/gripper/width",
    })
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
    # Exact ROS optical frame matching D435iCam's +optical_z_offset_m forward shift
    optical_z_offset_m = float(cam_cfg.get("optical_z_offset_m", 0.015))
    cam_optical_frame = "d435i_optical_frame" if abs(optical_z_offset_m) > 1e-6 else cam_cfg["frame_id"]

    set_values = [
        ("WristRP.inputs:cameraPrim", [Sdf.Path(world["wrist_cam_path"])]),
        ("WristRP.inputs:width", int(cam_cfg["width"])),
        ("WristRP.inputs:height", int(cam_cfg["height"])),
        ("WristRP.inputs:enabled", True),
        ("RgbHelper.inputs:topicName", topics["rgb"]),
        ("RgbHelper.inputs:frameId", cam_optical_frame),
        ("RgbHelper.inputs:type", "rgb"),
        ("DepthHelper.inputs:topicName", topics["depth"]),
        ("DepthHelper.inputs:frameId", cam_optical_frame),
        ("DepthHelper.inputs:type", "depth"),
        ("CamInfoHelper.inputs:topicName", topics["camera_info"]),
        ("CamInfoHelper.inputs:frameId", cam_optical_frame),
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

    rclpy.init()

    class SimBridgeNode(Node):
        def __init__(self):
            super().__init__("cobot2_isaac_bridge")
            self.arm_target_rad = init_q_rad.copy()
            self.measured_q_rad = init_q_rad.copy()
            self.rg2_target_rad = init_rg2_q.copy()
            self.rg2_dirty = False
            self.accept_commands = True
            self.pending_reset: dict | None = None
            self._cb_count = 0

            # Arm commands
            self.create_subscription(JointState, topics["joint_states"], self._on_joint_state, 10)
            self.create_subscription(JointState, topics["sim_joint_cmd"], self._on_joint_cmd, 10)
            self.create_subscription(PoseStamped, topics["sim_tcp_cmd"], self._on_tcp_cmd, 10)

            # Harness-only episode reset & DR command (never used by core ROS 2 robot nodes)
            self.create_subscription(String, "/sim/reset_scene", self._on_reset_scene, 10)
            self.reset_done_pub = self.create_publisher(String, "/sim/reset_done", 10)

            # RG2 commands: both cobot2_sim/gz_rg2_bridge_node 6-axis Float64 topics AND legacy Float32 width
            self.create_subscription(Float32, topics["sim_gripper_cmd"], self._on_gripper_width_cmd, 10)
            for idx, jname in enumerate(RG2_JOINT_NAMES):
                self.create_subscription(
                    Float64,
                    f"/sim/rg2/{jname}/cmd_pos",
                    lambda msg, i=idx: self._on_rg2_joint_cmd(i, msg),
                    10,
                )

            # Outputs consumed by gz_rg2_bridge_node, gz_ft_and_button_bridge, and debug probes
            self.rg2_js_pub = self.create_publisher(JointState, "/sim/rg2/joint_states", 10)
            self.wrench_pub = self.create_publisher(WrenchStamped, "/sim/wrist_wrench", 10)
            self.switch_js_pub = self.create_publisher(JointState, "/sim/switch_panel/joint_states", 10)
            self.width_pub = self.create_publisher(Float32, topics["sim_gripper_width"], 10)
            self.obj_pub = self.create_publisher(String, "/sim/debug/object_poses", 10)
            self.obj_state_pub = self.create_publisher(String, "/sim/debug/object_states", 10)

        def reset_controller_buffer(self) -> None:
            self.arm_target_rad = init_q_rad.copy()
            self.measured_q_rad = init_q_rad.copy()
            self.rg2_target_rad = init_rg2_q.copy()
            self.rg2_dirty = True

        def _on_joint_state(self, msg: JointState):
            self._cb_count += 1
            by_name = dict(zip(msg.name, msg.position))
            for i, jn in enumerate(ARM_JOINTS):
                if jn in by_name:
                    self.measured_q_rad[i] = float(by_name[jn])

        def _on_joint_cmd(self, msg: JointState):
            self._cb_count += 1
            if not self.accept_commands:
                return
            by_name = dict(zip(msg.name, msg.position))
            for i, jn in enumerate(ARM_JOINTS):
                if jn in by_name:
                    self.arm_target_rad[i] = float(by_name[jn])

        def _on_tcp_cmd(self, msg: PoseStamped):
            self._cb_count += 1
            if not self.accept_commands:
                return
            p = msg.pose.position
            q = msg.pose.orientation
            p_des = np.array([p.x, p.y, p.z], dtype=np.float64)
            R_des = _quat_xyzw_to_rotmat(q.x, q.y, q.z, q.w)
            q_sol, pe, re, ok = kin.ik_tcp(p_des, R_des, self.measured_q_rad)
            if ok:
                self.arm_target_rad = q_sol
            else:
                print(f"[WARN] tcp_cmd IK failed for pos={np.round(p_des, 3)}", flush=True)

        def _on_gripper_width_cmd(self, msg: Float32):
            self._cb_count += 1
            if not self.accept_commands:
                return
            rmap = width_to_rg2_joints(float(msg.data))
            self.rg2_target_rad = np.array([rmap[n] for n in RG2_JOINT_NAMES], dtype=np.float64)
            self.rg2_dirty = True

        def _on_rg2_joint_cmd(self, idx: int, msg: Float64):
            self._cb_count += 1
            if not self.accept_commands:
                return
            self.rg2_target_rad[idx] = float(msg.data)
            self.rg2_dirty = True

        def _on_reset_scene(self, msg: String):
            self._cb_count += 1
            try:
                self.pending_reset = json.loads(msg.data) if msg.data else {}
            except Exception as exc:
                print(f"[WARN] Invalid /sim/reset_scene JSON: {exc}", flush=True)
                self.pending_reset = {}

    def drain_bridge(node: Node, max_iters: int = 64) -> int:
        """Process all queued ROS 2 callbacks (single spin_once only pops ONE callback)."""
        drained = 0
        for _ in range(max_iters):
            before = node._cb_count
            rclpy.spin_once(node, timeout_sec=0.0)
            if node._cb_count == before:
                break
            drained += 1
        return drained

    bridge = SimBridgeNode()
    timeline = omni.timeline.get_timeline_interface()

    def init_articulation():
        """Bind runtime PhysX SingleArticulation handle (must re-run after Stop -> Play)."""
        art = SingleArticulation(prim_path=world["robot_root_path"], name="m0609_rg2")
        art.initialize()
        dof_map = {name: idx for idx, name in enumerate(art.dof_names)}
        arm_indices = np.array([dof_map[j] for j in ARM_JOINTS], dtype=np.int32)
        rg2_indices = np.array([dof_map[j] for j in RG2_JOINT_NAMES], dtype=np.int32)
        rg2_active_indices = np.array([dof_map[j] for j in RG2_ACTIVE_JOINTS], dtype=np.int32)
        # Look up body index of rg2_base_link (1.0 kg wrist gripper) for clean F/T measurement
        body_names = list(getattr(art._articulation_view, "body_names", []))
        if "rg2_base_link" in body_names:
            wrist_body_idx = body_names.index("rg2_base_link")
            wrist_frame_id = "rg2_base_link"
        else:
            wrist_body_idx = int(dof_map.get("joint_6", arm_indices[-1])) + 1
            wrist_frame_id = "tool0"
        return art, arm_indices, rg2_indices, rg2_active_indices, wrist_body_idx, wrist_frame_id

    def apply_initial_physx_state(art, arm_indices, rg2_indices, rg2_active_indices) -> np.ndarray:
        all_idx = np.concatenate([arm_indices, rg2_indices])
        all_q = np.concatenate([init_q_rad, init_rg2_q])
        art.set_joint_positions(all_q, joint_indices=all_idx)
        active_q = np.concatenate([init_q_rad, init_rg2_q[list(RG2_ACTIVE_INDICES_IN_RG2)]])
        active_idx = np.concatenate([arm_indices, rg2_active_indices])
        art.apply_action(ArticulationAction(joint_positions=active_q, joint_indices=active_idx))
        bridge.reset_controller_buffer()
        return init_q_rad.copy()

    def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], dtype=np.float64)

    def init_rigid_objects() -> tuple[dict[str, SingleRigidPrim], dict[str, tuple[np.ndarray, np.ndarray]]]:
        rprims: dict[str, SingleRigidPrim] = {}
        defaults: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, path in world["object_paths"].items():
            rp = SingleRigidPrim(prim_path=path, name=f"obj_{name}")
            rp.initialize()
            pos, quat = rp.get_world_pose()
            rprims[name] = rp
            defaults[name] = (np.asarray(pos, dtype=np.float64).copy(), np.asarray(quat, dtype=np.float64).copy())
        return rprims, defaults

    timeline.play()
    simulation_app.update()
    articulation, arm_indices, rg2_indices, rg2_active_indices, wrist_body_idx, wrist_frame_id = init_articulation()
    cmd_q_rad = apply_initial_physx_state(articulation, arm_indices, rg2_indices, rg2_active_indices)

    for _ in range(90):
        simulation_app.update()
        rclpy.spin_once(bridge, timeout_sec=0.0)

    obj_prims, default_obj_poses = init_rigid_objects()

    from sim.sim_calibration import (
        CommandDelayBuffer,
        compute_arm_delay_ticks,
        resolve_arm_delay_seconds,
        resolve_rg2_max_step_rad,
        step_toward_target,
    )

    sim_hz_nominal = 60.0
    arm_delay_s = resolve_arm_delay_seconds(robot_cfg, cli_override_s=args.arm_delay_s)
    arm_delay_ticks = compute_arm_delay_ticks(arm_delay_s, sim_hz_nominal)
    arm_delay_buf = CommandDelayBuffer(arm_delay_ticks, init_q_rad)
    rg2_max_step_rad = resolve_rg2_max_step_rad(
        robot_cfg, sim_hz_nominal, cli_override_rad_s=args.rg2_max_speed_rad_s
    )
    cmd_rg2_rad = init_rg2_q.copy()
    ft_noise_cfg = (robot_cfg.get("ft_sensor") or {}).get("hf_noise_std_n", [0.0, 0.0, 0.0])
    ft_noise_std = np.asarray(ft_noise_cfg[:3], dtype=np.float64) if args.ft_noise else np.zeros(3, dtype=np.float64)
    ft_rng = np.random.default_rng(42)

    print(
        f"[INFO] SIM_READY scene={scene_cfg['scene']['name']} pose={preset_name} "
        f"floor_z={world['floor_z_m']:.3f}m objects={list(world['object_paths'].keys())} "
        f"switches={list(world['switch_buttons'].keys())} control=SingleArticulation "
        f"arm_delay={arm_delay_s*1000:.0f}ms({arm_delay_ticks}ticks) "
        f"rg2_step={rg2_max_step_rad:.4f}rad/tick ft_noise={bool(args.ft_noise)}",
        flush=True,
    )

    max_step_rad = math.radians(2.5)  # Allow smooth 50 Hz streamed trajectories without lag
    step_idx = 0
    needs_reinit = False
    wrench_buf: deque[np.ndarray] = deque(maxlen=7)
    t0 = time.monotonic()

    while simulation_app.is_running():
        is_stopped = timeline.is_stopped()
        is_playing = timeline.is_playing()

        if is_stopped:
            if not needs_reinit:
                print("[INFO] Timeline STOPPED -> controller powered off.", flush=True)
                needs_reinit = True
            bridge.accept_commands = False
            rclpy.spin_once(bridge, timeout_sec=0.0)
            simulation_app.update()
            continue

        if is_playing and needs_reinit:
            print("[INFO] Timeline PLAY after STOP -> re-initializing SingleArticulation & flushing buffer.", flush=True)
            bridge.accept_commands = False
            simulation_app.update()
            articulation, arm_indices, rg2_indices, rg2_active_indices, wrist_body_idx, wrist_frame_id = init_articulation()
            cmd_q_rad = apply_initial_physx_state(articulation, arm_indices, rg2_indices, rg2_active_indices)
            for _ in range(30):
                simulation_app.update()
                rclpy.spin_once(bridge, timeout_sec=0.0)
            obj_prims, default_obj_poses = init_rigid_objects()
            bridge.reset_controller_buffer()
            cmd_q_rad = init_q_rad.copy()
            cmd_rg2_rad = init_rg2_q.copy()
            arm_delay_buf.reset(init_q_rad)
            bridge.accept_commands = True
            needs_reinit = False
            print("[INFO] SIM_REBOOT_READY", flush=True)

        if not is_playing:
            bridge.accept_commands = False
            rclpy.spin_once(bridge, timeout_sec=0.0)
            simulation_app.update()
            continue

        bridge.accept_commands = True
        drain_bridge(bridge, max_iters=64)

        # Harness-only fast episode reset (/sim/reset_scene) via PhysX runtime APIs
        if bridge.pending_reset is not None:
            req = bridge.pending_reset
            bridge.pending_reset = None
            req_id = str(req.get("request_id", ""))
            # Reject and fully drain stale cross-topic commands queued before reset
            bridge.accept_commands = False
            n_pre_drain = drain_bridge(bridge, max_iters=2048)
            time.sleep(0.08)
            n_pre_drain += drain_bridge(bridge, max_iters=2048)
            # Optional lighting randomization (Domain Randomization)
            if "dome_intensity" in req:
                dome_p = stage.GetPrimAtPath("/World/DomeLight")
                if dome_p.IsValid():
                    dome_p.GetAttribute("inputs:intensity").Set(float(req["dome_intensity"]))
            if "key_intensity" in req:
                key_p = stage.GetPrimAtPath("/World/KeyLight")
                if key_p.IsValid():
                    key_p.GetAttribute("inputs:intensity").Set(float(req["key_intensity"]))

            # Arm & RG2 reset
            req_arm_deg = req.get("arm_joints_deg")
            target_arm_rad = np.radians(req_arm_deg) if (req_arm_deg and len(req_arm_deg) == 6) else init_q_rad.copy()
            req_rg2_w = float(req.get("rg2_width_m", 0.110))
            rmap = width_to_rg2_joints(req_rg2_w)
            target_rg2_rad = np.array([rmap[n] for n in RG2_JOINT_NAMES], dtype=np.float64)

            all_idx = np.concatenate([arm_indices, rg2_indices])
            all_q = np.concatenate([target_arm_rad, target_rg2_rad])
            articulation.set_joint_positions(all_q, joint_indices=all_idx)
            articulation.set_joint_velocities(np.zeros_like(all_q), joint_indices=all_idx)
            active_idx = np.concatenate([arm_indices, rg2_active_indices])
            active_q = np.concatenate([target_arm_rad, target_rg2_rad[list(RG2_ACTIVE_INDICES_IN_RG2)]])
            articulation.apply_action(ArticulationAction(joint_positions=active_q, joint_indices=active_idx))
            bridge.arm_target_rad = target_arm_rad.copy()
            bridge.measured_q_rad = target_arm_rad.copy()
            bridge.rg2_target_rad = target_rg2_rad.copy()
            bridge.rg2_dirty = False
            cmd_q_rad = target_arm_rad.copy()
            arm_delay_buf.reset(target_arm_rad)

            # Reset dynamic object poses via SingleRigidPrim (never mutating USD during play)
            obj_overrides = req.get("objects", {})
            zero_v = np.zeros(3, dtype=np.float64)
            for name, rp in obj_prims.items():
                def_pos, def_quat = default_obj_poses[name]
                ov = obj_overrides.get(name, {})
                if "pos_m" in ov:
                    new_pos = np.asarray(ov["pos_m"], dtype=np.float64)
                else:
                    new_pos = def_pos + np.array([float(ov.get("dx_m", 0.0)), float(ov.get("dy_m", 0.0)), 0.0], dtype=np.float64)
                dyaw_rad = math.radians(float(ov.get("dyaw_deg", 0.0)))
                if abs(dyaw_rad) > 1e-6:
                    qz = np.array([math.cos(dyaw_rad * 0.5), 0.0, 0.0, math.sin(dyaw_rad * 0.5)], dtype=np.float64)
                    new_quat = _quat_mul_wxyz(qz, def_quat)
                else:
                    new_quat = def_quat
                rp.set_world_pose(position=new_pos, orientation=new_quat)
                rp.set_linear_velocity(zero_v)
                rp.set_angular_velocity(zero_v)

            wrench_buf.clear()
            settle_steps = int(req.get("settle_steps", 25))
            for _ in range(settle_steps):
                simulation_app.update()
                drain_bridge(bridge, max_iters=64)
            # Re-affirm target pose & fully drain any stale commands before re-enabling acceptance
            bridge.arm_target_rad = target_arm_rad.copy()
            bridge.rg2_target_rad = target_rg2_rad.copy()
            bridge.rg2_dirty = False
            cmd_q_rad = target_arm_rad.copy()
            cmd_rg2_rad = target_rg2_rad.copy()
            arm_delay_buf.reset(target_arm_rad)
            n_post_drain = drain_bridge(bridge, max_iters=2048)
            bridge.accept_commands = True
            # Re-broadcast object poses immediately after reset & log any instability
            poses_now = {}
            max_drift_m = 0.0
            drift_name = ""
            for name, rp in obj_prims.items():
                p_now, _ = rp.get_world_pose()
                poses_now[name] = [round(float(p_now[0]), 4), round(float(p_now[1]), 4), round(float(p_now[2]), 4)]
                def_pos, _ = default_obj_poses[name]
                ov = obj_overrides.get(name, {})
                exp_pos = np.asarray(ov["pos_m"], dtype=np.float64) if "pos_m" in ov else (
                    def_pos + np.array([float(ov.get("dx_m", 0.0)), float(ov.get("dy_m", 0.0)), 0.0], dtype=np.float64)
                )
                d = float(np.linalg.norm(np.asarray(p_now, dtype=np.float64) - exp_pos))
                if d > max_drift_m:
                    max_drift_m = d
                    drift_name = name
            rg2_after = articulation.get_joint_positions(joint_indices=rg2_indices)
            arm_after = articulation.get_joint_positions(joint_indices=arm_indices)
            w_after_mm = float(rg2_joint_to_width(float(rg2_after[0]))) * 1000.0 if rg2_after is not None else -1.0
            arm_err_deg = float(np.max(np.abs(np.degrees(arm_after - target_arm_rad)))) if arm_after is not None else -1.0
            print(
                f"[RESET] id={req_id} w_mm={w_after_mm:.1f} arm_err_deg={arm_err_deg:.2f} "
                f"max_drift={max_drift_m*1000:.1f}mm({drift_name}) drained={n_pre_drain}+{n_post_drain}",
                flush=True,
            )
            bridge.obj_pub.publish(String(data=json.dumps(poses_now)))
            states_now = {}
            for name, rp in obj_prims.items():
                p_now, q_wxyz = rp.get_world_pose()
                states_now[name] = {
                    "pos_m": [round(float(p_now[0]), 4), round(float(p_now[1]), 4), round(float(p_now[2]), 4)],
                    "quat_xyzw": [round(float(q_wxyz[1]), 5), round(float(q_wxyz[2]), 5), round(float(q_wxyz[3]), 5), round(float(q_wxyz[0]), 5)],
                }
            bridge.obj_state_pub.publish(String(data=json.dumps(states_now)))
            bridge.reset_done_pub.publish(String(data=json.dumps({
                "ok": True,
                "request_id": req_id,
                "objects": poses_now,
                "object_states": states_now,
                "rg2_width_mm": round(w_after_mm, 1),
                "arm_err_deg": round(arm_err_deg, 2),
                "max_drift_mm": round(max_drift_m * 1000.0, 1),
            })))
            continue

        # Apply arm targets via optional calibrated transport delay buffer + PhysX ArticulationAction
        delayed_arm_target = arm_delay_buf.push_and_pop(bridge.arm_target_rad)
        delta = delayed_arm_target - cmd_q_rad
        max_d = float(np.max(np.abs(delta)))
        if max_d > 1e-4:
            if max_d > max_step_rad:
                cmd_q_rad = cmd_q_rad + delta * (max_step_rad / max_d)
            else:
                cmd_q_rad = delayed_arm_target.copy()
            articulation.apply_action(
                ArticulationAction(joint_positions=cmd_q_rad, joint_indices=arm_indices)
            )

        if rg2_max_step_rad > 0.0:
            next_rg2, rg2_moved = step_toward_target(cmd_rg2_rad, bridge.rg2_target_rad, rg2_max_step_rad)
            if rg2_moved or bridge.rg2_dirty:
                cmd_rg2_rad = next_rg2
                active_targets = cmd_rg2_rad[list(RG2_ACTIVE_INDICES_IN_RG2)]
                articulation.apply_action(
                    ArticulationAction(joint_positions=active_targets, joint_indices=rg2_active_indices)
                )
                bridge.rg2_dirty = False
        elif bridge.rg2_dirty:
            cmd_rg2_rad = bridge.rg2_target_rad.copy()
            active_targets = cmd_rg2_rad[list(RG2_ACTIVE_INDICES_IN_RG2)]
            articulation.apply_action(
                ArticulationAction(joint_positions=active_targets, joint_indices=rg2_active_indices)
            )
            bridge.rg2_dirty = False

        simulation_app.update()
        step_idx += 1

        # Sample PhysX wrist reaction force every tick into a 7-tick median buffer to suppress 1-tick solver impulses
        try:
            forces = articulation.get_measured_joint_forces()
            if forces is not None and wrist_body_idx < len(forces):
                wrench_buf.append(np.asarray(forces[wrist_body_idx][:6], dtype=np.float64))
        except Exception:
            pass

        # Publish /sim/rg2/joint_states & /sim/wrist_wrench every 2 ticks
        if step_idx % 2 == 0:
            stamp = bridge.get_clock().now().to_msg()
            rg2_pos = articulation.get_joint_positions(joint_indices=rg2_indices)
            rg2_vel = articulation.get_joint_velocities(joint_indices=rg2_indices)
            if rg2_pos is not None:
                js = JointState()
                js.header.stamp = stamp
                js.name = list(RG2_JOINT_NAMES)
                js.position = [float(v) for v in rg2_pos]
                js.velocity = [float(v) for v in rg2_vel] if rg2_vel is not None else [0.0] * len(RG2_JOINT_NAMES)
                bridge.rg2_js_pub.publish(js)

                w_msg = Float32()
                w_msg.data = float(rg2_joint_to_width(float(rg2_pos[0])))
                bridge.width_pub.publish(w_msg)

            # Wrist 6-axis wrench from median-filtered PhysX reaction forces on rg2_base_link
            ws = WrenchStamped()
            ws.header.stamp = stamp
            ws.header.frame_id = wrist_frame_id
            if wrench_buf:
                f = np.median(np.stack(list(wrench_buf), axis=0), axis=0).copy()
                if args.ft_noise:
                    f[:3] += ft_rng.normal(0.0, ft_noise_std)
                ws.wrench.force.x = float(f[0])
                ws.wrench.force.y = float(f[1])
                ws.wrench.force.z = float(f[2])
                ws.wrench.torque.x = float(f[3])
                ws.wrench.torque.y = float(f[4])
                ws.wrench.torque.z = float(f[5])
            bridge.wrench_pub.publish(ws)

        # Publish spring switch panel pressed depths (/sim/switch_panel/joint_states)
        if step_idx % 3 == 0 and world["switch_buttons"]:
            xcache = UsdGeom.XformCache()
            sjs = JointState()
            sjs.header.stamp = bridge.get_clock().now().to_msg()
            names, positions = [], []
            for jname, (cap_path, rest_z) in world["switch_buttons"].items():
                prim = stage.GetPrimAtPath(cap_path)
                if prim.IsValid():
                    cur_z = float(xcache.GetLocalToWorldTransform(prim).ExtractTranslation()[2])
                    pressed_m = max(0.0, rest_z - cur_z)
                    names.append(jname)
                    positions.append(pressed_m)
            sjs.name = names
            sjs.position = positions
            bridge.switch_js_pub.publish(sjs)

        if step_idx % 15 == 0 and world["object_paths"]:
            xcache = UsdGeom.XformCache()
            poses = {}
            states = {}
            for name, path in world["object_paths"].items():
                prim = stage.GetPrimAtPath(path)
                if prim.IsValid():
                    mat = xcache.GetLocalToWorldTransform(prim)
                    t = mat.ExtractTranslation()
                    q = mat.RemoveScaleShear().ExtractRotationQuat()
                    qi = q.GetImaginary()
                    poses[name] = [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)]
                    states[name] = {
                        "pos_m": poses[name],
                        "quat_xyzw": [round(float(qi[0]), 5), round(float(qi[1]), 5), round(float(qi[2]), 5), round(float(q.GetReal()), 5)],
                    }
            bridge.obj_pub.publish(String(data=json.dumps(poses)))
            bridge.obj_state_pub.publish(String(data=json.dumps(states)))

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
