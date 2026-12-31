"""Unified ROS 2 Jazzy launch for cobot2 full stack on Isaac Sim 5.1.0.

Reuses cobot2_sim's gz_rg2_bridge_node and gz_ft_and_button_bridge alongside
cobot2_perception, cobot2_control, and cobot2_hmi with ZERO modifications to those packages.

Start Isaac Sim in Terminal 1:
  ./scripts/run_sim.sh sim/run_tabletop_sim.py --scene configs/scenes/assistive_room.yaml

Start this ROS 2 stack in Terminal 2:
  ./scripts/run_cobot2_stack.sh

Optional HMI in Terminal 3:
  source /opt/ros/jazzy/setup.bash && source install/setup.bash && ros2 run cobot2_hmi cobot2_hmi
"""

from __future__ import annotations

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

REPO_ROOT = Path(__file__).resolve().parent.parent


def generate_launch_description() -> LaunchDescription:
    urdf_default = str(REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf")
    dsr_script = str(REPO_ROOT / "sim" / "isaac_dsr_controller_node.py")
    conservative_yaml = PathJoinSubstitution([
        FindPackageShare("cobot2_sim"), "config", "sim_noise_conservative.yaml"
    ])

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

    args = [
        DeclareLaunchArgument("urdf_path", default_value=urdf_default),
        DeclareLaunchArgument("tcp_z_mm", default_value="210.43", description="210.43 (real GripperDA_v2) | 222.0 (legacy sim)"),
        DeclareLaunchArgument("floor_z_m", default_value="0.099"),
        DeclareLaunchArgument("zones_config", default_value=""),
        DeclareLaunchArgument("sim_profile", default_value="real_cal", description="real_cal | conservative | ideal"),
        DeclareLaunchArgument("perception_mode", default_value="auto", description="auto | local_rgbd_pca | remote_seg"),
        DeclareLaunchArgument("remote_seg_fallback_local", default_value="false"),
        DeclareLaunchArgument("self_filter_mode", default_value="urdf_mesh"),
        DeclareLaunchArgument("start_estimator", default_value="true"),
        DeclareLaunchArgument("start_executor", default_value="true"),
        DeclareLaunchArgument("auto_move_lookout", default_value="false"),
        DeclareLaunchArgument("enable_closed_loop_refine", default_value="false"),
        DeclareLaunchArgument("record_bag", default_value="false"),
        DeclareLaunchArgument("bag_profile", default_value="debug", description="debug | train"),
        DeclareLaunchArgument("bag_dir", default_value=""),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
    ]

    # Canonical ROS 2 static TF for D435iCam +0.015 m optical Z offset (timestamp-agnostic in tf2)
    d435i_static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="d435i_optical_offset_tf",
        arguments=[
            "--x", "0.0", "--y", "0.0", "--z", "0.015",
            "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
            "--frame-id", "camera_color_optical_frame",
            "--child-frame-id", "d435i_optical_frame",
        ],
        output="screen",
    )

    isaac_dsr_ctrl = ExecuteProcess(
        cmd=[
            "python3",
            dsr_script,
            "--ros-args",
            "-p", ["urdf_path:=", LaunchConfiguration("urdf_path")],
            "-p", "tcp_name:=GripperDA_v2",
            "-p", ["tcp_z_mm:=", LaunchConfiguration("tcp_z_mm")],
            "-p", ["use_sim_time:=", LaunchConfiguration("use_sim_time")],
        ],
        env=env,
        output="screen",
    )

    gz_rg2_bridge = Node(
        package="cobot2_sim",
        executable="gz_rg2_bridge_node",
        name="gz_rg2_bridge",
        parameters=[{"use_sim_time": LaunchConfiguration("use_sim_time")}],
        output="screen",
    )

    # sim_profile:
    #   - real_cal (default): Isaac Sim injects measured 12-30 HF F/T noise + 170 ms arm delay + 42 mm/s RG2;
    #     avoid double-injecting Gazebo's 12-29 worst-case 0.5 N noise on top.
    #   - conservative: additionally layers cobot2_sim/config/sim_noise_conservative.yaml (stress test).
    #   - ideal: clean zero-bias/latency bridge (use with --no-ft-noise --arm-delay-s 0.0 on sim).
    gz_ft_bridge_base = Node(
        package="cobot2_sim",
        executable="gz_ft_and_button_bridge",
        name="gz_ft_and_button_bridge",
        parameters=[{
            "auto_register_tcp": False,
            "use_sim_time": LaunchConfiguration("use_sim_time"),
        }],
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("sim_profile"), "' != 'conservative'"])),
        output="screen",
    )
    gz_ft_bridge_conservative = Node(
        package="cobot2_sim",
        executable="gz_ft_and_button_bridge",
        name="gz_ft_and_button_bridge",
        parameters=[
            conservative_yaml,
            {
                "auto_register_tcp": False,
                "use_sim_time": LaunchConfiguration("use_sim_time"),
            },
        ],
        condition=IfCondition(PythonExpression(["'", LaunchConfiguration("sim_profile"), "' == 'conservative'"])),
        output="screen",
    )

    grasp_estimator = Node(
        package="cobot2_perception",
        executable="grasp_estimator_node",
        name="cobot2_grasp_estimator",
        parameters=[{
            "perception_mode": LaunchConfiguration("perception_mode"),
            "remote_seg_fallback_local": LaunchConfiguration("remote_seg_fallback_local"),
            "self_filter_mode": LaunchConfiguration("self_filter_mode"),
            "floor_z_m": LaunchConfiguration("floor_z_m"),
            "use_sim_time": LaunchConfiguration("use_sim_time"),
        }],
        condition=IfCondition(LaunchConfiguration("start_estimator")),
        output="screen",
    )

    task_executor = Node(
        package="cobot2_control",
        executable="task_executor_node",
        name="cobot2_task_executor",
        parameters=[{
            "environment": "gazebo",
            "zones_config": LaunchConfiguration("zones_config"),
            "use_rt_topics": True,
            "virtual_assume_grasp": False,
            "rg2_probe_timeout_s": 3.0,
            "auto_move_lookout": LaunchConfiguration("auto_move_lookout"),
            "enable_closed_loop_refine": LaunchConfiguration("enable_closed_loop_refine"),
            "record_bag": LaunchConfiguration("record_bag"),
            "bag_profile": LaunchConfiguration("bag_profile"),
            "bag_dir": LaunchConfiguration("bag_dir"),
            "use_sim_time": LaunchConfiguration("use_sim_time"),
        }],
        condition=IfCondition(LaunchConfiguration("start_executor")),
        output="screen",
    )

    return LaunchDescription([
        *args,
        d435i_static_tf,
        isaac_dsr_ctrl,
        gz_rg2_bridge,
        gz_ft_bridge_base,
        gz_ft_bridge_conservative,
        grasp_estimator,
        task_executor,
    ])
