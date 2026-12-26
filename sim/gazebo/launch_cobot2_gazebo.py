#!/usr/bin/env python3
"""cobot2 Gazebo Harmonic 물리 시뮬레이션 통합 런처.

기동 스택:
  1. Gazebo Harmonic (`gz sim`) + `sim/gazebo/cobot2_assistive_room.sdf` (일상 물체 9종 + 물리 스위치 2종)
  2. Doosan DRCF 3.0.1 에뮬레이터 (`run_emulator`) + `dsr_controller2` (`/dsr01`) + `gazebo_connection`
  3. 통합 URDF (`m0609_rg2_camera_gz.urdf.xacro`) 스폰 + Gazebo `dsr_position_controller` (100 Hz)
  4. `ros_gz_bridge` (가상 D435i RGB/Depth/CameraInfo/Points + 손목 F/T + RG2 6축 + 스위치 패널)
  5. `gz_rg2_bridge_node.py` (실기 fork 동일 `/onrobot/gripper_cmd`, `/onrobot/status`)
  6. `gz_ft_and_button_bridge.py` (`/rt_topic/external_tcp_force`, `/sim/button_events`)
  7. `joint_state_publisher` + `robot_state_publisher` (TF 트리 100 Hz 통합)
  8. (선택) `task_executor_node.py` & `rviz2`

사용 예:
  source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
  ros2 launch sim/gazebo/launch_cobot2_gazebo.py
  ros2 launch sim/gazebo/launch_cobot2_gazebo.py headless:=true rviz:=false
"""

from __future__ import annotations

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _build_gz_resource_path() -> str:
    """ament 패키지 share 상위 디렉터리를 동적으로 수집해 package:// 메시 로딩 보장."""
    roots = []
    for pkg in (
        "dsr_description2",
        "m0609_rg2_bringup",
        "onrobot_rg_description",
        "realsense2_description",
    ):
        try:
            parent = str(Path(get_package_share_directory(pkg)).parent)
            if parent not in roots:
                roots.append(parent)
        except Exception:
            pass
    existing = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    if existing:
        roots.append(existing)
    return ":".join(roots)


def generate_launch_description() -> LaunchDescription:
    sim_dir = Path(__file__).resolve().parent
    repo_root = sim_dir.parent.parent

    default_world = str(sim_dir / "cobot2_assistive_room.sdf")
    gz_xacro = str(sim_dir / "urdf" / "m0609_rg2_camera_gz.urdf.xacro")
    gz_ctrl_yaml = str(sim_dir / "config" / "m0609_gz_controllers.yaml")
    rviz_cfg = str(repo_root / "config" / "rviz" / "virtual_scene.rviz")

    args = [
        DeclareLaunchArgument("world", default_value=default_world, description="Gazebo SDF 월드 경로"),
        DeclareLaunchArgument("host", default_value="127.0.0.1", description="DRCF 에뮬레이터 호스트"),
        DeclareLaunchArgument("rt_host", default_value="127.0.0.1", description="DRCF RT 호스트 파라미터"),
        DeclareLaunchArgument("headless", default_value="false", description="true면 gz sim -s (GUI 없이 서버만)"),
        DeclareLaunchArgument("rviz", default_value="false", description="RViz2 동시 기동 여부"),
        DeclareLaunchArgument("start_executor", default_value="true", description="task_executor_node 동시 기동 여부"),
        DeclareLaunchArgument("auto_move_lookout", default_value="true", description="Gazebo 기동 직후 홈/관찰 자세로 자동 전개"),
        DeclareLaunchArgument("start_estimator", default_value="true", description="grasp_estimator_node 동시 기동 여부"),
        DeclareLaunchArgument("perception_mode", default_value="auto", description="grasp_estimator_node 모드 (auto|remote_seg|local_rgbd_pca)"),
        DeclareLaunchArgument("record_bag", default_value="false", description="task_executor_node MCAP 녹화 여부"),
        DeclareLaunchArgument("bag_profile", default_value="debug", description="MCAP 녹화 프로필 (debug|train)"),
    ]

    gz_resource_env = SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", _build_gz_resource_path())

    # 1) DRCF 3.0.1 에뮬레이터 측 URDF (dsr_hardware2 virtual 연결용)
    dsr_urdf_cmd = Command([
        FindExecutable(name="xacro"), " ",
        PathJoinSubstitution([FindPackageShare("dsr_description2"), "xacro", "m0609.urdf.xacro"]),
        " host:=", LaunchConfiguration("host"),
        " port:=12345 rt_host:=", LaunchConfiguration("rt_host"),
        " mode:=virtual model:=m0609 update_rate:=100",
    ])
    dsr_robot_desc = {"robot_description": ParameterValue(dsr_urdf_cmd, value_type=str)}

    # 2) Gazebo Harmonic 물리 측 통합 URDF (M0609 + RG2 + D435i + F/T)
    gz_urdf_cmd = Command([
        FindExecutable(name="xacro"), " ",
        gz_xacro,
        " namespace:=dsr01/gz",
        " controllers_yaml:=", gz_ctrl_yaml,
    ])
    gz_robot_desc = {"robot_description": ParameterValue(gz_urdf_cmd, value_type=str)}

    # --- Doosan DRCF 에뮬레이터 + dsr_controller2 (/dsr01) ---
    run_emulator = Node(
        package="dsr_bringup2",
        executable="run_emulator",
        namespace="dsr01",
        parameters=[{
            "name": "dsr01",
            "rate": 100,
            "standby": 5000,
            "command": True,
            "host": LaunchConfiguration("host"),
            "port": 12345,
            "mode": "virtual",
            "model": "m0609",
            "gripper": "none",
            "mobile": "none",
            "rt_host": LaunchConfiguration("rt_host"),
        }],
        output="screen",
    )

    dsr_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        namespace="dsr01",
        parameters=[
            dsr_robot_desc,
            {"update_rate": 100},
            PathJoinSubstitution([FindPackageShare("dsr_controller2"), "config", "dsr_controller2.yaml"]),
        ],
        output="log",
    )

    dsr_jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01",
        arguments=["joint_state_broadcaster", "-c", "controller_manager"],
    )
    dsr_ctrl_spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace="dsr01",
        arguments=["dsr_controller2", "-c", "controller_manager"],
    )
    delay_dsr_ctrl = RegisterEventHandler(
        OnProcessExit(target_action=dsr_jsb_spawner, on_exit=[dsr_ctrl_spawner])
    )

    # /dsr01/joint_states -> /dsr01/gz/dsr_position_controller/commands
    gazebo_connection = Node(
        package="dsr_bringup2",
        executable="gazebo_connection",
        namespace="dsr01",
        parameters=[{"model": "m0609"}],
        output="log",
    )

    # --- 통합 TF 트리 (base_link -> link_6 -> tool0 -> camera_color_optical_frame & rg2_*) ---
    joint_state_pub = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        name="joint_state_publisher",
        parameters=[{
            "source_list": ["/dsr01/joint_states", "/gripper_joint_states"],
            "rate": 100,
        }],
    )
    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[gz_robot_desc],
        output="log",
    )
    # DRCF controller_manager(/dsr01)가 구독하는 /dsr01/robot_description 발행 전용 RSP
    # (루트 /tf 충돌 방지를 위해 TF는 /dsr01/tf로 격리)
    dsr_rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace="dsr01",
        name="dsr_robot_state_publisher",
        parameters=[dsr_robot_desc],
        remappings=[("/tf", "/dsr01/tf"), ("/tf_static", "/dsr01/tf_static")],
        output="log",
    )

    # Gazebo 스폰용 robot_description 토픽(/dsr01/gz/robot_description) 발행
    gz_rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace="dsr01/gz",
        name="gz_robot_state_publisher",
        parameters=[gz_robot_desc],
        remappings=[("/tf", "/dsr01/gz/tf"), ("/tf_static", "/dsr01/gz/tf_static")],
        output="log",
    )

    # --- Gazebo Harmonic 실행 + 통합 로봇 스폰 + Gazebo 컨트롤러 ---
    gz_args_expr = PythonExpression([
        "'-r -s --headless-rendering -v 2 ' + '", LaunchConfiguration("world"), "' if '",
        LaunchConfiguration("headless"), "' == 'true' else '-r -v 2 ' + '",
        LaunchConfiguration("world"), "'"
    ])
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([FindPackageShare("ros_gz_sim"), "/launch/gz_sim.launch.py"]),
        launch_arguments={"gz_args": gz_args_expr}.items(),
    )

    gz_spawn_robot = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                output="screen",
                arguments=[
                    "-topic", "/dsr01/gz/robot_description",
                    "-name", "m0609_rg2",
                    "-allow_renaming", "true",
                    "-x", "0", "-y", "0", "-z", "0",
                ],
            )
        ],
    )

    gz_pos_ctrl_spawner = TimerAction(
        period=6.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                namespace="dsr01/gz",
                arguments=["dsr_position_controller", "--controller-manager", "controller_manager"],
                output="screen",
            )
        ],
    )

    # --- ros_gz_bridge: 시뮬레이션 클록 + 가상 D435i + F/T + RG2 6축 + 물리 스위치 패널 ---
    bridge_args = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        # 가상 D435i RGB-D (실기 토픽명과 100% 동일!)
        "/sim/wrist_d435i/image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/sim/wrist_d435i/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/sim/wrist_d435i/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        "/sim/wrist_d435i/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
        # 손목 6축 Force/Torque 센서
        "/sim/wrist_wrench@geometry_msgs/msg/WrenchStamped[gz.msgs.Wrench",
        # RG2 6축 위치 명령 (ROS -> Gazebo) + 실제 조인트 상태 (Gazebo -> ROS)
        "/sim/rg2/rg2_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_outer_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_left_inner_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_inner_knuckle_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_left_inner_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/rg2_right_inner_finger_joint/cmd_pos@std_msgs/msg/Float64]gz.msgs.Double",
        "/sim/rg2/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        # 물리 스위치 패널 눌림 상태
        "/sim/switch_panel/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
    ]
    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="cobot2_gz_bridge",
        arguments=bridge_args,
        remappings=[
            ("/sim/wrist_d435i/image", "/camera/color/image_raw"),
            ("/sim/wrist_d435i/depth_image", "/camera/aligned_depth_to_color/image_raw"),
            ("/sim/wrist_d435i/camera_info", "/camera/color/camera_info"),
            ("/sim/wrist_d435i/points", "/camera/depth/color/points"),
        ],
        output="screen",
    )

    # --- Gazebo RG2 브리지 + F/T·스위치 브리지 ---
    gz_rg2_bridge = ExecuteProcess(
        cmd=["python3", str(sim_dir / "gz_rg2_bridge_node.py")],
        output="screen",
    )
    gz_ft_bridge = ExecuteProcess(
        cmd=["python3", str(sim_dir / "gz_ft_and_button_bridge.py")],
        output="screen",
    )

    # --- Part 2 독립 파지점 추정 + 오버레이 노드 (옵션, 기본 ON — 4060 PC에서 별도 실행 시 start_estimator:=false) ---
    grasp_estimator = TimerAction(
        period=6.5,
        actions=[
            ExecuteProcess(
                cmd=[
                    "python3", str(repo_root / "grasp_estimator_node.py"),
                    "--ros-args",
                    "-p", ["perception_mode:=", LaunchConfiguration("perception_mode")],
                ],
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_estimator")),
            )
        ],
    )

    # --- Part 3 task_executor_node (옵션, 기본 ON, 진짜 물리 RG2ActionAdapter 사용!) ---
    task_executor = TimerAction(
        period=7.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    "python3", str(repo_root / "task_executor_node.py"),
                    "--ros-args",
                    "-p", "environment:=gazebo",
                    "-p", "use_rt_topics:=true",
                    "-p", "virtual_assume_grasp:=false",
                    "-p", "rg2_probe_timeout_s:=3.0",
                    "-p", ["auto_move_lookout:=", LaunchConfiguration("auto_move_lookout")],
                    "-p", ["record_bag:=", LaunchConfiguration("record_bag")],
                    "-p", ["bag_profile:=", LaunchConfiguration("bag_profile")],
                ],
                output="screen",
                condition=IfCondition(LaunchConfiguration("start_executor")),
            )
        ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_cfg],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription(
        args
        + [
            gz_resource_env,
            run_emulator,
            dsr_control_node,
            dsr_jsb_spawner,
            delay_dsr_ctrl,
            gazebo_connection,
            joint_state_pub,
            robot_state_pub,
            dsr_rsp,
            gz_rsp,
            gz_sim,
            gz_spawn_robot,
            gz_pos_ctrl_spawner,
            ros_gz_bridge,
            gz_rg2_bridge,
            gz_ft_bridge,
            grasp_estimator,
            task_executor,
            rviz_node,
        ]
    )
