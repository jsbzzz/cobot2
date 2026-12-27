# `cobot2_isaac` 인터페이스 계약서 (Interface Contract v2)

`upstream/feat/robot-tasks-share` (표준 ROS 2 패키지 5종)와 `common_ros_ws` (`tools/isaac_sim`, `universal_seg_tools`, `robot_safety_filter`, `robot_skill_interfaces`, `robot_scenario_manager`, `lerobot_ros2_policy`)를 공식 베이스로 통합한 **Isaac Sim 5.1.0 ↔ `cobot2` 드롭인 인터페이스 계약**입니다.

---

## 1. 3개 계층 역할 분담 및 재사용 원칙

| 계층 / 소스 | 공식 자산 | `cobot2_isaac` (`feat/isaac-sim`) 활용 방식 |
|---|---|---|
| **`upstream/cobot2`** (`feat/robot-tasks-share`, 머지 완료) | `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_hmi`, `cobot2_sim` | **수정 없이 그대로 실행.** `cobot2_sim`의 `gz_rg2_bridge_node`와 `gz_ft_and_button_bridge`까지 `/sim/*` 토픽을 맞춰 직접 재사용 |
| **`common_ros_ws`** (`main` `63b6ece` / `sim/m0609` `72e5725`) | `tools/isaac_sim` (USD 빌더 + 양방향 VLA 브리지), `universal_seg_tools`, `robot_safety_filter`, `robot_skill_interfaces`, `robot_scenario_manager`, `lerobot_ros2_policy` | USD 빌드(`build_robot_usd.sh`), 인식(`seg_node`/`mask_to_3d_node`), 관절 안전 필터, VLA/DL 추론 서버를 **오버레이로 참조** |
| **`cobot2_isaac` 고유 구현** | `sim/` (Isaac Sim 5.1.0 씬·물리·센서), `isaac_dsr_controller_node` (Py 3.12), `eval/`, `data_gen/` | Gazebo 자리만 Isaac Sim으로 교체해 **알고리즘 트랙(`cobot2_control`)**과 **DL/VLA 트랙(`lerobot_ros2_policy`)**을 동일 씬에서 구동 |

### `universal_seg_tools` 오버레이 주의
- `upstream/feat/robot-tasks-share`에는 `src/universal_seg_tools` 벤더 스냅샷이 포함되어 있으나, 로컬 데스크탑에서는 `common_ros_ws` 최신 버전(3-way `mask_filter`, `track_id`, 런타임 `SetParameters`)을 우선 사용합니다.
- 빌드 시 `--packages-select cobot2_msgs cobot2_perception cobot2_control cobot2_hmi cobot2_sim`로 선택 빌드하고 `common_ros_ws/install/setup.bash`를 먼저 `source`합니다 (`cobot2_sim`은 `gz_rg2_bridge_node`·`gz_ft_and_button_bridge` 재사용을 위해 포함).

---

## 2. 실행 환경 및 ABI 경계 (Python 3.11 vs 3.12)

| 프로세스 | 런타임 | Python | NumPy | 비고 |
|---|---|---|---|---|
| **Isaac Sim 5.1.0** (`$ISAACSIM_ROOT/python.sh`) | `isaacsim.ros2.bridge` (`jazzy/lib`) | **3.11.13** | Isaac 내장 | `omni.*`, `pxr.*`, `SingleArticulation` 격리 |
| **ROS 2 Jazzy + `cobot2_*` + `common_ros_ws`** | `/opt/ros/jazzy` + `doosan_ws` + `common_ros_ws` | **3.12.3** | **`1.26.4` (`<2`)** | ML 노드는 터미널에서 venv 활성화 + `PYTHONPATH` 적용 (`common_ros_ws` 표준 규약) |

- **절대 규칙**: `omni.*`를 ROS 2 패키지에 import하지 않고 **ROS 2 토픽/서비스/액션/TF2로만 통신**한다.
- **USD Stage 오염 금지**: 실행 루프 중 USD `DriveAPI.targetPosition`을 덮어쓰지 않고 `SingleArticulation` + `ArticulationAction`으로 제어한다. `Stop → Play` 시 컨트롤러 명령 버퍼만 플러시한다.

---

## 3. 2-트랙 통합 아키텍처 (알고리즘 트랙 + VLA/DL 트랙)

```text
                       ┌────────────────────────────────────────────────────┐
                       │    Isaac Sim 5.1.0 (Py 3.11, SingleArticulation)   │
                       │  cobot2_assistive_room (Z=0.099m, 9종 물체, 스위치) │
                       └──────────┬─────────────────────────────┬───────────┘
         [공통 센서/TF/조인트]     │                             │ [VLA/DL 트랙]
   /camera/*, /tf, /clock         │                             │ /vla/camera/*, /vla/joint_*
   /dsr01/joint_states            │                             │ /vla/sim/control
   /sim/rg2/joint_states          │                             ▼
   /sim/wrist_wrench              │              common_ros_ws:
   /sim/switch_panel/joint_states │                robot_safety_filter
         │                        │                lerobot_ros2_policy (ExecuteSkill)
         ▼                        │                robot_scenario_manager (RunScenario)
  ┌──────────────────────────┐    │
  │  하위 브리지 (Py 3.12)    │    │
  │  1. isaac_dsr_controller │◄───┘ (/sim/robot/joint_cmd)
  │     → /dsr01/dsr_controller2/* (10개 서비스)
  │     → /rt_topic/* (4개 상태 토픽, 50~100Hz)
  │  2. gz_rg2_bridge_node   │ (cobot2_sim 그대로 재사용!)
  │     → /onrobot/gripper_cmd, /onrobot/status (스톨 파지 판정)
  │  3. gz_ft_and_button     │ (cobot2_sim 그대로 재사용!)
  │     → /rt_topic/external_tcp_force, /sim/button_events, aligned camera_info
  └────────────┬─────────────┘
               ▼ (실기와 100% 동일한 ROS 2 계약)
  ┌──────────────────────────────────────────────────────────┐
  │  cobot2_perception (grasp_estimator_node, urdf_self_filter)
  │  cobot2_control    (task_executor_node, robot_tasks, bag_recorder)
  │  cobot2_hmi        (PyQt 운영·디버그 HMI 콘솔)
  └──────────────────────────────────────────────────────────┘
```

---

## 4. `cobot2_control` · `cobot2_perception` 드롭인 하위 계약표 (소스 코드 검증 완료)

Isaac Sim이 아래 4개 표면만 맞추면 **`cobot2_perception`, `cobot2_control`, `cobot2_hmi`, `gz_rg2_bridge_node`, `gz_ft_and_button_bridge`가 수정 없이 그대로 동작**합니다.

### 4.1 센서 · TF · 시뮬레이션 클록 (Isaac Sim → ROS 2)
| 토픽 | 타입 | Frame ID / 규약 |
|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame`, `rgb8`, `640×480` |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame`, `32FC1 [m]` (또는 `16UC1 [mm]`) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | `camera_color_optical_frame` (`gz_ft_and_button_bridge`가 `/camera/aligned_depth_to_color/camera_info`로 자동 미러링) |
| `/tf` | `tf2_msgs/TFMessage` | `base_link → link_1..6 → tool0 → camera_color_optical_frame` + `rg2_*` 링크 (`urdf_self_filter` 필수) |
| `/clock` | `rosgraph_msgs/Clock` | `use_sim_time:=true` 동기화 및 `Stop → Play` 시간 역행 감지 |
| `/dsr01/joint_states` | `sensor_msgs/JointState` | `joint_1..6` `[rad]` (및 velocity) |

### 4.2 RG2 물리 그리퍼 브리지 (`gz_rg2_bridge_node` 직접 재사용)
| 방향 | 토픽 | 타입 | 비고 |
|---|---|---|---|
| Isaac → `gz_rg2_bridge` | `/sim/rg2/joint_states` | `sensor_msgs/JointState` | `rg2_finger_joint`, `rg2_right_outer_knuckle_joint` 등 6축 실제 위치/속도 |
| `gz_rg2_bridge` → Isaac | `/sim/rg2/<joint_name>/cmd_pos` | `std_msgs/Float64` | 6개 mimic 조인트 목표 각도 `[rad]` (`rg2_finger_joint` 등) |
| `gz_rg2_bridge` → `cobot2_control` | `/onrobot/gripper_cmd`, `/onrobot/sendCommand`, `/onrobot/status`, `/onrobot_joint_states` | `GripperCommand`, `SetCommand`, `OnRobotRGInput`, `JointState` | **이미 구현 완료 — 수정 불필요** (`stall_gap_rad=0.035` 실물리 스톨 파지 판정) |

### 4.3 F/T 외력 · 스위치 패널 브리지 (`gz_ft_and_button_bridge` 직접 재사용)
| 방향 | 토픽 | 타입 | 비고 |
|---|---|---|---|
| Isaac → `gz_ft_and_button` | `/sim/wrist_wrench` | `geometry_msgs/WrenchStamped` | `tool0` 기준 6축 힘/토크 (`auto_register_tcp:=false`로 실행) |
| Isaac → `gz_ft_and_button` | `/sim/switch_panel/joint_states` | `sensor_msgs/JointState` | `call_button_joint`, `lamp_switch_joint` 변위 `[m]` (`>= 4 mm` 눌림 감지) |
| `gz_ft_and_button` → `cobot2_control` | `/rt_topic/external_tcp_force`, `/sim/button_events`, `/sim/tare_ft` | `Float64MultiArray`, `ButtonEvent`, `Trigger` | **이미 구현 완료 — 수정 불필요** |

### 4.4 Doosan M0609 컨트롤러 계약 (`isaac_dsr_controller_node` 구현 대상)
`m0609_arm.py`가 호출하는 **정확히 10개 `dsr_msgs2` 서비스 + 4개 `/rt_topic/*` 토픽**을 제공합니다(`external_tcp_force`는 4.3에서 제공).

- **서비스 (`/dsr01/dsr_controller2/...`)**:
  - `motion/move_line` (`MoveLine`), `motion/move_joint` (`MoveJoint`), `motion/move_stop` (`MoveStop`), `motion/check_motion` (`CheckMotion`)
  - `aux_control/get_current_posx` (`GetCurrentPosx`), `aux_control/get_current_posj` (`GetCurrentPosj`), `aux_control/get_tool_force` (`GetToolForce`)
  - `tcp/get_current_tcp` (`GetCurrentTcp` → `"GripperDA_v2"`, `TCP Z = 222.0 mm`)
  - `system/get_robot_mode` (`GetRobotMode` → AUTO=1), `system/get_robot_state` (`GetRobotState` → STANDBY=1 / MOVING=2)
- **RT 상태 토픽 (`std_msgs/Float64MultiArray`, 50~100 Hz)**:
  - `/rt_topic/actual_tcp_position` (`[x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]`, Doosan ZYZ Euler)
  - `/rt_topic/actual_tcp_velocity` (`[vx, vy, vz, wx, wy, wz]`)
  - `/rt_topic/actual_joint_position` (`[j1..j6]` `[deg]`)
  - `/rt_topic/robot_state` (`[1.0]` standby / `[2.0]` moving)
- **하위 Isaac Sim 연결**:
  - 출력: `/sim/robot/joint_cmd` (`sensor_msgs/JointState`, `joint_1..6` `[rad]`) — 필요 시 `common_ros_ws` `robot_safety_filter` 경유
  - 입력: `/dsr01/joint_states` (`JointState`)

---

## 5. 좌표계 · 작업대 정합 주의사항

1. **작업대 높이 (`zones.yaml` 정합)**: `src/cobot2_control/config/zones.yaml` 기준 `floor_z_mm = 99.0 mm` (`0.099 m`), `min_z_mm = 95.0 mm`, `lookout_joints_deg = [0, -5, 80, 0, 105, 0]`, `TCP Z = 222.0 mm` (`GripperDA_v2`). Isaac Sim 보조공학 씬의 작업대 윗면도 반드시 **`Z = 0.099 m`**로 맞춘다.
2. **Doosan ZYZ Euler 규약**: `m0609_arm.py`의 `posx`는 `[x_mm, y_mm, z_mm, A_deg, B_deg, C_deg]` (**intrinsic ZYZ Euler**, `scipy.spatial.transform.Rotation.from_euler("ZYZ", ...)`). `isaac_dsr_controller_node`에서 `M0609Kinematics` 회전 행렬과 정확히 상호 변환한다.
3. **손목 카메라(`D435iCam`) 오프셋**: `common_ros_ws/tools/isaac_sim` (`sim/m0609/config/m0609_rg2_d435i_usd.yaml`) 기준으로 `+0.015 m` optical Z 오프셋, `merge_fixed_joints=False` 유지.
4. **외부 노드의 시뮬 상태 반영**: 인식·파지·제어 노드는 시뮬 전용 신호를 모른 채 `/clock` (`use_sim_time:=true`), `/tf`, `/joint_states`, Action 결과로만 동기화한다. `/vla/sim/control`·`/sim/reset`은 평가/데이터 수집 하네스 전용으로 격리한다.
