# `cobot2_isaac` 인터페이스 계약서 (Interface Contract v3)

`upstream/main` (`d304d4e` — 표준 ROS 2 패키지 7종: `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_orchestrator`, `cobot2_hmi`, `cobot2_sim`, `universal_seg_tools`) 위에서 **Isaac Sim 5.1.0을 Gazebo(`cobot2_sim`) 드롭인 대체 시뮬레이터로 연결**하기 위한 인터페이스 계약입니다.

상위 전체 시스템 정식 계약은 [`interface_contract.md`](interface_contract.md)를 단일 정본으로 따르며, 단계별 실행 계획은 [`dl_rl_execution_plan.md`](dl_rl_execution_plan.md)에 정의합니다.

---

## 1. 계층 역할 분담 및 단일 제어권

| 계층 / 소스 | 공식 자산 | `cobot2_isaac` (`feat/isaac-sim`) 사용 원칙 |
|---|---|---|
| **`upstream/main`** (`d304d4e`, `src/`) | `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_orchestrator`, `cobot2_hmi`, `cobot2_sim` | **단일 정본 유지.** `cobot2_sim`의 `gz_rg2_bridge_node`·`gz_ft_and_button_bridge`를 `/sim/*` 토픽 그대로 재사용 |
| **`cobot2_isaac` 하네스** (`sim/`, `launch/`, `configs/`) | Isaac Sim 5.1.0 씬·물리·센서, `isaac_dsr_controller_node` (Py 3.12), `sim_calibration.py`, 실기 SysID 프로파일 | Gazebo 자리만 Isaac Sim으로 교체해 **실기와 동일한 `cobot2_msgs` 계약**으로 검증 |
| **`common_ros_ws` / 파일럿 영역** (`data_gen/`, `training/`, `eval/act_*`) | `tools/isaac_sim` USD 빌더(참고), `ExecuteSkill` 기반 외부 샌드박스 | **선택적 외부 샌드박스 / 아카이브.** `cobot2` Core 제어권이나 정본 데이터 계약으로 사용하지 않음 |

### `universal_seg_tools` 및 원격 세그멘테이션 정렬
- 원격 세그멘테이션의 정식 계약은 `cobot2_msgs/action/SegmentAtPixel.action` (`16UC1` 깊이 스냅샷, `subscribe_latest_topics=false`, `remote_seg_fallback_local=false` 지원)입니다.
- `universal_seg_tools`는 기존 토픽 기반 호환/참고용으로 유지하되, 신규 연동은 `cobot2_perception/segment_action_server_node`를 우선합니다.

---

## 2. 실행 환경 및 경계 (Python 3.11 vs 3.12 / GT 격리)

| 프로세스 | 런타임 | Python | 허용 의존성 · 경계 |
|---|---|---|---|
| **Isaac Sim 5.1.0** (`$ISAACSIM_ROOT/python.sh`) | `isaacsim.ros2.bridge` (`jazzy/lib`) | **3.11.13** | `omni.*`, `pxr.*`, `SingleArticulation` 격리; ROS 2 토픽으로만 통신 |
| **ROS 2 Jazzy + `cobot2_*`** | `/opt/ros/jazzy` + `doosan_ws` + `install/` | **3.12.3** | `cobot2_msgs` 정식 계약 전용, `omni.*` import 금지 |
| **ML 학습/추론 (선택적)** | `~/venvs/vla_lab/bin/python` | **3.12.x** | PyTorch/LeRobot 격리; 추후 `SERVO_STREAM`/`COMPLIANCE` 어댑터 경유로 `cobot2_control` 내 편입 |

- **USD Stage 오염 금지**: 실행 루프 중 USD `DriveAPI.targetPosition`을 덮어쓰지 않고 `SingleArticulation` + `ArticulationAction`으로 제어한다.
- **교차 토픽 리셋 격리**: `/sim/reset_scene` 처리 시 `bridge.accept_commands = False` 상태에서 잔여 `/sim/robot/joint_cmd` 및 `/sim/rg2/*/cmd_pos` 콜백을 모두 드레인한 뒤 목표 자세를 재확정하고 재개한다(`37cb170`).
- **GT 격리 (Sim-to-Real 경계)**: `/sim/debug/object_poses`, `/sim/debug/object_states`, `data_gen/grasp_expert_6dof.py`는 **검증·평가 메트릭·하네스 전문가 전용**이며, `src/` Core 노드나 학생 정책(IL/RL) 입력에 노출하지 않는다.

---

## 3. 정식 드롭인 아키텍처 (`cobot2` 전체 스택 연동)

```text
[음성 / 시선 / 스캔]
  voice_gateway_node (마이크+VAD+Whisper | /voice/submit_utterance) ──▶ /voice/events
  gaze_scene_adapter_node (레거시 JSON 격리)                        ──▶ /cobot2/scene_state, /cobot2/gaze_selection
                                  │
                                  ▼
[상위 조정] task_orchestrator_node (Stage A FSM)
                                  │
       ┌──────────────────────────┴──────────────────────────┐
       ▼                                                     ▼
[인식] grasp_estimator_node                         [단일 제어권] task_executor_node
  ├─ EstimateGrasp / RefineGrasp / QueryPoint3D       ├─ ExecuteTask / ManualMove / emergency_stop
  └─ SegmentAtPixel.action (16UC1, SAM 2/YOLOE)       ├─ ArmStep + GripStep + StopFlags(Fail-Hold)
                                                      └─ BagRecorder (Raw MCAP: debug / train)
                                                             │
       ┌─────────────────────────────────────────────────────┘
       ▼ (실기와 100% 동일한 /dsr01/*, /onrobot/* 계약)
  1. isaac_dsr_controller_node (Py 3.12)  ◄──▶ /sim/robot/joint_cmd, /dsr01/joint_states
  2. gz_rg2_bridge_node (무수정 재사용)    ◄──▶ /sim/rg2/joint_states, /sim/rg2/*/cmd_pos
  3. gz_ft_and_button_bridge (무수정 재사용)◄──▶ /sim/wrist_wrench, /sim/switch_panel/joint_states
                                  │
                                  ▼
                    Isaac Sim 5.1.0 (Py 3.11, SingleArticulation)
```

---

## 4. 드롭인 하위 계약표 및 미구현 갭

### 4.1 센서 · TF · 클록 (Isaac Sim → ROS 2)
| 토픽 | 타입 | Frame ID / 규약 |
|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame`, `rgb8`, `640×480` (실기 프로파일 `1280×720`) |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame`, `32FC1 [m]` (또는 `16UC1 [mm]`) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | `camera_color_optical_frame` (`gz_ft_and_button_bridge`가 aligned depth `camera_info` 미러링) |
| `/tf` | `tf2_msgs/TFMessage` | `base_link → link_1..6 → tool0 → camera_color_optical_frame` + `rg2_*` 링크 |
| `/clock` | `rosgraph_msgs/Clock` | `use_sim_time:=true` 시 동기화 |
| `/dsr01/joint_states` | `sensor_msgs/JointState` | `joint_1..6` `[rad]` |

### 4.2 RG2 · F/T · 스위치 브리지 (`cobot2_sim` 무수정 재사용)
| 브리지 | 입력 (`/sim/*`) | 출력 (정식 계약) |
|---|---|---|
| `gz_rg2_bridge_node` | `/sim/rg2/joint_states`, `/sim/rg2/<joint>/cmd_pos` | `/onrobot/gripper_cmd`, `/onrobot/sendCommand`, `/onrobot/status`, `/onrobot_joint_states` |
| `gz_ft_and_button_bridge` | `/sim/wrist_wrench`, `/sim/switch_panel/joint_states` | `/rt_topic/external_tcp_force`, `/sim/button_events`, `/sim/tare_ft` (`auto_register_tcp:=false`) |

### 4.3 Doosan M0609 컨트롤러 계약 (`sim/isaac_dsr_controller_node.py`)
- **구현 완료 (`11`개 서비스 + `4`개 RT 토픽 50 Hz)**:
  - `motion/{move_line, move_joint, move_stop, check_motion, ikin}` *(ThinkBook `solve_ik_deg` 및 `check_pose_reachable` 호환)*
  - `aux_control/{get_current_posx, get_current_posj, get_tool_force}`
  - `tcp/get_current_tcp` (`"GripperDA_v2"`), `system/{get_robot_mode, get_robot_state}`
  - `/rt_topic/{actual_tcp_position, actual_tcp_velocity, actual_joint_position, robot_state}`
- **남은 확장 갭 (`Phase C` 대상)**:
  - **`COMPLIANCE` / `SERVO_STREAM`**: `m0609_arm.py`와 가상 컨트롤러 양쪽 모두 미구현.

---

## 5. 물리 · 캘리브레이션 · 좌표계 정합 기준 (`real_cal` 기본 / `conservative` 스트레스 / `ideal` 디버그)

| 항목 | **`real_cal` 기본 (`m0609_rg2_d435i_real.yaml`)** | `conservative` 선택 (`sim_noise_conservative.yaml`) |
|---|---|---|
| **로봇 USD** | `m0609_rg2_d435i_real_cal.usd` (12-30 실측 PARK Hand-Eye) | 동일 (`sim_profile:=conservative` 시 F/T 최악값 중첩) |
| **작업대 높이** | 씬 YAML별 명시 (`assistive_room*` `0.099 m`, `real_bench` `0.0295 m`) | 동일 |
| **TCP 오프셋** | `link_6↔GripperDA_v2 = 210.43 mm` (닫힘 끝단 `237.57 mm`, `+27.14 mm` 유의) | 동일 |
| **D435i 깊이** | 실측 `1280×720`, `near=0.28 m`, `RMS=1.97 mm`, 유효율 `96.85%` | `near=0.28 m`, `σ=5 mm`, 드롭아웃 `3~5%` |
| **팔 제어 지연** | 실측 `ServojStream` **`170 ms`** (`CommandDelayBuffer`, 기본 ON) | 동일 (`+ ft_latency=60 ms`) |
| **F/T 외력** | 실측 **`[0.0738, 0.0501, 0.0581] N`** (`--ft-noise`, 기본 ON) | **`σ=0.5 N`, bias `[0.6, -0.5, 0.8] N`, 지연 `60 ms`** |
| **테이블 마찰(`μ`)** | 실측 중앙값 **정지 `0.75` / 운동 `0.525`** (실측 `0.83~0.86 / 0.60~0.67`) | `table_mu=0.28`, `pad_mu=0.75` |
| **RG2 속도·접촉** | 실측 `42.0 mm/s` → `0.567 rad/s` (`0.0095 rad/tick`), `contactOffset=2mm/restOffset=0mm` | 동일 |
| **Doosan ZYZ** | intrinsic ZYZ (`[x, y, z, A, B, C]`) | 동일 |
