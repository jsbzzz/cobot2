# `cobot2_isaac` 인터페이스 계약서 (Interface Contract)

원본 레포(`upstream`: `run9988969-pixel/cobot2`, 실기 알고리즘·딥러닝 고도화), 내 포크의 시뮬레이션 브랜치(`origin`: `jsbzzz/cobot2` · `feat/isaac-sim`), 그리고 범용 도구 워크스페이스(`common_ros_ws`) 사이의 **역할 경계, ROS 2 토픽/TF 계약, 좌표계·단위 규약**을 정의합니다.

---

## 1. 3개 계층 역할 경계 및 승격 원칙

| 계층 / 브랜치 | 책임 범위 | 두어야 할 것 | 두지 말아야 할 것 |
|---|---|---|---|
| **`common_ros_ws`** (`main` / `sim/*` / `real/*`) | 프로젝트·로봇 비종속 범용 ROS 2 도구 | `camera_publisher`, `stereo_camera_tools`, `universal_seg_tools`(Stage 1 `seg_node`, Stage 2 `mask_to_3d_node`), 검증된 범용 3D/파지 코어 | 협동2 전용 미션·시나리오, 팀 보정 파일, 실기 IP 하드코딩 |
| **`upstream/cobot2`** (`run9988969-pixel/cobot2`) | 실기 M0609+RG2+D435i 구현 및 알고리즘·DL 고도화 | `main`, `feat/modular-grasp`, `feat/eye-tracking`, `feat/camera-calibration`, `feat/robot-scan`, 실기 안전 검사·실험 로그 | Isaac Sim 씬/USD, `omni.*` 의존 코드 |
| **`origin/cobot2` (`feat/isaac-sim`)** *(본 워크스페이스 `cobot2_isaac`)* | 협동2 전용 Isaac Sim 디지털 트윈·평가·합성 데이터 | 작업대/물체 시나리오 YAML, Isaac Sim 로봇/그리퍼 브리지, 가상 시선(`/gaze/ray`), `cobot2`+`common_ros_ws` 조립 Launch, 자동 벤치마크(`eval/`), 데이터 생성(`data_gen/`) | `common_ros_ws`에 이미 안정화된 노드의 무분별한 복제, 대용량 USD/합성 데이터 커밋 |

### 재사용 · 실험 · 승격 규칙 (하이브리드 원칙)
1. **안정화된 범용 노드**: `common_ros_ws`를 미리 빌드해 두고 `install/setup.bash` 오버레이로 참조한다.
2. **신규 실험·확장**: `feat/isaac-sim`에서 먼저 빠르게 프로토타이핑하고 검증한다(필요 시 일시적 래핑/확장 허용).
3. **원본 `upstream/cobot2` PR**: 실기 적용 또는 Sim-to-Real 개선이 준비되면 Isaac Sim 전용 파일을 제외한 **깔끔한 브랜치로 분리**해 `run9988969-pixel/cobot2`에 PR한다(`main`은 `upstream/main` 동기화용으로 깨끗하게 유지).
4. **`common_ros_ws` 승격(PR / `cherry-pick`)**: 2곳 이상에서 재사용 가치가 확인되고, 로봇/그리퍼/IP 하드코딩이 없으며, Layer 1(ROS 비의존) + 단위 테스트(`colcon test`)를 만족하면 `common_ros_ws/main`으로 승격한다.

---

## 2. 실행 환경 및 프로세스(ABI) 경계

집 데스크탑(`jsb-Ubuntuu`, RTX 5070 12GB) 기준 검증된 환경입니다.

| 경계 | 런타임 | Python | NumPy | 비고 |
|---|---|---|---|---|
| **Isaac Sim 5.1.0** (`~/isaacsim/python.sh`) | `isaacsim.ros2.bridge` (`jazzy/lib`) | **3.11.13** | Isaac 내장 | `omni.*`, `pxr.*` 코드는 여기 안에만 격리 |
| **ROS 2 Jazzy + ML 노드** (`common_ros_ws/.venv`) | `/opt/ros/jazzy` + `~/venvs/yolo` | **3.12.3** | **`1.26.4` (`<2` 고정)** | `torch 2.15.0+cu132`, `ultralytics 8.4.222` |

> **절대 규칙**: Python 3.11(Isaac Sim)과 Python 3.12(ROS 2 Jazzy / `.venv`) ABI가 다르므로, **`omni.*` 모듈을 ROS 2 패키지에 직접 import하지 않고 ROS 2 토픽 / TF2로만 통신**한다.

### 네트워크 / DDS 설정 기준
| 호스트 | `ROS_DISTRO` | `ROS_DOMAIN_ID` | `RMW_IMPLEMENTATION` |
|---|---|---|---|
| 집 데스크탑 (`jsb-Ubuntuu`) | `jazzy` | `122` | `rmw_fastrtps_cpp` |
| 노트북 (`ThinkBook`) | `jazzy` | `4` | `rmw_cyclonedds_cpp` |

데스크탑 단독 시뮬레이션 시 `ROS_DOMAIN_ID=122`, `rmw_fastrtps_cpp`를 기본값으로 유지한다.

---

## 3. 3단계 절단점 (Cut Points)과 연동 구조

`common_ros_ws`의 `docs/perception_to_grasp_interface.md` 규약을 그대로 채택해 원하는 지점에서 끊어 붙인다.

```text
[Isaac Sim 5.1.0 (Py 3.11): M0609 + RG2 + D435i]
   ├─ /camera/color/image_raw
   ├─ /camera/aligned_depth_to_color/image_raw
   ├─ /camera/color/camera_info
   ├─ /tf (base_link → ... → tool0 → camera_color_optical_frame)
   ├─ /clock
   └─ /dsr01/joint_states (Phase 1 추가)
         │
         ▼
[Stage 1] common_ros_ws: seg_node (YOLOE / FastSAM)
   ├─ seg/label_map    (Image, 16UC1: 0=배경, 1..N=instance_id)
   ├─ seg/detections   (Detection2DArray: det.id == instance_id)
   └─ seg/overlay      (Image, bgr8, 선택)
         │  ◄── 절단점 A: 시선 (u,v) → label_map[v,u] 선택 / 전체 깊이 역투영 필요 시
         ▼
[Stage 2] common_ros_ws: mask_to_3d_node
   ├─ seg/target_cloud   (PointCloud2, optical frame [m])
   └─ seg/detections_3d  (Detection3DArray, optical frame [m])
         │  ◄── 절단점 B: cobot2 파지 알고리즘(pca_2d / GR-ConvNet / measurer / 미래 DL) 연결
         ▼
[Stage 3] cobot2_isaac / cobot2 파지 선택 & 실행
   ├─ /selected_object  (std_msgs/String JSON — cobot2 실기 호환 포맷)
   ├─ grasp/pose        (PoseStamped, base_link [m] — 표준 확장 포맷)
   └─ RobotDriver 어댑터 (실기: dsr_msgs2 + RG2 Modbus ↔ Sim: IsaacSimDriver)
```

### `cobot2` 브랜치별 연동 매핑
| 원본 브랜치 | Isaac Sim에서 제공하는 것 | 재사용하는 로직 |
|---|---|---|
| `feat/modular-grasp` | D435i RGB/Depth/Info, TF, `IsaacSimDriver`(TCP+RG2) | `recognizer`, `measurer`, `grasp_select`, `grconvnet`, `pca_2d` |
| `feat/robot-scan` | 17자세 스윕 실행, `/dsr01/joint_states`, `/tf`, GT `T_tcp_camera` | `scan_record.py`, `build_map.py` (Open3D TSDF) |
| `feat/eye-tracking` / `camera-calibration` | 초기엔 가상 시선 `gaze_mock` → 이후 실기 웹캠 UniGaze-B 입력 | 3D 시선 벡터(`gv_eval`) → TSDF/장면 레이캐스팅 |

---

## 4. 토픽 · TF · 단위 계약표

### 4.1 센서 및 시뮬레이션 상태 (Isaac Sim → ROS 2)

| 토픽 | 메시지 타입 | Frame ID | 단위/인코딩 | 상태 |
|---|---|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame` | `rgb8` (`640×480`) | **검증 완료** (`sim/m0609`) |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | `camera_color_optical_frame` | **`32FC1` `[m]`** *(주의 5.1 참고)* | **검증 완료** (`sim/m0609`) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | `camera_color_optical_frame` | D435i 근사 (`~69.4°` HFOV) | **검증 완료** (`sim/m0609`) |
| `/overview/image_raw` | `sensor_msgs/Image` | `overview_cam` | `rgb8` (`640×480`, 관전/디버그) | **검증 완료** (`sim/m0609`) |
| `/tf` | `tf2_msgs/TFMessage` | `base_link` 기준 26 frames | `[m]`, quaternion | **검증 완료** (`sim/m0609`) |
| `/clock` | `rosgraph_msgs/Clock` | - | 시뮬레이션 시각 | **검증 완료** (`sim/m0609`) |
| `/dsr01/joint_states` | `sensor_msgs/JointState` | `base_link` | `joint_1..6` `[rad]` + RG2 조인트 | Phase 1 추가 예정 |

### 4.2 인식 · 3D 복원 (`common_ros_ws` `universal_seg_tools`)

상대 토픽으로 정의되며 Launch에서 `namespace`와 입력 토픽을 리매핑해 연결한다.

| 방향 | 토픽 | 메시지 타입 | 단위/규약 |
|---|---|---|---|
| 입력 | `image` → `/camera/color/image_raw` | `Image` / `CompressedImage` | Sim: `image_transport:=raw`, 실기 Wi-Fi: `compressed` |
| 입력 | `depth/image_rect_raw` → `/camera/aligned_depth_to_color/image_raw` | `Image` (`16UC1` or `32FC1`) | 내부에서 `[m]` 통일 |
| 입력 | `depth/camera_info` → `/camera/color/camera_info` | `CameraInfo` | `fx, fy, cx, cy` |
| 입력(선택) | `seg/target_uv` | `geometry_msgs/PointStamped` | `point.x=u`, `point.y=v` (`point_uv` 모드) |
| 출력 | `seg/label_map` | `Image` (`16UC1`) | `0`=배경, `1..N`=instance_id |
| 출력 | `seg/detections` | `vision_msgs/Detection2DArray` | `det.id == instance_id` |
| 출력 | `seg/target_cloud` | `sensor_msgs/PointCloud2` | `x,y,z`, `camera_color_optical_frame`, **`[m]`** |
| 출력(선택) | `seg/detections_3d` | `vision_msgs/Detection3DArray` | `camera_color_optical_frame`, **`[m]`** |

### 4.3 파지 · 시선 · 로봇 제어 (`cobot2_isaac` 확장 계약)

| 토픽 | 메시지 타입 | 좌표계 / 단위 | 설명 |
|---|---|---|---|
| `/selected_object` | `std_msgs/String` (JSON) | 카메라 `[mm]`, 각도 `[deg]` | `cobot2` 기존 포맷(`name, stamp, visible, camera_mm, height_mm, width_mm, side_mm, angle_deg`) 호환 유지 |
| `/grasp/pose` | `geometry_msgs/PoseStamped` | `base_link`, **`[m]`** | 표준 파지 포즈 (TCP `+Z` 하향, `doosan_z` 규약) |
| `/grasp/meta` | `std_msgs/String` (JSON) | `[m]`, `[deg]` | `method, score, width_m, yaw_deg, is_valid, reason` |
| `/gaze/ray` *(Phase 3)* | `geometry_msgs/PoseStamped` 또는 커스텀 JSON (`origin_m, dir_unit, frame_id, confidence`) | `base_link` 또는 `user_cam_frame`, **`[m]`** | 가상 시선(`gaze_mock`)과 실기 `UniGaze-B`가 공유하는 단일 시선 계약 |
| `/sim/robot/joint_cmd` *(Phase 1)* | `sensor_msgs/JointState` | `joint_1..6` `[rad]` | Isaac Sim Articulation 드라이브 명령 |
| `/sim/robot/tcp_cmd` *(Phase 1)* | `geometry_msgs/PoseStamped` | `base_link`, `[m]` | IK 기반 TCP 이동 명령 (`IsaacSimDriver` 내부 사용) |
| `/sim/gripper/cmd` *(Phase 1)* | `std_msgs/Float32` | 폭 `[m]` (`0.0 ~ 0.110`) | RG2 그리퍼 개폐 명령 (최대 파지 유효 폭 `0.095 m`) |
| `/sim/gripper/width` *(Phase 1)* | `std_msgs/Float32` | 폭 `[m]` | 현재 RG2 개방 폭 피드백 (파지 성공 판정용) |
| `/scan_log/marker` *(Phase 2)* | `std_msgs/String` | - | `robot-scan` 스윕 구간 마커(`move_start`, `arrived`, `photo_done`) 호환 |

---

## 5. Sim ↔ 실기 정합 시 주의사항 (실제 검증 기반)

1. **Depth 인코딩 및 단위 불일치 (중요)**
   - 실기 RealSense D435i: `16UC1` (`[mm]`) — `cobot2`의 `measurer.py`는 입력 Depth가 `mm`라고 가정.
   - Isaac Sim `ROS2CameraHelper(type="depth")`: `32FC1` (`[m]`).
   - 대응:
     - `common_ros_ws`의 `mask_to_3d_node`는 `16UC1`/`32FC1` 모두 자동 처리하므로 그대로 사용.
     - `cobot2`의 `measurer.py` / `live_grasp.py`를 Sim에 직접 연결할 때는 어댑터에서 `32FC1 [m] → float [mm]` 변환 (`* 1000.0`, `nan/inf → 0`)을 반드시 수행.
2. **압축 토픽 vs Raw 토픽**
   - `cobot2` `feat/modular-grasp` 기본값은 `USE_COMPRESSED = True` (`/compressed`, `/compressedDepth`).
   - Isaac Sim ROS 2 Bridge는 raw `Image`를 발행하므로 Sim 실행 시 `USE_COMPRESSED = False` 또는 `image_transport:=raw` 사용.
3. **손목 카메라(`D435iCam`) 물리 오프셋**
   - `my_m0609_rg2_camera.urdf.xacro` 임포트 시 반드시 `merge_fixed_joints=False`로 두어 `camera_color_optical_frame` 유지.
   - `d435.dae` 하우징(`z <= +0.004 m`) 가림 방지를 위해 `camera_color_optical_frame` 기준 `+Z +0.015 m` 전방 오프셋 및 `clippingRange=(0.01, 20.0)` 적용(실측 Depth `0.232 m` vs 기하 높이 `0.233 m` 일치 확인).
   - `robot-scan` 보정 검증 시 이 `+0.015 m` 오프셋을 포함한 **정확한 GT `T_tcp_camera`**를 기준값으로 기록.
4. **TCP 좌표축 규약 (`doosan_z`)**
   - M0609 + RG2 기준: 접근 축 `+Z_tcp` = 월드 `[0, 0, -1]`, 조(jaw) 닫힘 축 `+Y_tcp`, `+X_tcp = Y × Z`.
   - `pca_2d/grasp_2d_pca.py` 기본값(`tool_convention="doosan_z"`, `max_gripper_open_m=0.095`)과 일치.
5. **작업대 평면(`floor_z`) 확보 방식**
   - `mask_to_3d_node`는 객체 점군(`seg/target_cloud`)만 발행하므로, `floor_z`가 필요한 파지 알고리즘은 다음 중 하나를 선택:
     - (Sim/고정 작업대) `base_link` 기준 알려진 `floor_z` 설정값 사용
     - (실기 호환/동적 작업대) 전체 깊이맵 역투영(`depth_to_points_3d(mask=None, stride=4)`)으로 `find_table` 수행
6. **QoS 호환성**
   - Isaac Sim / RealSense / RViz 간 QoS 불일치를 피하기 위해 `common_ros_ws`의 `use_sensor_qos` 인자를 Launch 설정으로 명시적으로 제어한다.

---

## 6. 딥러닝 고도화 대응 플러그인 규약

향후 실기 레포나 시뮬레이션에서 알고리즘(2D PCA, `measurer`)을 딥러닝 모델(GR-ConvNet, Contact-GraspNet, VLA 등)로 교체할 때 상위 노드를 고치지 않기 위해 아래 순수 Python(Layer 1) 인터페이스를 따른다.

- **세그멘테이션**: `universal_seg_tools.backends.base.BaseSegBackend` (`predict(image_bgr) -> List[SegInstance]`) + `register_backend()`
- **파지 플래너**: `common_ros_ws` 규약과 동일한 `BaseGraspPlanner` (`plan(pts_base | rgbd) -> List[GraspCandidate]`)
  - 단일 후보(`pca_2d`, `measurer`)와 다중 후보(`GR-ConvNet`, 미래 DL)를 모두 `List[GraspCandidate]`로 통일
  - `grasp_select` 채점기가 백엔드 종류와 무관하게 최종 파지점을 선택
- **시선 추정**: `/gaze/ray` 토픽 뒤에 `GazeMock`(Sim) / `UniGaze-B`(실기) / 향후 신규 모델을 교체형으로 배치
