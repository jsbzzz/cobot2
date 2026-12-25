# 실기 전 가상 테스트 가이드 (RViz 가상 씬 · Gazebo Harmonic · Isaac Sim)

실물 로봇(`M0609 + RG2 + D435i`)이 없거나 안전 검증을 먼저 마쳐야 할 때, **검증 목적에 맞게 3단계 시뮬레이션 환경을 선택**할 수 있도록 정리한 문서입니다.

---

## 1. 어떤 환경을 언제 쓰면 좋은가?

| 단계 | 환경 | 검증 가능한 것 | 한계 | 실행 위치 / 준비 상태 |
| --- | --- | --- | --- | --- |
| **Tier 1 (가장 빠름)** | `mode:=virtual` (DRCF 3.0.1) + **RViz 가상 씬** (`virtual_scene_pub.py`) | 실제 두산 IK/경로/특이점, `keep_level`, `tidy_slots`, `HOLD/RELEASE` 동작, Fail-Hold 복구 시퀀스, MCAP 기록 | 물리 충돌·중력·미끄럼·외력·카메라 영상 없음 (`service_fallback`만 동작) | **즉시 실행 가능** (현재 노트북) |
| **Tier 2 (중간)** | **Gazebo Harmonic** (`gz sim` 8.15.0, `ros_gz`) | 작업대/물체 충돌, 중력, RGB-D 센서(가상 D435i 플러그인 추가 시), MoveIt 2 장애물 회피 | 두산 `dsr_gazebo2`는 팔 단독 URDF 기준이라 RG2+D435i 통합 스폰·마찰 튜닝·`mimic` 조인트 추가 작업 필요 | **패키지 설치 완료** + [`sim/gazebo/cobot2_tabletop.sdf`](../sim/gazebo/cobot2_tabletop.sdf) 준비 |
| **Tier 3 (고충실도·학습)** | **Isaac Sim 5.1.0** + ROS 2 Bridge | 고품질 물리 접촉/마찰/외력, 손목 RGB-D 실감 렌더링, `DART`/`MimicGen` 대량 데이터 증폭, Closed-loop·RL 검증 | Python 3.11(Isaac Sim) vs Python 3.12(ROS 2 Jazzy) ABI 분리를 위해 **반드시 ROS 2 Bridge로 통신**해야 함 | **GPU 데스크탑**(RTX 계열)에서 실행 권장 |

---

## 2. Tier 1: RViz 가상 씬 + `mode:=virtual` 바로 실행

작업대(`floor_z_mm`), 작업 영역 경계 박스, 구역(`user_handover`, `place_default`, `safe_drop`), `tidy_tray` 슬롯 4칸, 타깃 물체(집으면 TCP를 따라 이동, 놓으면 그 위치에 유지)를 `/cobot2/virtual_scene` `MarkerArray`로 함께 띄웁니다.

```bash
# 터미널 1: 가상 브링업 (RViz 창 끔 -> 아래 터미널에서 전용 설정으로 띄움)
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual rviz:=false

# 터미널 2: 가상 씬 마커가 미리 켜진 전용 RViz 실행 (cobot2_ws 메시 경로 source 필수)
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  rviz2 -d ~/workspace/cobot2/config/rviz/virtual_scene.rviz

# 터미널 3: Wave 1 Task GUI (virtual 리허설 + RViz 가상 씬 발행 기본 ON)
cd ~/workspace/cobot2
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  python3 test_robot_tasks.py --virtual-assume-grasp
```

> 기존 `bringup.launch.py mode:=virtual`(RViz 포함)을 그대로 띄웠다면 RViz 좌측 하단 **`Add → By topic → /cobot2/virtual_scene → MarkerArray`**만 추가해도 똑같이 보입니다.  
> 실기 PC와 같은 네트워크에 있을 때는 `~/.config/cyclonedds/cyclonedds.xml`의 `<Discovery><Peers>`가 `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`를 우회해 실기·가상 토픽이 충돌(RViz 순간이동)할 수 있습니다. `mode:=virtual` 실행 시 아래처럼 `<Peers>`가 없는 프로젝트 공용 설정을 함께 지정하세요:
> `CYCLONEDDS_URI="file://$HOME/workspace/cobot2/config/cyclonedds/cyclonedds.xml" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`

---

## 3. Tier 2: Gazebo Harmonic (`gz sim` 8.15.0) 준비 현황 및 절차

현재 환경에 `ros-jazzy-ros-gz`, `ros-jazzy-gz-sim-vendor` (8.15.0), `ros-jazzy-gz-ros2-control`이 이미 설치되어 있습니다.

### 3.1 준비된 월드 미리보기
[`sim/gazebo/cobot2_tabletop.sdf`](../sim/gazebo/cobot2_tabletop.sdf)는 `config/zones.yaml` 좌표(`floor_z_mm=99 mm`)와 정확히 일치하는 작업대, `tidy_tray`, `cup`, `snack`, `remote`, `place_tray`를 포함합니다.

```bash
source /opt/ros/jazzy/setup.bash
gz sim -r sim/gazebo/cobot2_tabletop.sdf
```

### 3.2 `m0609 + RG2 + D435i` 통합 스폰 시 확인해야 할 3가지 갭
1. **기존 `dsr_gazebo2`는 팔 단독 기준**:
   - `doosan-robot2/dsr_gazebo2/launch/dsr_gazebo.launch.py`는 `dsr_description2/xacro/<model>` 단독 URDF만 스폰합니다.
   - RG2 그리퍼와 D435i 브라켓을 함께 올리려면 `m0609_rg2_bringup/urdf/m0609_with_rg2_camera.urdf.xacro`에 **`gz_ros2_control` 하드웨어 플러그인**(현재는 `dsr_hardware2`만 연결됨)과 `gz_sim`용 `world` 고정을 추가한 별도 시뮬레이션 xacro가 필요합니다.
2. **RG2 4절 링크 `mimic` 조인트 물리 안정성**:
   - DART 물리 엔진(`gz-dartsim-vendor`)에서는 폐루프 4절 링크/다중 `mimic` 조인트가 떨리거나 파지 중 물체를 튕길 수 있으므로, 그리퍼 패드 `mu1/mu2 >= 1.0`과 `max_step_size=0.001`을 유지하고 필요 시 단순 병렬(prismatic) 그리퍼 콜리전 프록시를 씁니다.
3. **가상 D435i 카메라 → ROS 2 토픽 브리지**:
   - `realsense_bracket` 링크에 Gazebo `<sensor type="rgbd_camera">`를 추가하고, `ros_gz_bridge parameter_bridge`로 아래 토픽명을 실기 계약과 맞춥니다:
     - `/camera/color/image_raw`
     - `/camera/aligned_depth_to_color/image_raw`
     - `/camera/color/camera_info`

---

## 4. Tier 3: Isaac Sim 5.1.0 (GPU 데스크탑) 연동 준비 설계

고충실도 물리 접촉·외력·시각 서보·대량 학습 데이터(`MimicGen`/`DART` + `BagRecorder(profile="train")`) 검증은 **GPU 데스크탑의 Isaac Sim 5.1.0**을 사용하는 것이 가장 효율적입니다.

### 4.1 환경 분리 원칙 (ABI 충돌 방지)
- Isaac Sim 내부 파이썬은 **Python 3.11**, ROS 2 Jazzy 기본 파이썬은 **Python 3.12**입니다.
- **같은 프로세스에서 `import rclpy`와 `isaacsim`을 섞지 않고**, Isaac Sim 내장 **ROS 2 Bridge(Action Graph)**를 통해 아래 표준 ROS 2 토픽으로만 `cobot2`와 통신합니다.

### 4.2 Isaac Sim 씬 구성 & 브리지 계약
1. **로봇 임포트**: `m0609_with_rg2_camera.urdf.xacro`를 `xacro`로 정적 URDF 변환 후 Isaac Sim URDF Importer로 USD 생성 (`Fix Base = True`, Self-Collision 활성화, RG2 손가락 마찰계수 ≥ 1.0).
2. **월드 배치**: `sim/gazebo/cobot2_tabletop.sdf`와 동일한 `base_link` 기준 좌표계로 작업대(`z = 0.099 m`), `cup`/`snack`/`remote`/`place_tray` 배치 (이후 도메인 랜덤화 대상).
3. **ROS 2 Bridge 토픽 계약 (Part 2·3 코드 무수정 연동 목표)**:
   - 카메라 출력: `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info`
   - 상태 출력: `/joint_states`, `/onrobot/status` (또는 `/onrobot_joint_states`), `/rt_topic/actual_tcp_position`, `/rt_topic/external_tcp_force`, `/rt_topic/robot_state`
   - 제어 입력: `/dsr01/dsr_controller2/*` 브리지 어댑터(또는 `m0609_arm.py`의 `ArmBackend` 프로토콜을 구현한 경량 `IsaacJointBackend`) + `/onrobot/gripper_cmd`
4. **녹화·학습 파이프라인 연결**:
   - `task_executor_node.py` 실행 시 `environment:=isaac_sim`, `record_bag:=true`, `bag_profile:=train`으로 Raw MCAP 수집 → 추후 `mcap_to_lerobot.py` / `mcap_to_vlm_sft.py`로 변환.

---

## 5. 다음 확장 체크리스트
- [ ] Tier 1: `virtual_scene.rviz` + `test_robot_tasks.py --virtual-assume-grasp`로 Wave 1 5종(`HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `RETURN_LOOKOUT`) 육안 확인
- [ ] Tier 2: `m0609_rg2_gz.urdf.xacro` (`gz_ros2_control` + `rgbd_camera`) 및 MoveIt 2 통합 SRDF 작성
- [ ] Tier 3: GPU 데스크탑에서 `cobot2_tabletop.usd` + ROS 2 Bridge Action Graph 구성 및 `BagRecorder(profile="train")` 1회 왕복 검증
