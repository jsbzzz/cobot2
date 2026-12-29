# `cobot2_isaac` 구현 로드맵 (Roadmap v2)

`upstream/feat/robot-tasks-share` (표준 ROS 2 패키지 5종: `cobot2_msgs` · `cobot2_perception` · `cobot2_control` · `cobot2_hmi` · `cobot2_sim`)와 `common_ros_ws` 최신 자산(`tools/isaac_sim` · `universal_seg_tools` · `robot_safety_filter` · `robot_skill_interfaces` · `robot_scenario_manager` · `lerobot_ros2_policy`)을 공식 베이스로 삼아, **Isaac Sim 5.1.0 드롭인 디지털 트윈 + DL/VLA 고도화 플랫폼**을 구축하는 계획입니다.

상세 토픽·서비스·액션 계약은 [`isaac_interface_contract.md`](isaac_interface_contract.md)를 기준으로 합니다.

---

## 현재 기준선 (Baseline — 2026-12-27)

### 완료된 기반
- **Phase 0 + Phase 1 MVP (프로토타입 검증 완료)**:
  - `upstream` (`run9988969-pixel/cobot2`) 등록 및 `feat/isaac-sim` 브랜치 분기
  - Isaac Sim 5.1.0 `SingleArticulation` + `ArticulationAction` 런타임 제어 및 `Stop → Play` 컨트롤러 리부트 검증 (오차 `0.18°`)
  - 순수 NumPy URDF DLS IK(`sim/kinematics.py`) + `FastSAM` + `mask_to_3d_node` + `pca_2d` Pick & Lift E2E 성공 (`RedBlock dz=+94.5 mm`)
  - Isaac Sim 3층위·Sim-to-Real 워크플로우 범용 개념 노트 개인 Notion `개념 정리` DB 기록 완료
- **공식 베이스 통합 (`52fa672`)**:
  - `upstream/feat/robot-tasks-share` (`a6b9c30`)를 `feat/isaac-sim`에 머지 완료
  - `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_hmi`, `cobot2_sim` 5개 패키지 `colcon build --symlink-install` 통과 (`8.7s`)
  - 기존 테스트 베이스라인: `33/34 passed` (`test_canonical_closed_loop.py` + `test_wave1_tasks.py`; 1건 실패는 로컬 `doosan_ws`의 `onrobot-ros2`가 실기 fork `feat/rg2-status-and-action` 미체크아웃 상태이기 때문 — Isaac Sim에서는 `gz_rg2_bridge_node`가 `onrobot_rg_msgs`만 사용하므로 영향 없음)
  - `common_ros_ws` 최신 자산 확인 (`tools/isaac_sim` USD 빌더 + 양방향 VLA 브리지, `robot_safety_filter`, `lerobot_ros2_policy`, `robot_scenario_manager`)

---

## Phase 1 (v2). `cobot2` 풀스택 드롭인 연동 (Isaac Sim ↔ `cobot2_control` · `perception` · `hmi`)

**목표**: Gazebo(`cobot2_sim`) 자리를 Isaac Sim 5.1.0으로 교체해 **`cobot2_perception` + `cobot2_control` + `cobot2_hmi`가 코드 수정 없이 100% 동작**하게 만든다.

### 작업 항목
- [x] **M0609 가상 컨트롤러 노드 (`sim/isaac_dsr_controller_node.py`, ROS 2 Py 3.12)**
  - `m0609_arm.py`가 요구하는 `dsr_msgs2` 서비스 10종 + `/rt_topic/*` 4종 50 Hz 발행, 사다리꼴 가감속 직선/관절 궤적, `TCP Z=222.0 mm` (`link_6`), Doosan ZYZ Euler 변환 (`tests/test_isaac_dsr_controller.py` 3/3 통과)
- [x] **Isaac Sim 브리지 확장 (`sim/run_tabletop_sim.py` → `cobot2_sim` `/sim/*` 계약 정합)**
  - `/sim/rg2/joint_states` + `/sim/rg2/<6 joints>/cmd_pos` → **`gz_rg2_bridge_node` 무수정 재사용** (실물리 스톨 파지 판정 `GRIP=1` 검증)
  - `rg2_base_link` 7틱 중앙값 F/T → `/sim/wrist_wrench` + `/sim/switch_panel/joint_states` → **`gz_ft_and_button_bridge` 무수정 재사용** (`bias_F=(0, 0, 9.81) N`, `240 g` 머그컵 공중 중량 `2.4 N` 실측, 소프트 터치 `ForceExceed(z=9.94 N >= 8.00 N)` 검증)
  - `tf2_ros static_transform_publisher` (`camera_color_optical_frame → d435i_optical_frame +0.015 m`)로 Depth 3D Z 바이어스 `0.0 mm` 달성
- [x] **일상 보조공학 씬 포팅 (`configs/scenes/assistive_room.yaml` + `sim/world_builder.py`)**
  - `cobot2_assistive_room.sdf` 및 `zones.yaml` 정합: 작업대 `Z=0.099 m`, 로봇 받침대, `tidy_tray`, `coaster_plate`, `desk_lamp`, 스프링 `switch_panel`(2버튼), 일상 물체 9종
- [x] **통합 런치 (`launch/cobot2_isaac.launch.py`, `scripts/run_cobot2_stack.sh`) & E2E 검증 (`eval/verify_isaac_e2e.py`)**
  - `cobot2_perception` `EstimateGrasp` (`mug` 오차 X=0.3 mm, Y=0.3 mm, Z=0.0 mm, 높이=88.0 mm) → `cobot2_control` 2-Step Closed-Loop `RefineGrasp` (`urdf_mesh`, `Δxy=1.7 mm`) → 물리 스톨 파지 → 공중 이송(`2.4 N`) → 소프트 터치 안착(`ForceExceed 9.94 N`) **`PLACE_AT SUCCEEDED`** 통과 (`runs/phase1_v2_e2e/`)
- [ ] `cobot2_hmi` GUI 대화형 시연 및 `PRESS` / `PUSH_SLIDE` / `TIDY` 추가 검증, `common_ros_ws/tools/isaac_sim` USD 빌더 전환 정리

### 완료 기준 (DoD)
- `cobot2_hmi`에서 `cobot2_control`의 2스텝 Closed-Loop `PLACE_AT`과 물리 `PRESS`가 Isaac Sim 위에서 성공하고, `urdf_self_filter`·외력 그래프(`/rt_topic/external_tcp_force`)·스톨 파지(`/onrobot/status`)가 실기와 동일하게 동작한다.

---

## Phase 2. `robot-scan` 연동 — 17자세 스윕 · 3D 지도 · 캘리브레이션 검증

**목표**: `upstream/feat/robot-scan`의 17자세 스윕 녹화·Open3D TSDF 지도(`build_map.py`)를 Isaac Sim 위에서 실행해 **Ground Truth `T_tcp_camera` 대비 복원 정밀도를 정량 검증**한다.

### 작업 항목
- [ ] `scan_sweep.py`를 `isaac_dsr_controller_node` 위에서 무수정 실행 + `/scan_log/marker` 발행 확인
- [ ] USD에서 `tool0 → D435iCam` (`+0.015 m` 오프셋 포함) GT 변환 행렬 자동 추출 (`eval/verify_calibration.py`)
- [ ] 의도적 오차(예: 실기 발견치 `+50 mm`, `3.4°`) 주입 시 `build_map.py`의 `T_tcp_camera_refined.npy`가 GT 대비 `2 mm`, `0.5°` 이내로 수렴하는지 검증
- [ ] 선택적 깊이 노이즈·드롭아웃·시간 지연(`+8 ms`) 주입 옵션 추가

---

## Phase 3. 시선(Eye-Tracking) → 3D 지도 / `seg/target_uv` → 태스크 E2E

**목표**: `feat/eye-tracking` · `feat/camera-calibration`의 3D 시선 벡터(`UniGaze-B`) 또는 가상 시선을 `cobot2_perception`(`seg/target_uv`, `EstimateGrasp.srv`)과 연결해 시선 지목 → 음성/명령 확정 → `ExecuteTask` E2E 루프를 완성한다.

### 작업 항목
- [ ] 가상 시선 입력기(`sim/gaze_mock.py`, `UniGaze-B` 실측 오차 `1.3°~2.5°` 주입 가능)로 `/gaze/ray` 발행
- [ ] 시선 → `seg/target_uv` / 3D 지도 교차점 어댑터 + 드웰 타임/히스테리시스 필터
- [ ] 실기 웹캠 `UniGaze-B` 실시간 시선 입력 연결 테스트 (`gaze_mock`과 토픽 소스만 교체)

---

## Phase 4. 딥러닝 · VLA · RL 고도화 루프 (`common_ros_ws` 풀스택 연동)

**목표**: `cobot2_control` 알고리즘 트랙과 `common_ros_ws`의 **`lerobot_ros2_policy` (`SmolVLA`/`ACT`) + 접촉 특화 RL + `robot_safety_filter` + `robot_scenario_manager`** 트랙을 **동일한 Isaac Sim 보조공학 씬에서 병행·비교하고 계층형 시나리오로 통합**한다.
상세 아키텍처 근거와 Sprint 1~4 실행·검증 계획은 [`dl_rl_execution_plan.md`](dl_rl_execution_plan.md) 및 [`dl_rl_skill_research.md`](dl_rl_skill_research.md)를 기준으로 합니다.

### 작업 항목
- [ ] **데이터 플라이휠 연결**: `cobot2_control/bag_recorder.py` + Isaac Sim Domain Randomization(조명·텍스처·물체 배치·깊이 노이즈) → LeRobot / 파지 모델 학습 데이터셋 자동 생성(`data_gen/`)
- [ ] **VLA 추론 연동**: 동일 씬에 `common_ros_ws`의 `/vla/camera/*`, `/vla/joint_*`, `/vla/sim/control` 채널을 열어 `lerobot_ros2_policy` (`ExecuteSkill`) + `robot_safety_filter` + `robot_scenario_manager` (`RunScenario`) 연결
- [ ] **헤드리스 자동 벤치마크 (`eval/`)**: 고정 시드 시나리오에서 알고리즘(`cobot2_control` 2-Step Closed-Loop) vs 딥러닝(`GR-ConvNet` / `SmolVLA` / `ACT`)의 성공률·오차·충돌률·지연 자동 비교 리포트

---

## `common_ros_ws/main` 승격 후보 백로그

| 항목 | 내용 | 상태 |
|---|---|---|
| USD 빌더 (`tools/isaac_sim`) | `expand_xacro_to_urdf.py`, `urdf_to_usd_builder.py`, `build_robot_usd.sh` | **완료** (`e093756`) |
| 양방향 VLA Isaac Sim 브리지 | `ros2_robot_bridge.py`, `bridge_utils.py`, `run_ros2_bridge.sh` | **완료** (`63b6ece`) |
| `ros2_robot_bridge` RGB-D + TF 옵션 | `tools/isaac_sim/ros2_robot_bridge.py`에 선택적 `depth`/`camera_info`/`tf` 발행 확장 | 추후 PR 후보 |
| `geometry.py` 전체/ROI 깊이 역투영 | `depth_to_points_3d(mask=None, roi=None, stride=1)` 분리 | 필요 시 PR 후보 |
