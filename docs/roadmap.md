# `cobot2_isaac` 구현 로드맵 (Roadmap)

원본 레포(`jsbzzz/cobot2`)의 실기 개발·딥러닝 고도화 흐름에 맞춰, **Isaac Sim 5.1.0 + ROS 2 Jazzy + `common_ros_ws`** 기반으로 확장 가능한 디지털 트윈·검증·데이터 생성 환경을 구축하는 단계별 계획입니다.

인터페이스 및 토픽 규약은 [`interface_contract.md`](interface_contract.md)를 기준으로 합니다.

---

## 현재 기준선 (Baseline — 2026-12-25)

### 이미 검증 완료된 항목 (`common_ros_ws` `sim/m0609`)
- 집 데스크탑(`jsb-Ubuntuu`, RTX 5070, Isaac Sim 5.1.0, ROS 2 Jazzy, `ROS_DOMAIN_ID=122`, `rmw_fastrtps_cpp`) 세팅 완료
- `common_ros_ws` 빌드 및 단위 테스트 통과 (`35 tests, 0 failures` — `main` `74b89a5` → `sim/m0609` `477a174` 머지 완료, `mask_to_3d_node`·`geometry.py`·`seg_rgbd.launch.py` 포함)
- `.venv` 연결 (`~/venvs/yolo`: `torch 2.15.0+cu132`, `ultralytics 8.4.222`, `numpy==1.26.4`, `.venv` 심볼릭 링크 `.gitignore` 및 `yoloe` 캐시/AutoUpdate 수정 반영)
- 공식 URDF(`doosan_ws/src/rg2/m0609_rg2_bringup/xacro/my_m0609_rg2_camera.urdf.xacro`) 임포트(`27 links`, 누락 메쉬 0건, `merge_fixed_joints=False`) 및 D435i 손목 카메라 `+0.015 m` 오프셋 검증
- Isaac Sim ROS 2 Bridge 토픽 발행 확인 (`/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info`, `/tf`, `/clock`, `/overview/image_raw`)
- `universal_seg_tools` GPU 추론 및 **Stage 2 `seg_rgbd.launch.py` 스모크 테스트 통과** (2026-12-25):
  - `yoloe` (`cuda:0`): 워밍업 후 추론 `26~27 ms`, `seg/target_cloud` `8.90 Hz` (81 finite pts, `camera_color_optical_frame`), `seg/detections_3d` 6개 객체 정상 발행
  - `camera_info_topic:=/camera/color/camera_info` 리매핑 확인
- 참고 문서: `~/workspace/common_ros_ws/docs/isaac_sim_env.md`, `~/workspace/common_ros_ws/sim/m0609/verify_official_m0609_rg2_d435.py`

### 착수 전 정리할 동기화 항목 (`common_ros_ws`)
- [x] `common_ros_ws` `sim/m0609`에 `origin/main`의 최신 커밋(`mask_to_3d_node`, `geometry.py`, `seg_rgbd.launch.py`, `use_sensor_qos`, `cyclonedds`) merge (`477a174`)
- [x] merge 후 `colcon build --symlink-install` 및 `colcon test` 재통과 확인 (`35 tests, 0 failures`)
- [x] `sim/m0609`에서 `seg_rgbd.launch.py`를 Isaac Sim 손목 D435i 토픽에 연결해 `seg/target_cloud`·`seg/detections_3d` 스모크 테스트 통과
- [ ] 필요 시 `common_ros_ws` 로컬 `main` (`ahead 1`) / `sim/m0609` (`ahead 10`) 원격 push

---

## Phase 0. 워크스페이스 골격 및 Fork/브랜치 운영 구조 확정

**목표**: `jsbzzz/cobot2` 포크의 `feat/isaac-sim` 브랜치에서 원본 `run9988969-pixel/cobot2`와 충돌 없이 작업할 수 있는 디렉터리 골격, 설정 파일, 재현 가능한 URDF→USD 빌드 파이프라인을 완성한다.

### 작업 항목
- [x] `upstream` (`run9988969-pixel/cobot2`) 리모트 등록 및 `feat/isaac-sim` 브랜치 분기 (`main`은 `upstream` 동기화용 유지)
- [x] `.gitignore` 및 디렉터리 골격 생성 (`assets/`, `configs/robot/`, `configs/scenes/`, `sim/`, `adapters/`, `launch/`, `eval/`, `data_gen/`, `scripts/`)
- [x] 로봇·카메라·씬 선언적 설정 작성 (`configs/robot/m0609_rg2_d435i.yaml`, `configs/scenes/tabletop_default.yaml`)
- [x] 공식 M0609 + RG2 + D435i xacro → 절대경로 URDF 확장 + Isaac Sim USD 변환 스크립트(`sim/expand_urdf.py`, `sim/build_robot_usd.py`, `scripts/build_robot_usd.sh`) 작성 및 실행 검증 (`assets/m0609_rg2_d435i.usd` 18 MB, 27 links, 36 meshes, missing 0)
- [x] `common_ros_ws` 오버레이 + `isaac_ros` 실행 헬퍼(`scripts/run_sim.sh`, `scripts/run_perception.sh`) 정리

### 완료 기준 (DoD)
- 하드코딩된 개인 경로 없이 `scripts/build_robot_usd.sh`로 `assets/m0609_rg2_d435i.usd`를 재현 생성할 수 있다.
- `common_ros_ws` 오버레이와 `cobot2_isaac` 시뮬 스크립트를 단일 실행 헬퍼로 기동할 수 있다.

---

## Phase 1. 디지털 트윈 MVP — 비전 파지 & Pick-and-Lift

**목표**: Isaac Sim 작업대 위의 물체를 `common_ros_ws`(`seg_rgbd`) + `cobot2` 파지 알고리즘(`pca_2d` / `modular-grasp`)으로 인식해 M0609 + RG2로 집어 올린다.

### 작업 항목
- [x] **씬 빌더 (`sim/world_builder.py`, `configs/scenes/tabletop_default.yaml`)**
  - YAML로 작업대 높이(`floor_z`), 조명, 다중 강체 물체(박스/원기둥/구, 물리/마찰 속성) 스폰
- [x] **로봇·그리퍼 ROS 2 브리지 (`sim/kinematics.py`, `sim/run_tabletop_sim.py`)**
  - `/dsr01/joint_states`, `/sim/gripper/width` 발행 및 `/sim/robot/joint_cmd`, `/sim/robot/tcp_cmd`(URDF DLS IK), `/sim/gripper/cmd`(RG2 6조인트 mimic) 연동
  - RG2 손가락·물체 마찰 재질 적용
- [x] **드라이버 어댑터 (`adapters/isaac_robot_driver.py`)**
  - `pick_lift.py`와 동일한 안전 검사(`AREA_X/Y`, `MAX_WIDTH=95mm`, `FLOOR_GAP`, 접근→하강→파지→상승)로 Isaac Sim 제어
- [x] **파지 파이프라인 연결 (`adapters/grasp_pipeline.py`) — 1차 MVP 통과 (2026-12-25)**
  - 절단점 B(`seg/target_cloud`) → `base_link` TF 변환 → `pca_2d/grasp_2d_pca.py` (`tool_convention="doosan_z"`) 연결
  - E2E 검증 결과 (`FastSAM` + `mask_to_3d_node` + `pca_2d` → `RedBlock` GT `[0.420, -0.100]`, `yaw=30°`): 추정 `[0.4186, -0.0995]`, `yaw=28.6°` (오차 `1.5 mm`, `1.4°`), IK 오차 `0.13~0.41 mm`, 리프트 **`dz=+94.8 mm`**, `final_width=44.8 mm`, 주변 물체 간섭 `0.0 mm`
- [ ] `feat/modular-grasp`의 `measurer.py`(Depth `m→mm` 변환 어댑터 포함) · `GR-ConvNet` · `grasp_select.py` 비교 모드 연동 및 다물체 10회 반복 검증

### 완료 기준 (DoD)
- 작업대 위 3종 이상 물체(박스, 실린더, 비대칭 도구 등)에 대해 `seg_rgbd` → 파지 포즈 계산 → M0609 + RG2 Pick & Lift 10회 중 8회 이상 성공.
- `pca_2d`와 `modular-grasp`(`grasp_select`)를 런치/파라미터 변경만으로 전환 가능.

---

## Phase 2. `robot-scan` 연동 — 17자세 스윕 · 3D 지도 · 캘리브레이션 검증

**목표**: `origin/feat/robot-scan`의 스윕 녹화·TSDF 지도 생성(`build_map.py`)을 Isaac Sim에서 실행하고, **Ground Truth `T_tcp_camera` 대비 오차를 정량 검증**한다.

### 작업 항목
- [ ] **스윕 실행기 Sim 연동**
  - `scan_sweep.py`의 17자세(기울기 ±15°, 대각선 4방향, Z축 ±45°)를 `IsaacSimDriver`로 실행하고 `/scan_log/marker` 발행
- [ ] **GT 카메라 변환 및 오차 주입기 (`eval/verify_calibration.py`)**
  - Isaac Sim USD에서 `tool0 → D435iCam` (`+0.015 m` 오프셋 포함) GT 변환 행렬 자동 추출
  - 의도적 오차(예: 실기에서 발견된 공구 축 `+50 mm`, `3.4°`)를 초기값에 넣었을 때 `build_map.py`가 GT로 수렴하는지 검증
- [ ] **센서 현실성(Sim-to-Real) 옵션**
  - 선택적 깊이 가우시안 노이즈, 경계 드롭아웃, 프레임 지연(`+8 ms`) 주입 옵션 추가

### 완료 기준 (DoD)
- Isaac Sim에서 녹화한 세션으로 `build_map.py`가 `mesh.ply`, `cloud.ply`, `topdown.png`, `T_tcp_camera_refined.npy`를 에러 없이 생성.
- 초기 오차 주입 시 `T_tcp_camera_refined.npy`가 GT 대비 `2 mm`, `0.5°` 이내로 복원됨을 확인.

---

## Phase 3. 시선(Eye-Tracking) → 3D 지도 → 파지 E2E 파이프라인

**목표**: 사용자의 3D 시선 벡터(`/gaze/ray`)를 작업대 3D 지도(TSDF) 또는 실시간 `label_map`에 투사해 물체를 선택하고 자동으로 파지하는 전체 루프를 완성한다.

### 작업 항목
- [ ] **가상 시선 입력기 (`sim/gaze_mock.py`)**
  - 가상 사용자 머리 위치에서 목표 물체로 `/gaze/ray` 발행 (각도 떨림/오차 `1.3° ~ 2.5°` 시뮬레이션 포함 — `UniGaze-B` 실측치 기반)
  - 인터랙티브 클릭/키보드로 대상 전환 지원
- [ ] **시선 → 타깃 선택 노드 (`adapters/gaze_target_selector.py`)**
  - 방식 1 (3D 지도): `/gaze/ray`와 `build_map.py` TSDF 메쉬/점군 교차점 → 3D 근접 객체 또는 카메라 투영 `(u, v)` 계산
  - 방식 2 (실시간 2D/3D): 교차점을 `seg/target_uv`로 발행해 `mask_to_3d_node` (`target_select_mode:=point_uv`)와 직결
  - 시선 흔들림 방어용 드웰 타임(dwell time) / 히스테리시스 필터 적용
- [ ] **실기 웹캠 + UniGaze-B 연결 테스트**
  - 집 데스크탑(또는 노트북→데스크탑 DDS 연동) 웹캠에서 추정된 실시간 3D 시선 벡터를 `/gaze/ray`로 주입해 시뮬 로봇 조작

### 완료 기준 (DoD)
- `UniGaze-B` 실측 오차(`1.3°~2.5°`)를 주입한 가상 시선으로 5개 이상 물체가 놓인 작업대에서 의도한 물체를 선택·파지하는 E2E 시나리오 통과.
- `gaze_mock` ↔ 실기 웹캠 시선 입력을 토픽 소스 교체만으로 전환 가능.

---

## Phase 4. 딥러닝 고도화 루프 — 자동 벤치마크 & 합성 데이터 생성

**목표**: 실기 레포에서 딥러닝 파지/인식 모델을 고도화할 때 Isaac Sim이 **정량 평가기**이자 **학습 데이터 공급기** 역할을 수행하게 한다.

### 작업 항목
- [ ] **플러그인 레지스트리 (`adapters/policy_registry.py`)**
  - `pca_2d`, `measurer`, `grconvnet`, 향후 신규 DL 모델(Contact-GraspNet, VLA 등)을 동일 인터페이스로 등록
- [ ] **헤드리스 자동 벤치마크 (`eval/bench_grasp.py`, `eval/bench_gaze_to_pick.py`)**
  - 고정 시드 시나리오 세트(단일/밀집/가려짐/비정형 물체)에서 모델별 성공률, 위치·각도 오차, 충돌률, 추론 지연(ms)을 CSV/Markdown 리포트로 자동 생성
- [ ] **Domain Randomization & 합성 데이터 생성 (`data_gen/`)**
  - 조명, 텍스처, 물체 배치, 카메라 미세 오프셋, 깊이 노이즈를 무작위화해 RGB-D + GT 인스턴스 마스크 + GT 6DoF 파지 라벨(시뮬레이션 실제 파지 성공 여부로 자동 검증) 저장

### 완료 기준 (DoD)
- 신규 모델 추가 시 **1개 백엔드 파일 등록 + 설정 변경**만으로 기존 모델들과 동일 시나리오에서 자동 비교 리포트 생성 가능.

---

## `common_ros_ws/main` 승격 후보 백로그

`cobot2_isaac` 또는 `sim/m0609`에서 검증된 뒤 `common_ros_ws/main`으로 PR / `cherry-pick`할 범용 개선 목록입니다.

| 항목 | 출처 | 내용 | 우선순위 |
|---|---|---|---|
| `yoloe` 환경 안정화 | `isaac_sim_env.md` 검증 메모 | `ultralytics` AutoUpdate 비활성화, `mobileclip_blt.ts` 캐시 지정 (`74b89a5` 완료; `classes:=` 빈 인자만 주의) | 완료 |
| `.gitignore` 심볼릭 링크 `.venv` | `isaac_sim_env.md` 검증 메모 | `.venv/` → `.venv` 수정 (`74b89a5` 완료) | 완료 |
| `depth_to_points_3d` 일반화 | `cobot2_isaac` Phase 1 예정 | `geometry.py`에서 `mask=None` / `roi` / `stride` 지원하는 기본 역투영 함수 분리 (`mask_depth_to_points_3d`는 기존 호환 래퍼 유지) | 중간 |
| `pca_2d` Stage 3 승격 | `cobot2/pca_2d` | `BaseGraspPlanner` / `GraspCandidate` 규약에 맞춘 `grasp_node` 및 Layer 1 코어 승격 | 중간 |
| D435i Isaac Sim 브리지 템플릿 | `sim/m0609` / Phase 1 | `ROS2CameraInfoHelper` 사용, `+0.015 m` 오프셋 등 검증된 OmniGraph 구성을 재사용 모듈로 정리 | 낮음 |

---

## 주요 리스크 및 주의사항

- **Python 3.11 vs 3.12 격리**: Isaac Sim 스크립트와 ROS 2 / ML 노드는 항상 별도 프로세스로 실행하고 토픽/TF로만 통신한다.
- **`robot_scan` 서비스 폴링 주의**: 실기에서 24개 ROS 서비스를 30 Hz로 동시 폴링했을 때 로봇 연결이 끊긴 이력이 있으므로(`eye_tracking/README.md`), Sim/실기 모두 자세는 `/dsr01/joint_states`와 `/tf` 토픽으로만 수신한다.
- **`save_as_stage()` 이후 스테이지 핸들**: Isaac Sim 5.1.0에서 `usd_ctx.save_as_stage()` 직후에는 반드시 `stage = usd_ctx.get_stage()`로 핸들을 갱신한다.
- **라이선스 확인**: `UniGaze`, `GazeTR`, `PureGaze`, `L2CS-Net` 가중치는 비상업용(연구·시연용)이므로 향후 배포/제품화 단계에서는 별도 라이선스 검토가 필요하다.
