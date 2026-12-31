# DL / RL 전환 실행 계획 (cobot2 정합 단일 기준선)

> **기준일 / 기준 커밋**: 2026-12-31 · `upstream/main` (`d304d4e`)  
> **단일 계약 기준**: 본 문서는 `cobot2_isaac`의 시뮬·학습·평가 작업을 원본 `cobot2`의 정식 아키텍처([`interface_contract.md`](interface_contract.md), [`closed_loop_orchestrator_plan.md`](closed_loop_orchestrator_plan.md), [`multimodal_affordance_learning_roadmap.md`](multimodal_affordance_learning_roadmap.md))에 **갈아엎기 없이 1:1 정합**시키기 위한 실행 기준서입니다.  
> **이전 실험 분류**: Round 1/2의 통째 `pick→transport→place` `ACT` 파일럿(`drawer_6dof_pilot_v1`, `drawer_mt_act_v2`)은 **파이프라인 관통 검증 아카이브**([`act_multitask_round2_plan_and_report.md`](act_multitask_round2_plan_and_report.md))로 마감합니다.

---

## 1. 핵심 아키텍처 결정: 통째 E2E 폐기 → 계층형 슬롯 교체

원본 `cobot2`의 제어·안전·데이터 계층을 버리지 않고, **알고리즘이 약한 병목 슬롯만 단계적으로 VLM / IL / Residual RL로 교체**합니다.

| 구간 | 담당 계층 | 채택 이유 |
| :--- | :--- | :--- |
| **장거리 이동 · `TRANSPORT` · `LOOKOUT` · 정지** | **알고리즘 유지** (`amovel` / `MoveIt 2` + `ArmStep`) | 목적지 하드코딩·모드 평균화 원천 차단, `IK`·충돌·작업반경 안전 보장 |
| **대상 지목 · 부위 어포던스 · 가림 해소** | **멀티모달(음성+시선) + Zero-shot VLM (`MOKA` / `ReKep`)** | 제어 코드 무수정으로 미등록 물체·부위 선택(`body` vs `handle`)·`PEEK_AROUND`/`CLEAR_BLOCKER` 확장 |
| **비정형·연질 파지 / 동적 핸드오버** (`3~5 s`) | **모방학습 서브스킬** (`ACT` / `Diffusion Policy` / `DP3` / `SmolVLA`) | 짧은 시각-운동 구간에 모델 용량 집중, `ControllerType.SERVO_STREAM` 슬롯으로 이식 |
| **연속 힘 유지 접촉 조작** (`2~4 s`) | **Residual RL + `HIL-SERL`** (`a = a_base + clip(Δa_RL, ±6 mm)`) | `SLIDE_TO_EDGE_PICK`·`PULL_ARTICULATED`·`INSERT_DOCK`의 마찰·끼임 반력 흡수 (`COMPLIANCE` 위 구동) |
| **수령 대기 · 안전 정지 · 비상 개방** | **결정론적 하드 안전 게이트** (`StopFlags` · `Fail-Hold` · `|ΔF| >= 4 N`) | 비결정적 대기 시간·오탐·폭주로부터 실기 하드웨어 보호 |

### 절대 불변식 (전 단계 공통)
1. **단일 제어권**: 실기·Gazebo·Isaac Sim 모두 로봇·그리퍼 명령은 `cobot2_control/task_executor_node`(`ExecuteTask`, `ManualMove`, `/cobot2/emergency_stop`, `ArmStep`, `StopFlags`)를 경유한다. 정책 추론 노드가 `/sim/robot/joint_cmd`로 직결하는 경로는 오프라인 프로토타입 외에 금지한다.
2. **실기 가능 입력 전용 (GT 격리)**: 학생 모델(IL/RL) 입력에는 **실제 로봇 센서로 계산 가능한 값**(D435i RGB-D, 픽셀/마스크, 표면 3D 점+노이즈, 관절 `q`, RG2 폭, 손목 F/T, 시선/음성 조건)만 허용한다. `/sim/debug/object_states` 중심 좌표와 `grasp_expert_6dof.py`는 **하네스/검증/Teacher 전용**으로 격리한다.
3. **단일 데이터 스키마**: 실기·Gazebo·Isaac Sim 에피소드는 `BagRecorder(profile="train")` **Raw MCAP**을 단일 원본으로 삼고, 단일 변환기(`mcap_to_lerobot.py`)로 LeRobot v3 등 학습 포맷에 적재한다.
4. **실측 캘리브레이션 우선 3-프로파일 분리**: Isaac Sim은 12-30 실측 완료된 [`m0609_rg2_d435i_real.yaml`](../configs/robot/m0609_rg2_d435i_real.yaml)(`real_cal`, 기본 ON: `170 ms` 지연 · `42 mm/s` RG2 · `0.05~0.07 N` F/T · 마찰 중앙값 `0.75/0.525`)을 기본으로 사용하고, Gazebo 공용 [`sim_noise_conservative.yaml`](../src/cobot2_sim/config/sim_noise_conservative.yaml)(`conservative`)은 미실측 최악 조건 스트레스 테스트에만 선택 적용한다(`ideal`은 디버그용).

---

## 2. 기존 브랜치 자산 분류 (혼선 · 중복 방지)

| 경로 | 현재 역할 | 향후 취급 |
| :--- | :--- | :--- |
| `src/` (`cobot2_msgs`, `perception`, `control`, `orchestrator`, `hmi`, `sim`, `universal_seg_tools`) | 원본 `cobot2` 정본 (`upstream/main` `d304d4e`와 동일) | **단일 정본 유지** — Phase B/C PR 승격 대상 |
| `sim/` (`run_tabletop_sim.py`, `isaac_dsr_controller_node.py`, `sim_calibration.py`, `world_builder.py`) | Isaac Sim 5.1.0 드롭인 하네스 | **유지 · 고도화** (Phase A 물리·`motion/ikin` 보강) |
| `configs/robot/m0609_rg2_d435i_real.yaml` | 2026-12-30 실기 SysID/Hand-Eye/RG2 속도 프로파일 | **유지 · 기본 활성화** |
| `launch/cobot2_isaac.launch.py`, `eval/verify_isaac_e2e.py` | Isaac Sim ↔ `cobot2` 스택 통합 런치/검증 | **유지 · 정합 갱신** (`SegmentAtPixel`·보수적 F/T·`enable_closed_loop_refine=false`) |
| `adapters/grasp_pipeline.py`, `adapters/isaac_robot_driver.py` | 초기 Phase 0 프로토타입 (`cobot2_control` 우회) | **동결 (레거시 참고)** — 신규 기능 추가 금지 |
| `data_gen/*`, `training/*`, `eval/act_policy_http_server.py`, `eval/eval_act_closed_loop.py` | Round 1/2 `ACT` 통째 E2E 파일럿 (`common_ros_ws`/`.npz`/HTTP 직결) | **동결 (파일럿 아카이브)** — Phase C 이후 MCAP 변환·서브스킬 평가기로 대체 |

---

## 3. 단계별 실행 로드맵 및 의무 정합성 게이트

> **작업 원칙**: 각 단계 종료 시마다 **① 문서↔코드 정합성, ② 시나리오·데이터 흐름 일치, ③ `interface_contract.md` 5대 체크(`Zero-New-Debt`)**를 함께 점검하고 기록합니다.

### Phase A. Isaac Sim 물리 충실도 보정 & 실기 동일 계약 검증장 정렬
*선행 목표: 실기·Gazebo와 동일한 물리·노이즈·인터페이스 계약으로 검증 기반을 고정한다.*

1. **물리·궤적 보정 (`sim/run_tabletop_sim.py`, `sim/isaac_dsr_controller_node.py`)**
   - **RG2 속도 램프**: 스텝 점프(`max_dq=0.927 rad`) 제거 → `m0609_rg2_d435i_real.yaml` 실측 속도(`close 42.0 mm/s`, `open 37.2 mm/s`) 기반 틱당 스텝 클램프.
   - **접촉 갭 해소**: 오브젝트 및 RG2 핑거 패드 `contactOffset` / `restOffset` 축소(예: `2 mm / 0 mm`) 및 충돌 메쉬 점검.
   - **손목 특이점 완화**: `side`/`oblique` 접근·이송 시 `j5 ≈ 0°` 통과로 인한 `joint_4/6` 급변(`p99 dq=0.16 rad`, 팔의 6~10배) 완화.
   - **보수적 노이즈/지연 기본화**: `sim_calibration.py`(`arm_delay=170 ms`, `ft_noise`, `depth_near=0.28 m`, 마찰 DR) 옵션을 `sim_profile=conservative`로 Gazebo와 기준 정렬.
2. **`motion/ikin` 서비스 구현 (`sim/isaac_dsr_controller_node.py`)**
   - 현재 미구현으로 `check_pose_reachable()`가 `ikin_unavailable`로 우회 중 → `dsr_msgs2/srv/Ikin` 서비스를 `M0609Kinematics`로 구현해 Phase 1 사전 검사와 Phase 2 다중 후보 IK 필터를 Isaac Sim에서도 동일하게 구동.
3. **GT 배제 풀스택 검증 (`launch/cobot2_isaac.launch.py`, `eval/verify_isaac_e2e.py`)**
   - `SegmentAtPixel.action`(`16UC1`) + `grasp_estimator_node` + `task_orchestrator_node` + `task_executor_node` 연결.
   - `baseline_before_6dof`의 4개 대표 상황(박스 위 원거리 바나나, 바닥 마커, 오렌지, 인접 공구)을 Isaac Sim에 대응 재현.

- **Phase A 정합성 게이트**: GT 토픽 의존 `0`건 · `motion/ikin` 동작 확인 · RG2/손목/갭 Before-After 개별 원본 영상 확인 · `cobot2_control` `StopFlags` 무우회.

### Phase B. 원본 `cobot2` Phase 2 (6-DoF 다중 후보) & Phase 3 (`Active Viewpoint`) 구현·검증
*선행 목표: `baseline_before_6dof/report.md`의 다음 공식 마일스톤을 Isaac Sim에서 검증 후 `upstream` PR로 승격한다.*

- **현재 구현 상태 확인 (`2026-12-31`)**:
  - **Phase 2 (다중 후보 6-DoF 충돌/IK 필터)**: ThinkBook `feat/robot-tasks` (`bc643dd..f745d28`, **`upstream/main` 미푸시**)에서 **Step 2-A/2-B/2-C 구현 완료**(`grasp_6dof_selector.py`, `surface_normal.py`, `grasp_refine.py` 6-DoF 유지, `solve_ik_deg` 벽면 `PRESS`, Gazebo 4개 씬). `cobot2_isaac`에서는 **재구현하지 않고 `upstream/main` 푸시 후 머지**하며, 선행으로 겹치지 않는 `sim/isaac_dsr_controller_node.py`의 `motion/ikin` 서비스를 구현한다.
  - **Phase 3 (`Viewpoint-Aligned Active Grasp` / NBV BT)**: 설계 완료(`needs_nbv` 훅만 존재), 구현 대기.
- **검증 시나리오**: `01_banana_on_box` 원거리·단차 완주, 지지면 충돌 `0`건, `03_orange` 폭 오차 축소, `02_marker`/`04_hammer` 회귀 없음.

- **Phase B 정합성 게이트**: `GraspTarget` / `EstimateGrasp` 계약 확장 시 `interface_contract.md` 선갱신 · `src/` 순수 도메인/ROS 노드 분리 유지 · 실기 `Before` 대비 1:1 지표 비교 리포트.

### Phase C. 제어 슬롯 개방 & 단일 데이터 파이프라인 구축
*선행 목표: 학습 정책이 `cobot2_control` 안전 래퍼 안으로 정식 들어올 입구를 만든다.*

1. **`m0609_arm.py` 제어 슬롯 실제 구현**: 예약만 된 `ControllerType.COMPLIANCE`(`task_compliance_ctrl`, `set_desired_force`) 및 `ControllerType.SERVO_STREAM`(`servol_stream`, `speedl_stream`) 어댑터 추가 (실기·Gazebo·Isaac Sim 동일 계약).
2. **`mcap_to_lerobot.py` 단일 변환기**: `BagRecorder(profile="train")` Raw MCAP → LeRobot v3 변환기 구현(실기/Gazebo/Isaac Sim 공통 스키마).
3. **`ObjectAffordanceResolver` 경계 분리 & `GazeSnapshot` 스키마**: `robot_tasks.py`의 평탄 프리셋을 플러그인 함수로 분리해 S2(YAML) → S3(MOKA VLM) 교체를 단순화.
4. **엄격한 에피소드 품질/버킷 게이트** (Round 2 결함 재발 방지):
   - 배치 태스크(`place_at`, `clear_obstacle`): `XY` + **`Z` 안착 오차 + 직립(`tilt_deg`) + 정지 속도 + 그리퍼 개방** 동시 검증.
   - `handover`: `lift >= 50 mm OR disp >= 80 mm` 폐기 → **해제 직전 시점 `goal_xyz` 3D 반경 내 + 실제 파지 유지(`grip_detected`/폭)** 검증.
   - `(task, object, style)` **버킷별 목표 건수 쿼터** + 실패 자동 재시도 보충.
   - `clear_obstacle` / `place_at` 자연어 문구(`left`/`right`/`aside`)와 실제 목표 좌표 의미 일치.

- **Phase C 정합성 게이트**: `COMPLIANCE`/`SERVO_STREAM` 경계 단위 테스트 · MCAP 왕복 검증 · 불량(`ep_0018/0024` 유형) 차단 테스트 통과.

### Phase D. 3-트랙 DL/RL 선택적 투입 (서브스킬 한정)
1. **트랙 1 — Zero-shot VLM 어포던스 & 능동 탐색**: `MOKA` 시각 마크 부위 선택 + `Proto-B`(2.5D 가림 그림자 `PEEK_AROUND`) + `Proto-C`(`CLEAR_BLOCKER` → 기존 `PLACE_AT`/`PUSH_SLIDE` 재조합).
2. **트랙 2 — 서브스킬 IL (`ACT` / `Diffusion Policy` / `DP3`)**: `3~5 s` 비정형·연질 파지 및 동적 핸드오버 구간만 **실기 가능 입력**으로 학습 → `SERVO_STREAM` 슬롯으로 구동 (`StopFlags` 상시 감시).
3. **트랙 3 — 접촉 Residual RL + `HIL-SERL`**: `SLIDE_TO_EDGE_PICK`·`PULL_ARTICULATED`·`INSERT_DOCK` (`2~4 s`)만 `COMPLIANCE` 위 `|Δp| <= 6 mm` 잔차 보정으로 Isaac Sim/Lab 사전학습 → 실기 HMI 개입 MCAP으로 온라인 미세조정.

---

## 4. 단위 작업 체크리스트 (매 작업 완료 시 갱신)

- [x] **Phase A-1**: `sim/run_tabletop_sim.py` RG2 속도 램프(`0.567 rad/s`, `max Δq/0.1s: 0.927→0.057 rad`) · `contactOffset=2mm/restOffset=0mm` · `isaac_dsr_controller_node.py` `j5` 특이점 최소 변위 선택 & `motion/ikin` 서비스 구현 *(단위 `10/10`, 라이브 `runs/phase_a1_verify/` 검증 완료; 보수적 노이즈/지연 기본화 CLI 연결은 Phase A-2와 병행)*
- [x] **Phase A-2**: `launch/cobot2_isaac.launch.py` 정합화 (`sim_profile:=real_cal` 기본 · `tcp_z_mm=210.43` · `enable_closed_loop_refine=false` · `remote_seg_fallback_local=false` · `BagRecorder` MCAP) + `170 ms` 지연 루프 정착 안정화 (`settle_ok_ticks=15`, `ki=0.005`, `hold_q_cmd` 유지) + `banana` `PLACE_AT` 풀스택 E2E `SUCCEEDED` (`runs/phase_a2_e2e_v3/`, 배치 오차 `1.9 mm`, MCAP `1.87 MB`)
- [ ] **Phase B-1**: Phase 2 다중 후보 6-DoF 샘플링 + 7-link RG2 지지면 충돌 + `/motion/ikin` 필터
- [ ] **Phase B-2**: Phase 3 `Viewpoint-Aligned Active Grasp` (`Coarse → Look-at → Fine → TOOL Z`)
- [x] **Phase C-prereq (`mcap_to_lerobot` + 압축 녹화 + 엄격 품질 게이트)**: `BagRecorder`/압축 MCAP 자동 감지 변환(`data_gen/mcap_sync.py`, `mcap_to_npz.py --wrist-topic auto --strict-quality --max-per-bucket`, `convert_to_lerobot.py --include-force`), 압축 자동 분할 MCAP 녹화기(`data_gen/mcap_compress.py`, `record_episode_mcap.py`: `160.9 → 1.54 MiB/s`), 엄격 품질 게이트·버킷 쿼터(`data_gen/episode_quality.py`: `PLACE` 안착·직립·해제·연쇄이동 / `HANDOVER` `RELEASE` 직전 3D 거리+파지 유지 / 방향 문구 정합 / `(action, target, style)` 쿼터) 구현 및 검증 완료 (`real_cal` `PLACE_AT`/`HANDOVER` 통과, `PRESS` 드롭, Round 2 파일럿 `36/47 → 20/47` 결함 `16`건 차단 확인)
- [ ] **Phase C (잔여)**: `COMPLIANCE`/`SERVO_STREAM` 구현 + `ObjectAffordanceResolver` + `PRESS` 닫힘 팁 오프셋(`+27.14 mm`)/지연 보정 확인
- [ ] **Phase D**: VLM 어포던스 / `PEEK_AROUND` / 서브스킬 IL / 접촉 Residual RL 순차 적용
