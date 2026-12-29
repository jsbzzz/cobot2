# DL(IL · VLA) 및 RL 기반 스킬 학습 패러다임 비교와 실행 계획

본 문서는 보조공학 조작 시나리오(물체 특성별 적응 파지, 가변 위치 이동, 사용자 전달 후 수령 대기, 가려진 물체 탐색을 위한 방해물 치우기, 스위치/얇은 물체 접촉 조작)를 구현할 때 **① 개별 동작 분리 학습**, **② 가변 목표(`env_state`) 태스크 단위 E2E + `DL+F/T` 하이브리드 + 접촉 RL**, **③ 순수 Long-Horizon 단일 E2E**의 기술적 유불리를 비교하고, `cobot2_isaac` + `common_ros_ws` + 실사 PBR YCB 씬(`assistive_room_pbr.yaml`) 위에서의 실행·검증 계획을 정의합니다.

---

## 1. 학습 패러다임 비교 분석: 동작 분리 vs 가변 목표 태스크 E2E vs Long-Horizon E2E

검토 대상 아키텍처는 다음 세 가지로 구분된다.
- **방식 A (개별 동작 별도 모델 분리)**: `pick`, `move/place`, `press` 등 단계마다 별도 네트워크를 학습해 상위 FSM으로 연결
- **방식 B (가변 목표 태스크 단위 E2E + `DL+F/T` 하이브리드 + 접촉 RL + System 2 플래너)** *(채택 기준)*
- **방식 C (순수 Long-Horizon 단일 E2E)**: "방해물 치우기 → 타겟 탐색 → 집기 → 전달 위치 이동 → 수령 대기 및 개방" 전체를 하나의 연속 정책으로 학습

| 평가 축 | 방식 A: 개별 동작 별도 모델 | **방식 B: 가변 목표 태스크 E2E + `DL+F/T` + RL (채택)** | 방식 C: 순수 Long-Horizon E2E |
|---|---|---|---|
| **동작 연결 자연스러움** | `pick`→`place` 전환 지점 단절 | **접근~파지~목적지 이동~안착을 단일 6~12초 궤적으로 학습해 매끄럽게 연결** | 단일 궤적 내는 매끄러우나 중간 실수 시 복구 불가 |
| **가변 목표 / 사용자 방향** | 이동 모듈을 별도로 호출해야 함 | **`wrist`+`top` 듀얼 카메라 + `params_json.env_state` 조건으로 가변 `xyz`/`yaw` 직접 반영** | 조합 폭발 $O(N \times M \times K)$ |
| **물체 특성별 파지 디테일** | 파지 모델 내에서만 학습 | **실사 PBR YCB 메쉬 + 단일 멀티태스크 백본 공동 학습으로 형상 일반화 우수** | 긴 이동 구간에 모델 용량 분산 |
| **버튼 누르기 (`PRESS`)** | 별도 정책/규칙 필요 | **DL이 정면/수직 `3~6 cm` 앞 정렬 접근 + `F/T ForceExceed` 종료 게이트 결합** | 과압(`20 N` 초과) 위험 증가 |
| **비결정적 대기 HRI** (`받을 때까지 대기`) | 외부 게이트로 안정 처리 | **전달 자세 정지까지 E2E, 수령 개방은 결정론적 외력(`|ΔF| ≥ 4 N`)/음성 게이트 분리** | **취약**: 임의 대기 시간(2~20초) 동안 조기 개방·드리프트 발생 |
| **가려짐 해소** (`치우고 찾기`) | 상위 플래너가 분기 | **System 2(`robot_scenario_manager`)가 `clear_obstacle` → 재관측 → 본 태스크 순으로 호출** | **취약**: 가려진 동안 비마르코프 목표 망각 |
| **연속 힘 유지 RL** (`flat_card`) | 단기 접촉 구간 수렴 빠름 | **바닥 수직력 유지가 필수인 2~4초 슬라이드 접촉에만 PPO/Residual RL 집중** | **수렴 붕괴**: 장기 보상 신용 할당 실패 |

### 채택 근거 요약 (5대 핵심 원리)

1. **가변 목표 태스크 E2E (`env_state` + 듀얼 카메라)**
   - `common_ros_ws`의 `lerobot_ros2_policy`는 `ExecuteSkill.params_json["env_state"]` → `observation.environment_state` 바인딩과 손목(`wrist`) + 조망(`top`) 다중 카메라 입력을 이미 지원한다.
   - 따라서 `pick`과 `place/transport`를 인위적으로 쪼개지 않고 **`pick_and_place(env_state=목표 xyz)`**, **`pick_and_handover(env_state=사용자 xyz/방향)`**, **`clear_obstacle(env_state=치울 방향)`**을 6~12초 단일 태스크 E2E로 학습한다.
2. **시각 Sim-to-Real Gap 차단 (실사 PBR YCB 에셋 + DR + Co-training)**
   - 단색 기하 프록시(`box`/`cylinder`/`sphere`)는 파이프라인(Sim-to-Sim) 검증에만 제한하고, 본 학습에서는 `assistive_room_pbr.yaml`(공식 Isaac Sim 5.1.0 YCB `Axis_Aligned` 텍스처 메쉬 + 나무/마루 PBR 텍스처 + `convexDecomposition`/`convexHull` 충돌체)과 조명·배경·마찰 도메인 랜덤화(DR)를 사용한다.
   - 실기 전이 단계에서는 시뮬 대량 학습 모델 위에 실기 M0609+RG2+D435i 소량 데모(20~50개)를 혼합 파인튜닝(Co-training)한다.
3. **일반 버튼 누르기는 `DL + F/T 종료 게이트` 하이브리드**
   - 단순 정면/수직 스위치(`call_button`, `lamp_switch`)는 연속 순응 제어가 필요 없으므로, DL이 그리퍼를 닫고 버튼 정면 `3~6 cm` 앞까지 자세를 맞춰 접근한 뒤 **저속 전진 + `ForceExceed("z", touch_force_n)` 감지 시 즉시 정지·후퇴**하도록 구성한다.
4. **연속 힘 유지 접촉만 RL / Residual RL 집중**
   - `flat_card` 슬라이드 파지처럼 바닥 수직력($F_z \in [3, 8]\,\text{N}$)을 **지속 유지하며 이동**해야 하는 2~4초 구간에만 PPO / Residual RL($a_t = a_t^{\text{base}} + \Delta a_t^{\text{res}}$)을 사용한다.
5. **시간 비결정성과 POMDP 분리**
   - 사람이 언제 받을지 모르는 대기(`wait_handover_release`)는 외력 당김(`|ΔF| >= 4 N`) / 음성 확인 게이트에, 가려진 목표물 재탐색은 System 2(`robot_scenario_manager`)에 분리한다.

---

## 2. 목표 통합 아키텍처 (`cobot2_isaac` + `common_ros_ws`)

```text
[System 2: 상위 시나리오 추론 · 작업 기억 · 가려짐/HRI 분기]
  시선(/gaze/ray) + 음성 의도 + 세그 가시성(detections_3d) 판단
  (예: 타겟 가려짐/회랑 부족 시 clear_obstacle 선행, 전달 후 HRI 외력 대기)
                         │
                         ▼  RunScenario.action / 동적 스킬 디스패치
[오케스트레이션 & 안전 경계 (common_ros_ws 표준 계약)]
  robot_scenario_manager  ──(ExecuteSkill.action)──▶  스킬 서버 라우팅
                                                        │
        ┌───────────────────────────────────────────────┼──────────────────────────────────────────┐
        ▼                                               ▼                                          ▼
[System 1-A: 멀티태스크 IL/VLA]              [System 1-B: 접촉 특화 RL]                 [결정론적 HRI / 안전 게이트]
 lerobot_ros2_policy (ACT / SmolVLA)          isaac_rl_skill_node (PPO / Residual)       cobot2_control 프리미티브
 + universal_seg_tools (타겟 어텐션 마스크)    + 6축 외력(/rt_topic/external_tcp_force)   - wait_handover_release (4N 당김)
 - pick_object (형상별 파지 디테일)           - press_switch (스프링 버튼 컴플라이언스)  - lookout / 비상 외력 정지
 - clear_obstacle (방해물 옆으로 치우기)      - slide_pick_thin (6mm 카드 슬라이드)
 - place_on_target / move_to_handover         - residual_place (정밀 접촉 안착 보정)
        │                                               │                                          │
        └───────────────────────┬───────────────────────┘                                          │
                                ▼                                                                  │
                  robot_safety_filter (N-DoF 관절 스텝 · 리미트 · NaN 클램프)                      │
                                │                                                                  │
                                └───────────────────────┬──────────────────────────────────────────┘
                                                        ▼
             [공용 하위 HAL — 실기 M0609+RG2 / Gazebo / Isaac Sim 5.1.0 드롭인 브리지]
```

---

## 3. 원자 스킬 명세 및 입출력 설계

### 3.1 공통 상태 · 행동 공간 (IL / VLA 트랙)
- **제어 주기**: 정책 추론 및 명령 갱신 `10 Hz` (하위 Isaac Sim `SingleArticulation` 및 `robot_safety_filter`는 `50~60 Hz` 보간 구동)
- **관측(Observation)**:
  - `observation.images.wrist`: 손목 D435i RGB (`320×240` 또는 `640×480`, `rgb8`) + 선택적 `universal_seg_tools` 타겟 마스크 어텐션 바이어스(`attn_bias_mild`)
  - `observation.images.top`: 작업대 전체 조망 RGB (`320×240` 이상, `rgb8` — 목적지·방해물·사용자 방향 문맥 유지용)
  - `observation.state` (`float32[7]`): `[joint_1..joint_6 (rad), rg2_finger_joint (rad)]` (선택 확장: `external_tcp_force` `Fx, Fy, Fz`)
  - `observation.environment_state` (`float32[4]`): 가변 목표 조건 `[goal_x_m, goal_y_m, goal_z_m, approach_yaw_rad]` (`ExecuteSkill.params_json["env_state"]`로 직결)
  - `task` (`string`): 자연어 태스크 지시어 (예: `"pick up the banana and place it at the target position"`, `"pick up the mug and hand it over"`, `"press the call_button"`)
- **행동(Action)**:
  - `action` (`float32[7]`): 6-DoF 목표 관절 위치 청크 (`chunk_size = 20`, 2.0초 미래 궤적 예측 + `TemporalEnsembler`)

### 3.2 태스크 카탈로그 (가변 목표 E2E + `DL+F/T` + RL)
| 태스크 ID | 학습 방식 | `env_state` / 입력 조건 | 시작 → 종료 판정 |
|---|---|---|---|
| `pick_and_place` | Multi-Task IL/VLA (E2E) | `[goal_x, goal_y, goal_z, yaw]` (고정 구역 또는 가변 시선 좌표) | 관찰/임의 공중 자세 → 파지 → 목표 이동 → 안착·개방 (`6~12 s`) |
| `pick_and_handover` | Multi-Task IL/VLA (E2E) | `[user_x, user_y, user_z, user_yaw]` (기본 `user_handover`, `ry≈135°`) | 관찰/임의 공중 자세 → 파지 → 사용자 방향 틸트 자세 도달·정지 |
| `clear_obstacle` | Multi-Task IL/VLA (E2E) | `[drop_x, drop_y, drop_z, 0.0]` | 방해물 접근 → 파지 → 타겟 회랑 밖(`>= 10 cm`) 이동·개방 |
| `press_button` | `DL + F/T` 하이브리드 | `[btn_x, btn_y, btn_z, normal_yaw]` | DL이 닫힌 그리퍼로 정면 `3~6 cm` 앞 정렬 접근 → 저속 전진 + `ForceExceed("z", 8.0 N)` 정지·후퇴 |
| `wait_handover_release` | 결정론적 HRI 게이트 | `release_mode=hybrid` | `pick_and_handover` 정지 후 `|ΔF_tcp| >= 4.0 N` 당김 감지 또는 음성 확인 시 개방 |
| `slide_pick_thin` | PPO / Residual RL | 저차원 22차원 상태 + 6축 F/T | 바닥 수직력($F_z \in [3, 8]\,\text{N}$) 유지 슬라이드 파지 (`2~4 s`) |

---

## 4. 단계별 구체 실행 계획 (Sprint 1 ~ 4)

### Sprint 1. 자동 시드 데이터 수집기 & 가변 목표 멀티태스크 `ACT` 파일럿
1. **실사 PBR 환경 (`assistive_room_pbr.yaml`) 정리 & `Before` 기준선 고정 (`runs/baseline_algorithm/`)**
   - `scripts/fetch_isaac_assets.py`로 수집한 공식 Isaac Sim 5.1.0 YCB `Axis_Aligned` 텍스처 에셋 + 나무/마루 PBR 작업대에서 `mug`, `banana`, `pudding_box`, `large_marker`, `call_button` 시야·간격·파지 여유(`grip_depth`)를 정돈한다.
   - 학습 모델 도입 전, 고정 시드 평가셋에서 현행 `cobot2_perception` + `cobot2_control` 기준선을 `runs/baseline_algorithm/`에 먼저 보존한다.
2. **가변 목표 태스크 E2E 자동 수집기 구현 (`data_gen/collect_lerobot_demos.py`)**
   - `cobot2_control`의 6-DoF 플래너(`GraspTarget.quat_xyzw` 경사 접근, `ExecutionJitter` DART, `HANDOVER` `ry=135°`)를 전문가(Expert)로 돌려 텔레옵 없이 시드 데모를 자동 생성한다.
   - 매 에피소드마다 물체 위치(`XY ±8 cm`), 회전(`Yaw ±90°`), 목표 좌표(`env_state=[goal_x, goal_y, goal_z, yaw]`), 조명 강도(`±25%`), 시작 팔 자세(홈 50% + 공중 임의 자세 50%)를 무작위화하고 **물리 성공 에피소드만 LeRobot 데이터셋으로 기록**한다.
3. **1차 학습 및 폐루프 추론 연결**
   - `pick_and_place` (120 ep) + `pick_and_handover` (60 ep) + `clear_obstacle` (60 ep) 파일럿 240 에피소드로 **`ACT` (`chunk_size=20`, `observation.environment_state` 포함)** 학습
   - `common_ros_ws`의 `lerobot_ros2_policy` (`ExecuteSkill.action`, `params_json["env_state"]`) + `robot_safety_filter` → Isaac Sim 브리지로 폐루프 성공률 측정

### Sprint 2. `SmolVLA` + 세그멘테이션 어텐션 개입 + `DL+F/T` 버튼 누르기 확장
1. `assistive_room_pbr.yaml` 전체 YCB 에셋 + 조명/배경/마찰 도메인 랜덤화(DR)로 데이터셋 확장 (~600 에피소드)
2. `press_button` 태스크(`DL 정면 3~6 cm 앞 정렬 접근 + ForceExceed("z", 8.0 N) 안전 정지·후퇴`)를 멀티태스크 데이터셋 및 실행기에 추가
3. `SmolVLA` (~450M) 파인튜닝 및 `universal_seg_tools` (`attn_bias_mild`) 연동으로 미학습 배치/텍스처(OOD) 일반화 비교 + 실기 소량 데모(20~50개) Co-training 검증

### Sprint 3. 연속 힘 유지 접촉 특화 RL / Residual RL (`slide_pick_thin`)
1. **경량 접촉 RL 환경 (`sim/rl_contact_env.py`)**
   - 관측(저차원 상태 + 외력, 총 22차원): `q(7) + q_dot(7) + tcp_to_target_est(3) + F_ext(3) + gripper_w(1) + contact_flag(1)`
   - 행동(4차원): `[Δx, Δy, Δz, Δgrip]` (`±1.0 cm/step` 클램프, `robot_safety_filter` 한계 내)
   - 보상 함수:
     - `slide_pick_thin` (Residual RL): 알고리즘 접근 궤적 위에 테이블 수직 접촉력($F_z \in [3, 8]\,\text{N}$)을 유지하며 카드를 손가락 안으로 밀어 넣는 잔차 행동 학습
2. 학습된 MLP 정책(수백 KB)을 `ExecuteSkill.action` 호환 ROS 2 노드로 감싸 `lerobot_ros2_policy`와 동일한 시나리오 매니저에서 호출 가능하게 통합

### Sprint 4. 가려짐 해소 · 수령 대기 포함 복합 시나리오 E2E 조립
- 상위 디스패처(`adapters/hierarchical_scenario_runner.py` + `robot_scenario_manager`) 구현:
  1. 목표 물체 가시성 및 주변 장애물 회랑(`detections_3d` 거리 `< 8 cm` 또는 가려짐) 확인
  2. 방해물 존재 시 `ExecuteSkill(clear_obstacle)` 자동 선행 → 재관측 루프(최대 2회)
  3. 타겟 확보 시 목적에 따라:
     - `PLACE`: `ExecuteSkill(pick_and_place, params_json={"env_state": [...]})`
     - `HANDOVER`: `ExecuteSkill(pick_and_handover, params_json={"env_state": [...]})` → `wait_handover_release`(외력 당김 `|ΔF| >= 4 N` 대기)
     - `PRESS`: `ExecuteSkill(press_button)` (`DL + F/T 종료 게이트`)
     - `SLIDE_CARD`: `ExecuteSkill(slide_pick_thin)` (RL 서버 호출)

---

## 5. 검증 · 관측 계획 (Verification & Observability Gate)

1. **`Before` 기준선 포착 (`runs/baseline_algorithm/`)**
   - 학습 정책 도입 전, 고정 시드 평가셋(물체별 10회: 단일 파지 / 인접 방해물 배치 / 스위치 누름 / 얇은 카드)에서 현재 알고리즘 스택(`cobot2_control`)의 성공률, 평균 완료 시간(`s`), 피크 외력(`N`), 배치 오차(`mm`), 실패 원인을 `metrics.json`·`summary.csv` 및 케이스별 원본 해상도 PNG로 먼저 보존한다.
2. **내부 중간 상태 노출 및 개별 원본 산출물 (`runs/<sprint_id>/`)**
   - **데이터셋 감사 (`runs/dataset_audit/`)**: 수집된 에피소드의 관절 속도·외력 분포 히스토그램 CSV/PNG 및 에피소드별 시작/접촉/종료 원본 프레임 PNG(단일 저해상도 그리드 병합 대신 개별 원본 우선 보존).
   - **IL/VLA 진단**: `lerobot_ros2_policy`의 `telemetry` (`infer_ms`, `target_attention`, `distractor_attention`), 어텐션 오버레이(`attn/wrist/image_raw`) 개별 PNG, 청크 전환 시점의 관절 명령 불연속량(`max |Δq| rad`) 시계열 CSV.
   - **RL 진단**: 학습 스텝별 성공률·보상·피크 외력 곡선 CSV/PNG 및 테스트 실행 시 `시간 vs (TCP Z, 버튼 변위 mm, 외력 Fz N)` 시계열 리포트.
3. **모듈 경계(Seam) 및 다회차 리셋 오염 검증**
   - **경계 계약 테스트**: `cobot2` (`joint_1..6` + `rg2`, `rad`, `rgb8`) ↔ `lerobot_ros2_policy` ↔ `robot_safety_filter` 간 관절 인덱스 순서·단위·이미지 채널 일치 단위 테스트, 비정상 입력(빈 세그 마스크, NaN 깊이, 타임아웃 취소) 방어 테스트.
   - **연속 에피소드 상태 오염 검증**: 시뮬레이터 재기동 없이 `Episode 1 → Reset → Episode 2 ... → Episode 10` 연속 실행 시 `TemporalEnsembler` 버퍼, `tf2` 캐시, F/T 센서 영점(`tare`)이 누적 오차 없이 초기화되는지 검증한다.
