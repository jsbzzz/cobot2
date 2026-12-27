# DL(IL · VLA) 및 RL 기반 스킬 학습 패러다임 비교와 실행 계획

본 문서는 보조공학 조작 시나리오(물체 특성별 적응 파지, 위치 이동, 사용자 전달 후 수령 대기, 가려진 물체 탐색을 위한 방해물 치우기, 스위치/얇은 물체 접촉 조작)를 구현할 때 **① 단위 스킬 분리/멀티태스크 학습**과 **② 처음부터 긴 호흡으로 묶는 Long-Horizon End-to-End(E2E) 학습**의 기술적 유불리를 분석하고, `cobot2_isaac` + `common_ros_ws` 위에서 즉시 착수 가능한 단계별 실행 및 검증 계획을 정의합니다.

---

## 1. 학습 패러다임 비교 분석: 단위/멀티태스크 스킬 vs Long-Horizon E2E

검토 대상 아키텍처는 다음 세 가지로 구분된다.
- **방식 A (개별 단일 스킬 모델 분리)**: 스킬마다 별도의 네트워크를 학습해 상위 FSM으로 연결
- **방식 B (계층형 멀티태스크 스킬 — System 2 플래너 + System 1 단일 멀티태스크 IL/VLA + 접촉 특화 RL)** *(채택 권장)*
- **방식 C (순수 Long-Horizon 단일 E2E)**: "방해물 치우기 → 타겟 탐색 → 집기 → 전달 위치 이동 → 수령 대기 및 개방" 전체를 하나의 연속 정책으로 학습

| 평가 축 | 방식 A: 개별 스킬 별도 모델 | **방식 B: 계층형 멀티태스크 System 1 + System 2 (채택)** | 방식 C: 순수 Long-Horizon E2E |
|---|---|---|---|
| **데이터 복잡도** | 선형 $O(N+M+K)$ (단, 스킬 간 시각·형상 표현 공유 불가) | **선형 $O(N+M+K)$ + 스킬 간 양의 전이(Positive Transfer)** | **조합 폭발 $O(N \times M \times K)$** (물체×방해물×목적지 조합마다 긴 데모 필요) |
| **물체 특성별 파지 디테일** | 파지 모델 내에서만 학습 | **단일 백본이 원통·평판·세장형 기하를 공동 학습해 일반화 우수** | 긴 이동 구간에 모델 용량이 분산되어 미세 파지 정밀도 저하 위험 |
| **비결정적 대기 HRI** (`받을 때까지 대기`) | 외부 게이트로 안정 처리 | **이동 스킬 종료 후 결정론적 외력/음성 게이트가 안전하게 처리** | **취약**: 고정 청크 호라이즌 내 임의 시간(2~20초) 대기 시 조기 개방·드리프트 발생 |
| **가려짐 해소** (`치우고 찾기`) | 상위 플래너가 분기 가능 | **System 2가 원래 타겟 기억 유지 → `clear` 후 재관측·파지 지시** | **취약**: 손목 카메라 시야에서 타겟이 사라진 동안 비마르코프 목표 기억 상실 |
| **RL 수렴성** (접촉·힘 제어) | 단기 접촉 구간 수렴 빠름 | **2~4초 접촉 스킬(슬라이드·버튼·Residual 보정)에 집중해 수십 분 내 수렴** | **수렴 붕괴**: 수백 스텝 뒤 보상에 대한 신용 할당(Credit Assignment) 실패 |
| **동작 연결 자연스러움** | 원점 복귀 시 끊김 발생 | **전이 분포 중첩(Transition Overlap) 학습으로 원점 복귀 없이 매끄럽게 연결** | 단일 궤적 내에서는 매끄러우나 중간 실수 시 복구 불가(누적 오차 증폭) |
| **GPU 메모리 운용** | 모델 $K$개 동시 상주 부담 | **상주형 멀티태스크 모델 1개(`lerobot_ros2_policy`) + 경량 RL MLP 1개** | 대형 시퀀스 컨텍스트 모델 필요 |

### 채택 근거 요약 (5대 핵심 원리)

1. **시간 비결정성과 HRI 안전성 분리 (`집어서 가져오고 받을 때까지 대기`)**
   - Action Chunking(`ACT`, `Diffusion Policy`, `SmolVLA`)은 고정 제어 주기($10\sim20\,\text{Hz}$)에서 향후 $k$스텝 행동 분포를 예측한다. 사용자의 수령 지연(수 초~수십 초)이나 중간 취소 명령은 물리 환경이 아닌 외부 에이전트(사람)의 비결정적 이벤트이므로, 신경망 내부에 암묵 학습시키면 평균 대기 시간 부근에서 그리퍼를 조기 개방할 위험이 크다. `전달 위치 도달(System 1 스킬)`과 `외력 당김(|ΔF| >= 4 N) / 음성 확인 시 개방(결정론적 HRI 게이트)`을 분리해야 안전하다.
2. **Eye-in-Hand 부분 관측성(POMDP) 극복 (`가려진 물건을 찾기 위해 다른 물건 치우기`)**
   - 손목 D435i 단독 시점에서는 앞의 방해물(`snack_box`)을 집어 옆으로 옮기는 동안 최종 목표(`medicine_bottle`)가 시야에서 사라진다. 상위 추론기(System 2: VLM 또는 가시성 상태머신)가 최종 목표를 작업 기억에 유지하고 하위 정책(System 1)에 `"move snack_box aside"` → `"pick medicine_bottle"` 순으로 부목표를 내려주는 구조(*Hi Robot*, *LiLo-VLA* 패러다임)가 새로운 배치에도 재학습 없이 동작한다.
3. **단일 멀티태스크 System 1을 통한 물체 특성 일반화**
   - 스킬을 시간축(3~8초)으로는 분할하되, 시각-운동 네트워크는 스킬별로 쪼개지 않고 **지시어/목표 조건부 단일 멀티태스크 정책**으로 통합 학습한다. 원통형(`mug`, `water_bottle`), 납작한 직육면체(`remote`, `smartphone`), 긴 도구(`spoon_tool`)를 다루는 시각 특징과 손목 회전 표현이 공유되어 적은 에피소드로도 자연스러운 접근·파지 자세가 형성된다.
4. **RL 호라이즌 단축과 Residual 결합**
   - 강화학습은 시각 탐색이나 장거리 이송이 아닌 **물리 접촉과 외력 피드백이 지배하는 2~4초 구간**(`flat_card` 슬라이드 파지, 스프링 스위치 `PRESS`, 혹은 모방학습 정책 위의 접촉 잔차 보정 $a_t = a_t^{\text{base}} + \Delta a_t^{\text{res}}$)에만 적용해 보상 희소성을 제거한다(*IndustReal*, *Policy Decorator*).
5. **전이 분포 중첩(Transition Distribution Overlap)을 통한 자연스러운 연결**
   - 모듈형 파이프라인이 어색해 보이는 주원인은 매 스킬마다 고정 관찰 자세(`lookout`)로 복귀하기 때문이다. 각 스킬의 초기 상태를 고정 점이 아닌 **직전 스킬의 종료 자세 분포**(공중 임의 위치 `XY ±6 cm`, `Z 180~310 mm`, `Yaw ±25°`)에서 시작하도록 데이터를 수집하면, 스킬 전환 시 정지·복귀 없이 연속 동작처럼 자연스럽게 이어진다.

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
  - `observation.images.wrist`: 손목 D435i RGB (`320×240`, `rgb8`) + 선택적 `universal_seg_tools` 타겟 마스크 어텐션 바이어스(`attn_bias_mild`)
  - `observation.images.top`: 작업대 전체 조망 RGB (`320×240`, `rgb8` — 손목 근접 시 주변 방해물·목적지 문맥 유지용)
  - `observation.state` (`float32[7]`): `[joint_1..joint_6 (rad), rg2_finger_joint (rad)]` (선택 확장: `external_tcp_force` `Fx, Fy, Fz`)
  - `task` (`string`): 자연어 스킬 지시어 (예: `"pick up the mug"`, `"move the snack_box aside to the left"`, `"place held object on coaster_plate"`)
- **행동(Action)**:
  - `action` (`float32[7]`): 목표 관절 위치 청크 (`chunk_size = 20`, 즉 2.0초 미래 궤적 예측 + `TemporalEnsembler` 지수 가중 블렌딩)

### 3.2 스킬 카탈로그
| 스킬 ID | 학습 방식 | 지시어 템플릿 예시 | 시작 분포 (Transition Overlap) | 종료 판정 조건 |
|---|---|---|---|---|
| `pick_object` | Multi-Task IL/VLA | `"pick up the <target>"` | `lookout` (50%) 또는 테이블 상공 임의 자세 (50%) | 물체 파지(`GRIP=1` / 폭 스톨) + 상방 `8 cm` 리프트 정착 |
| `clear_obstacle` | Multi-Task IL/VLA | `"move obstacle <obs> aside to <left\|right>"` | `lookout` 또는 타겟 전방 접근 자세 | 방해물 중심이 타겟 시선/접근 회랑 밖(`>= 10 cm`)으로 이동 후 개방·상승 |
| `place_to_target` | Multi-Task IL/VLA | `"place object into <tidy_tray\|coaster_plate\|place_default>"` | 물체를 파지한 공중 임의 자세 | 목표 구역 안착(`Fz >= 6 N` 또는 목표 높이) + 그리퍼 개방 + `6 cm` 상승 |
| `move_to_handover` | Multi-Task IL/VLA | `"bring object to user handover position"` | 물체를 파지한 공중 임의 자세 | `user_handover` 반경 `2.5 cm` 도달 및 속도 정착 (`MotionSettleDetector`) |
| `wait_handover_release` | 결정론적 HRI 게이트 | (액션 파라미터 `release_mode=force_pull`) | `move_to_handover` 종료 자세 | `\|ΔF_tcp\| >= 4.0 N` 당김 감지 또는 사용자 확인 입력 시 개방 |
| `press_switch` | Isaac Sim PPO (RL) | `"press <call_button\|lamp_switch>"` | 스위치 상공 `XY ±3 cm, Z +4~8 cm`, 그리퍼 닫힘 | 버튼 변위 `>= 4 mm` 달성 (`/sim/button_events`) & 피크 외력 `< 18 N` |
| `slide_pick_thin` | PPO / Residual RL | `"slide and pick flat_card"` | 카드 상공 `XY ±3 cm, Z +5 cm` | 테이블 가장자리/경사 밀기 접촉 유지 후 양 손가락 파지 성공 |

---

## 4. 단계별 구체 실행 계획 (Sprint 1 ~ 4)

### Sprint 1. 자동 시드 데이터 수집기 & 단일 멀티태스크 `ACT` 파일럿
1. **합성 데모 수집기 구현 (`data_gen/collect_lerobot_demos.py`)**
   - `cobot2_control`의 검증된 알고리즘 전문가(Expert)에 `clear_obstacle`(옆 빈 영역으로 `PLACE_AT` 또는 측면 `PUSH_SLIDE`) 스크립트 정책을 추가해 텔레옵 없이 시드 데모를 자동 생성한다.
   - 매 에피소드마다 물체 위치(`XY ±8 cm`), 회전(`Yaw ±90°`), 조명 강도(`±25%`), 시작 팔 자세(전이 분포 중첩)를 무작위화하고, **실제 물리 성공 조건을 통과한 에피소드만 LeRobot 데이터셋으로 기록**한다.
2. **파일럿 데이터셋 구성 (총 240 에피소드)**
   - 형상이 뚜렷이 다른 대표 물체 3종: `mug`(원통), `remote`(납작 직육면체), `spoon_tool`(세장형)
   - `pick_object` (3종 × 40 = 120 ep) + `clear_obstacle` (60 ep) + `place_to_target` (60 ep)
3. **1차 학습 및 폐루프 추론 연결**
   - LeRobot `ACT` (`chunk_size=20`, `kl_weight=10`, `batch_size=16`, ~50k steps) 학습
   - `common_ros_ws`의 `lerobot_ros2_policy` (`ExecuteSkill.action`) + `robot_safety_filter` → Isaac Sim 브리지로 연결해 동일 씬에서 폐루프 성공률 측정

### Sprint 2. `SmolVLA` + 세그멘테이션 어텐션 개입 및 9종 물체 확장
1. `assistive_room` 9종 전체 물체로 데이터셋 확장 (~600 에피소드)
2. `SmolVLA` (~450M) 파인튜닝 및 `universal_seg_tools` 연동:
   - `ExecuteSkill` 호출 시 `target_classes: ["medicine_bottle"]`, `intervention_profile: "attn_bias_mild"`를 전달해 다수 방해물이 밀집한 장면에서도 타겟 물체에 어텐션을 고정
3. 미학습 색상·조명·배치(OOD) 조건에서 `순수 RGB ACT` vs `Seg-Attention SmolVLA` 일반화 성능 비교

### Sprint 3. 접촉 특화 RL / Residual RL (`press_switch` · `slide_pick_thin`)
1. **경량 접촉 RL 환경 (`sim/rl_contact_env.py`)**
   - 관측(저차원 상태 + 외력, 총 22차원): `q(7) + q_dot(7) + tcp_to_target_est(3) + F_ext(3) + gripper_w(1) + contact_flag(1)` (시각 렌더링 없이 PhysX 고속 스텝으로 학습 시간 단축)
   - 행동(4차원): `[Δx, Δy, Δz, Δgrip]` (`±1.0 cm/step` 클램프, `robot_safety_filter` 한계 내)
   - 보상 함수:
     - `press_switch`: $R = 2.0 \cdot \text{stroke\_progress} + 10.0 \cdot \mathbb{I}(\text{stroke} \ge 4\,\text{mm}) - 0.05 \cdot \max(0, \|F_{\text{ext}}\| - 15)^2 - 0.01 \cdot \|\Delta a\|^2$
     - `slide_pick_thin` (Residual RL): 알고리즘 접근 궤적 위에 테이블 수직 접촉력($F_z \in [3, 8]\,\text{N}$)을 유지하며 카드를 손가락 안으로 밀어 넣는 잔차 행동 학습
2. 학습된 MLP 정책(수백 KB)을 `ExecuteSkill.action` 호환 ROS 2 노드로 감싸 `lerobot_ros2_policy`와 동일한 시나리오 매니저에서 호출 가능하게 통합

### Sprint 4. 가려짐 해소 · 수령 대기 포함 복합 시나리오 E2E 조립
- 상위 디스패처(`adapters/hierarchical_scenario_runner.py` + `robot_scenario_manager`) 구현:
  1. 목표 물체 가시성 및 주변 장애물 회랑(`detections_3d` 거리 `< 8 cm` 또는 가려짐) 확인
  2. 방해물 존재 시 `ExecuteSkill(clear_obstacle)` 자동 선행 → 재관측 루프(최대 2회)
  3. 타겟 확보 시 `ExecuteSkill(pick_object)` → 목적에 따라:
     - `PLACE / TIDY`: `ExecuteSkill(place_to_target)`
     - `HANDOVER`: `ExecuteSkill(move_to_handover)` → `wait_handover_release`(외력 당김 대기)
     - `SWITCH`: `ExecuteSkill(press_switch)` (RL 서버 호출)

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
