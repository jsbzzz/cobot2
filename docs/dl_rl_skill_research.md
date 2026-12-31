# 딥러닝(IL · VLA) 및 강화학습(RL) 기반 범용 로봇 스킬 학습 · 시나리오 통합 리서치

> [!NOTE]
> **문서 성격 — 알고리즘·논문 레퍼런스 아카이브 (`2026-12-31` 정합 안내)**  
> 본 문서는 IL/VLA/RL 방법론과 논문 조사를 보존한 참고 문서입니다. 본문 내 `common_ros_ws/ExecuteSkill`·`RunScenario` 표기는 초기 탐색 당시의 개념도이며, 실제 통합 실행 계약과 단계별 우선순위는 **`cobot2_msgs` / `ArmStep` / `StopFlags` / `BagRecorder` MCAP 단일 기준**인 [`dl_rl_execution_plan.md`](dl_rl_execution_plan.md) 및 [`multimodal_affordance_learning_roadmap.md`](multimodal_affordance_learning_roadmap.md)를 따릅니다.

본 문서는 `cobot2`의 알고리즘 기반 태스크(`cobot2_control`: 2-Step Closed-Loop `PLACE_AT`, `HANDOVER`, `TIDY`, `PRESS`, `PUSH_SLIDE`)와 `common_ros_ws`(`lerobot_ros2_policy`, `robot_safety_filter`, `robot_skill_interfaces`, `robot_scenario_manager`) 및 **Isaac Sim 5.1.0 / Isaac Lab** 환경을 결합해, **단위 스킬을 빠르게 수렴·일반화시키고 최종 복합 시나리오로 조립하는 실무 방법론과 주요 논문·사례**를 정리합니다.

---

## 1. 문제 정의: 왜 알고리즘 단독을 넘어 IL · RL · 하이브리드가 필요한가?

| 차원 | 알고리즘 프리미티브 (`cobot2_control`) | 모방학습 / VLA (`ACT` · `DP3` · `SmolVLA`) | 강화학습 (`Isaac Lab PPO` · `Residual RL`) |
|---|---|---|---|
| **강점** | 해석 가능, 안전 가드 엄격, 제로 데이터 즉시 실행 | 다중 모드·비정형 물체·자연어 지시 일반화, 연속 궤적 생성 | 물리 접촉(힘 제어·삽입·버튼·슬라이드) 최적 적응, 자동 탐색 |
| **한계** | 비정형 물체(손잡이·변형체)·복잡한 접촉 규칙 수작업 폭증 | 텔레옵 데이터 수집 비용, 분포 이탈(OOD) 시 복구 약함 | 보상 설계 난이도, 긴 호라이즌 탐색 느림, Sim-to-Real 갭 |
| **핵심 해법** | **데이터 생성기(Bootstrap Teacher)** & 안전 베이스라인으로 활용 | **MimicGen / 3D 표현(`DP3`) / Seg-Attention**으로 데이터 효율 극대화 | **GPU 병렬화(Isaac Lab) + Residual RL + Teacher-Student**로 수렴 가속 |

> **핵심 전략**: 알고리즘을 버리고 처음부터 End-to-End로 가는 대신, **알고리즘(데이터 부트스트랩 + 안전 가드) → 딥러닝 단위 스킬(범용 기하·시각 일반화) → Residual RL(접촉·정밀도 보정) → 계층적 시나리오 오케스트레이션(`RunScenario`)** 순서로 수렴 속도와 범용성을 동시에 확보한다.

---

## 2. 딥러닝(모방학습 · VLA)으로 단위 스킬을 빠르게 수렴 · 일반화하는 방법

### 2.1 대표 아키텍처 및 논문

| 방법 / 논문 | 핵심 메커니즘 | 수렴 속도 · 데이터 효율 | `cobot2_isaac` 적용 적합성 |
|---|---|---|---|
| **ACT** *(Zhao et al., RSS 2023 — "Learning Fine-Grained Bimanual Manipulation from Human Demonstrations")* | **Action Chunking**($k$스텝 행동 묶음 예측) + CVAE 잠재 스타일 + **Temporal Ensembling**으로 누적 오차(compounding error) 제거 | 소량(50~100 에피소드) 데모로 단일 RTX GPU에서 수 시간 내 수렴 | **매우 높음.** `common_ros_ws/lerobot_ros2_policy`가 ACT + Temporal Ensembling을 이미 지원 |
| **Diffusion Policy** *(Chi et al., RSS 2023)* | 조건부 디노이징 확산 모델로 다중 모드(좌/우 우회, 여러 파지 각도) 행동 분포를 평균 붕괴 없이 표현 | 50~200 데모, 안정적 추론(DDIM 8~16 스텝) | 높음. 다중 파지 후보(예: 컵 손잡이 vs 본체) 환경에 유리 |
| **DP3 (3D Diffusion Policy)** *(Ze et al., RSS 2024 — "3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations")* | 2D RGB 대신 **경량 3D 포인트클라우드 인코더**를 Diffusion Policy에 결합 | **10~40개 데모**만으로 높은 공간·시점·인스턴스 일반화 달성 | **매우 높음.** `universal_seg_tools/mask_to_3d_node`의 `/seg/target_cloud`와 직결 가능 |
| **SmolVLA** *(Hugging Face / LeRobot, 2025)* | ~450M 경량 **Vision-Language-Action** 모델. 대규모 오픈 로봇 데이터 사전학습 후 소량 파인튜닝 | 소비자 GPU(RTX 5070 12GB)에서 추론·파인튜닝 가능, 자연어 조건화 지원 | **즉시 사용 가능.** `common_ros_ws/lerobot_ros2_policy`가 SmolVLA + 외부 세그 어텐션 개입 내장 |

### 2.2 텔레옵 병목을 깨는 빠른 데이터 확장: **MimicGen** & **알고리즘 부트스트랩**
- **MimicGen** *(Mandlekar et al., CoRL 2023 — "MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations")*:
  - 소수의 시드 데모(예: 태스크당 ~10개)를 **객체 중심 서브태스크(Approach → Grasp → Lift → Place)**로 분해한 뒤, 새로운 물체 위치·자세에 맞춰 엔드이펙터 궤적을 **$SE(3)$ 변환**으로 재정렬해 시뮬레이션에서 자동 재생·성공 필터링한다(~200개 시드로 50,000+ 궤적 합성).
  - 현재 NVIDIA **Isaac Lab Mimic** 생태계와 결합해 GPU 병렬 환경에서 대량 합성 데이터를 뽑는 표준 파이프라인으로 자리 잡았다.
- **`cobot2_isaac` 전용 가속 레시피 (Zero-Teleop Bootstrap)**:
  1. `cobot2_control`의 검증된 알고리즘 태스크(`PLACE_AT`, `TIDY`, `PRESS`, `PUSH_SLIDE`) 자체가 **완벽한 자동 시드 데모 생성기** 역할을 한다.
  2. Isaac Sim `assistive_room`에서 물체 위치·회전·종류(9종+)·조명·카메라 미세 오프셋을 무작위화(Domain Randomization)하며 알고리즘 실행 + `bag_recorder` / LeRobot 포맷 자동 저장(성공 에피소드만 필터).
  3. 2D RGB 의존도를 낮추기 위해 `universal_seg_tools`의 **`mask_filter` / 세그 어텐션**(이미 `lerobot_ros2_policy`에 구현됨) 또는 **객체 중심 3D 점군(`DP3`)**을 입력으로 넣어 **배경·물체 외형 변화에 대한 일반화**를 극대화한다.

---

## 3. 강화학습(RL)으로 접촉 기반 단위 스킬을 빠르게 학습 · 전이하는 방법

순수 RL을 처음부터 End-to-End로 학습하면 보상 튜닝과 탐색 시간이 과도하다. 실무에서 **빠른 수렴 + 높은 Sim-to-Real 전이율**을 달성한 검증된 패턴 4가지는 다음과 같다.

### 3.1 핵심 논문 · 프레임워크

| 방법 / 논문 | 핵심 메커니즘 | 수렴 · 전이 강점 | `cobot2_isaac` 적용 스킬 |
|---|---|---|---|
| **Isaac Lab GPU-Parallel PPO** (`RSL-RL` / `rl_games`) | 단일 GPU에서 수천 개 물리 환경(2,048~4,096 envs)을 텐서 파이프라인으로 동시 시뮬레이션 | RTX 5070 12GB 기준 상태 기반 단위 스킬 수 분~수십 분 내 수렴 | 모든 단위 스킬의 기본 고속 학습 엔진 |
| **IndustReal / Factory** *(NVIDIA Research & USC, RSS 2023 → Isaac Lab 통합)* | 접촉 풍부 조립용 **SDF(Signed Distance Field) 기반 보상**, 시뮬레이션 인지 정책 업데이트(SAPU), 샘플링 커리큘럼, 정책 레벨 적분기 | 정밀 접촉 작업(삽입·정렬·슬라이드)의 높은 Zero-shot Sim-to-Real 전이 | **`PUSH_SLIDE`** (`flat_card`), **`PRESS`** (`switch_panel`), 정밀 `PLACE_ON_OBJECT` |
| **Residual RL — Policy Decorator / FIRe** *(Policy Decorator, ICLR/arXiv 2024; FIRe Force-Informed Residual Policy, Isaac Lab)* | 고정된 베이스 정책(알고리즘 또는 IL/VLA) 출력 $a_t^{\text{base}}$에 경량 RL 잔차 $\Delta a_t^{\text{res}}$를 더해 $a_t = a_t^{\text{base}} + \alpha \Delta a_t^{\text{res}}$로 보정 (유계 행동 공간 + 점진적 탐색 스케줄) | **가장 빠른 수렴**: 베이스가 매크로 이동을 해결하므로 RL은 마지막 수 cm 접촉·힘 보정만 학습 | **`cobot2_control` 또는 `SmolVLA`/`ACT` 위에 힘 기반 잔차 RL 레이어 추가** |
| **Teacher-Student (Asymmetric Actor-Critic + DAgger)** | 1단계: 시뮬 GT 상태(정확한 물체 포즈·접촉력)를 보는 Teacher를 고속 PPO로 학습 → 2단계: 손목 D435i RGB-D + 외력만 보는 Student로 증류 | 시각 RL의 고비용 렌더링 병목 회피, 실기 센서 관측만으로 정책 실행 | D435i 단독 관측 기반 `GRASP` · `PRESS` · `PUSH_SLIDE` |
| **HIL-SERL** *(UC Berkeley, 2024 — Human-in-the-Loop Sample-Efficient Robotic Learning)* | 소량 데모 + 이진 성공 분류기 + 실시간 개입(Off-policy RLPD/SAC 기반) | 실기/단일 환경에서 **1~2.5시간** 내 고빈도 정밀 조작 수렴 | 시뮬 사전학습 정책을 실기 M0609+RG2에서 안전하게 미세 조정(Fine-Tuning) |

### 3.2 RL 수렴을 결정짓는 4가지 실무 설계 규칙
1. **행동 공간(Action Space) 선택**: 자유 공간 이동보다 접촉 스킬에서는 **델타 엔드이펙터(OSC / Impedance Control) 또는 스텝 클램프가 걸린 델타 조인트(`robot_safety_filter`)**가 훨씬 빨리 수렴하고 실기 전이가 안전하다.
2. **스킬 단위 분해 (Short Horizon)**: "방 정리 전체"를 단일 RL로 풀지 않고, **2~5초 길이의 원자 스킬**(`align_and_grasp`, `compliant_press`, `card_push_slide`, `gentle_place`)로 쪼개야 보상 희소성(sparse reward)이 사라진다.
3. **Domain Randomization 범위 설계**: 물체 마찰계수(`0.4~1.4`), 질량(`±40%`), 초기 위치/각도, 카메라 장착 오차(`±15 mm`, `±2°` — `robot-scan` 실측 이슈 반영), F/T 센서 바이어스/노이즈, 깊이 노이즈를 커리큘럼으로 점진 확대한다.
4. **안전 필터 일관성**: 학습 시 적용한 관절 속도/스텝 클램프와 외력 상한(`safety_max_force_n`)을 추론 시에도 `common_ros_ws/robot_safety_filter`로 **동일하게 강제**한다.

---

## 4. 단위 스킬 → 복합 시나리오 통합 아키텍처 (`cobot2` + `common_ros_ws`)

단위 스킬을 IL이나 RL로 학습했더라도 **시나리오(예: "머그컵을 코스터에 올려놓고 호출 버튼 눌러 줘")**로 묶을 때 계층 구조가 없으면 실패 시 복구와 재사용이 불가능하다.

```text
[상위 시나리오 계층 — 의도 파싱 / 시선 지목 / 플래너]
  음성 STT / VLM Planner / 시선(/gaze/ray) → 목표 시퀀스 결정
                    │
                    ▼  RunScenario.action (common_ros_ws/robot_scenario_manager)
[오케스트레이터 계층 — 선언적 YAML 시나리오 + 상태/복구 관리]
  Step 1: lookout          (알고리즘 스킬 — M0609 관찰 자세)
  Step 2: approach_grasp   (IL/VLA: ACT·DP3·SmolVLA 또는 알고리즘 2-Step)
  Step 3: compliant_place  (Residual RL: 외력 감응 안착)
  Step 4: press_button     (Residual RL / IndustReal: 스프링 스위치 누름)
                    │
                    ▼  ExecuteSkill.action (common_ros_ws/robot_skill_interfaces)
[공용 실행 · 안전 경계 — Sim과 실기 100% 동일]
  ├─ 알고리즘 실행기: cobot2_control (task_executor_node)
  ├─ DL/VLA 실행기  : lerobot_ros2_policy (ExecuteSkill Action Server)
  ├─ RL 실행기      : isaac_rl_policy_node (동일 ExecuteSkill Action Server)
  └─ 공통 안전 가드  : robot_safety_filter (관절 스텝·리미트·NaN 클램프)
                    │
                    ▼
[하위 하드웨어 추상화 — 실기 M0609+RG2 / Gazebo / Isaac Sim 5.1.0 드롭인 교체]
```

### 스킬 체이닝(Skill Chaining) 안정화 포인트
- **사전조건(Precondition) / 사후조건(Postcondition) 명시**: 각 스킬은 시작 자세 분포(예: Pre-grasp 반경 `±5 cm` 이내)와 종료 검증 조건(예: `/onrobot/status` `GRIP=1`, `/sim/button_events` 발생, `/rt_topic/external_tcp_force` 안정화)을 가진다.
- **전이 분포 정렬(Transition Alignment)**: 스킬 A의 종료 상태 분포가 스킬 B의 초기 상태 분포(Reset Distribution) 안에 들어가도록 학습 시 `reset` 범위를 겹쳐 설계한다(예: 알고리즘 `Pre-grasp` 이동 → IL/RL `Local Grasp` 시작 범위 `±4 cm, ±15°`).
- **공통 액션 계약(`ExecuteSkill.action`)**: 알고리즘·ACT/DP3/SmolVLA·Residual RL 모두 동일한 `ExecuteSkill` 액션 인터페이스로 감싸면, **`robot_scenario_manager` YAML에서 `skill_backend` 한 줄만 바꿔** 전체 시나리오 내 개별 스킬을 점진적으로 교체·A/B 비교할 수 있다.

---

## 5. `cobot2_isaac` 단계별 실행 로드맵 (권장 우선순위)

| 단계 | 방식 | 구체적 실행 내용 | 기대 효과 |
|---|---|---|---|
| **1단계 (데이터 부트스트랩)** | 알고리즘 → 합성 데이터 | `cobot2_control` 2-Step 태스크를 Isaac Sim `assistive_room` + Domain Randomization에서 자동 실행 → 성공 궤적을 LeRobot 포맷으로 200~500 에피소드 축적 | 텔레옵 없이 **즉시 고품질 시드 데이터 확보** |
| **2단계 (단위 IL/VLA 스킬)** | `ACT` / `DP3` / `SmolVLA` | 1단계 데이터 + `universal_seg_tools` `mask_filter`로 `grasp_object` · `place_on_coaster` 학습 → `common_ros_ws/lerobot_ros2_policy`로 동일 Isaac Sim 씬에서 알고리즘과 성공률 비교 | 비정형 물체·미세 위치 오차에 대한 **일반화 확보** |
| **3단계 (접촉 Residual RL)** | Isaac Lab `PPO` + `Policy Decorator` / `FIRe` | 접촉이 까다로운 **`PRESS`**(스프링 버튼)와 **`PUSH_SLIDE`**(`flat_card`)에 대해 알고리즘/IL 베이스 위 **외력(`/rt_topic/external_tcp_force`) 기반 Residual RL** 학습 | 접촉 실패율 급감, 짧은 학습 시간(수십 분) |
| **4단계 (시나리오 통합 & 실기 전이)** | `robot_scenario_manager` + `HIL-SERL` | `RunScenario.action` YAML로 다중 스킬 체이닝 검증 → `robot_safety_filter` 유지한 채 실기 M0609+RG2 배포 및 필요 시 소량 실기 미세조정 | 시뮬 검증 시나리오의 **안전한 Sim-to-Real 배포** |

---

## 6. 참고 문헌 및 프레임워크
1. Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023). *Learning Fine-Grained Bimanual Manipulation from Human Demonstrations (ACT)*. RSS 2023.
2. Chi, C., et al. (2023). *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. RSS 2023.
3. Mandlekar, A., et al. (2023). *MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations*. CoRL 2023.
4. Tang, B., Lin, M. A., Akinola, I., Handa, A., Sukhatme, G. S., Ramos, F., Fox, D., & Narang, Y. (2023). *IndustReal: Transferring Contact-Rich Assembly Tasks from Simulation to Reality*. RSS 2023 (NVIDIA Isaac Lab 통합).
5. Ze, Y., Zhang, G., Zhang, K., Hu, C., Wang, M., & Xu, H. (2024). *3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations (DP3)*. RSS 2024.
6. Yuan, X., et al. (2024). *Policy Decorator: Model-Agnostic Online Refinement for Large Policy Model*. ICLR / arXiv 2024.
7. Luo, J., et al. (2024). *Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning (HIL-SERL)*. UC Berkeley.
8. Hugging Face LeRobot & SmolVLA (2024–2025). Open-source imitation learning & compact VLA framework (`common_ros_ws/src/lerobot_ros2_policy` 연동).
