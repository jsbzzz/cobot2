# Closed-Loop Orchestrator & Phased Integration Plan

음성(`VoiceProcessing`), 시선·테이블 스캔(`eye_tracking/robot_scan`), 파지 실행(`cobot2_control` · `cobot2_perception`)을 **단일 상위 오케스트레이터(`task_orchestrator_node`)** 위에서 단계적으로 통합·고도화하기 위한 설계 계획서입니다.

---

## 1. 아키텍처 원칙

- **하위 실행 계층 무손상 유지**: `cobot2_control/task_executor_node` (`ExecuteTask`, `ManualMove`, `/cobot2/emergency_stop`, Fail-Hold)와 `cobot2_perception/grasp_estimator_node` (`EstimateGrasp`)는 원자적 실행·인식 서버로 유지합니다.
- **오케스트레이터가 시선·탐색 동작 방식을 결정**: 시선·테이블 인지 모듈이 로봇을 직접 제어하지 않고, 상위 오케스트레이터가 단계별 모드(Stage A → B → C)에 따라 시선/맵 정보를 조회해 `ExecuteTask`로 위임합니다.
- **경계 어댑터 분리 (임시 격리 → 정식 메시지 수렴)**:
  - 병렬 개발 중 외부 프로토타입 토픽(`/table/objects`, `/gaze/target`, `/gaze/confirmed` JSON 및 `/voice/command`, `/voice/this`, `/voice/keyword`)은 얇은 어댑터 계층에서 내부 정규 타입으로 변환해 소비합니다.
  - 통합 완료 후 `cobot2_msgs` 정식 메시지(`SceneState.msg`, `SceneObject.msg`, `RunMission.action`)로 직결되면 임시 어댑터는 제거합니다.
- **동작 단위 분리 (FSM → BT 무손상 전환 대비)**:
  - 시선 조회, 파지 실행, 사후 검증, 복구 분기 등 개별 스킬 호출 로직은 ROS 비의존 순수 Python 함수/클래스로 분리해, Stage A/B의 경량 FSM에서 Stage C 이후 Behavior Tree(`py_trees`)로 전환할 때 재작성 비용을 최소화합니다.

---

## 2. 단계별 통합 및 시선·탐색 진화 계획

### Stage A — 초기 맵 스캔 + 명령 후 시선 확정 통합 (우선 구현 · 통합 검증)
*기존 `eye_tracking/robot_scan` (`live_table.py`, `gaze_live.py`) + `VoiceProcessing` 방식과의 즉시 호환·통합 검증 단계.*

1. **초기 씬 캐시**: 작업대 초기 스캔 결과(`/table/objects`)로 `SceneCache` 초기화.
2. **명령 수신**: `/voice/command` (`MOVE=1 → PLACE_AT`, `PRESS=2 → PRESS`, `BRING=3 → HANDOVER`) + `/voice/this` (같은 문장 `id`로 지시어 매칭) + `/voice/keyword` (도구·목적지) 수신.
3. **대상 확정**: 지시어 포함 시 `/gaze/confirmed` (또는 최신 `/gaze/target`)와 매칭해 대상 객체 좌표 확정 → 필요 시 `/cobot2/estimate_grasp` 호출.
4. **실행 및 복귀**: `ExecuteTask` 호출 (**`enable_closed_loop_refine=False`** 기본) → 완료 후 `RETURN_LOOKOUT`.
5. **안전 경계**: `GRASP_MISSED`만 `holding_object == False` 조건 하에 최대 1회 재시도 허용; `FORCE_EXCEEDED`, `CANCELED`(비상정지), `ARM_ERROR`, `holding_object == True` 실패는 즉시 `NEED_OPERATOR` (Fail-Hold).
6. **통합 테스트 방식**: 먼저 격리 도메인(`local 99`)에서 모의 `/table/objects`, `/gaze/confirmed`, `/voice/*` 발행기로 E2E 계약을 검증한 뒤, 실기에서 각 모듈을 함께 기동해 통합 확인.

### Stage B — 음성 토큰 스트리밍 기반 시선 선점 (`Early Latch`)
*Stage A 파이프라인 위에 지연 시간 개선만 비파괴적으로 추가.*

- **문제**: 문장 단위 STT(1.2 s 무음 + Whisper + LLM)는 발화 종료 후 3~5초가 걸려, 사용자가 *"이거 저기 옮겨줘"* 를 말한 뒤 시선을 읽으면 이미 다른 곳을 보고 있을 가능성이 높음.
- **설계**:
  - `VoiceProcessing` 내부의 로컬 `Vosk` 실시간 부분 텍스트(`live_text.py`)에서 `"이거/그거/저거"` 토큰이 감지되는 **즉시** 경량 시선 선점 이벤트(타임스탬프)를 발행.
  - 오케스트레이터/시선 어댑터는 **그 시점의 시선 후보 스냅샷을 미리 고정(Early Latch)** 해 보관.
  - 실제 로봇 동작 개시는 부정·정정 문장(`"해머 말고 드라이버"`, `"안 옮겨"`) 오작동 방지를 위해 **문장 확정 후** 수행하되, 대상 좌표는 선점해 둔 시선 스냅샷을 사용.

### Stage C — `WATCHING_IDLE` 동적 델타 갱신 + 사후 검증 + 능동 재탐색
*정적 맵 기반에서 일상 보조 로봇용 상시 Closed-Loop로 전환.*

- **`WATCHING_IDLE`**: `RETURN_LOOKOUT` 정지 상태(`ArmTelemetry.busy == False`, 이동 종료 후 `0.5 s` 안정화 이후)에서만 `1~2 Hz`로 `live_table` 또는 경량 3D CC를 돌려 **초기 맵 위에 바뀐 물체(`ADDED`/`MOVED`/`REMOVED`)만 델타 갱신**.
- **`VERIFY_POST_TASK`**: 태스크 완료 후 `LOOKOUT` 복귀 → 신선 1프레임으로 원래 위치 소실·목적지 배치 여부를 사후 판정.
- **다단 재탐색 (`TARGET_LOST` 확장)**: 근거리 깊이 사각지대 제자리 재촬영 대신 ① `MOVED` 벡터 기반 시야 이동 또는 `LOOKOUT` 복귀 재탐색 → ② 미발견 시 `NEED_OPERATOR`.
- **근접 하강 폐루프 (`enable_descent_tracking` 진화)**: 깊이 기반 근접 추적 대신 **RGB 2D 객체 추적·정렬**로 하강 중 XY 보정 슬롯 교체 검토.

---

## 3. 제어 구조 선택: FSM → Behavior Tree (`py_trees`) 전환 기준

| 단계 | 채택 구조 | 근거 |
| :--- | :--- | :--- |
| **Stage A · Stage B** | **경량 FSM (`orchestrator_fsm.py`)** | 상태 5~6개(`WATCHING_IDLE`, `PRE_CHECK`, `EXECUTING`, `VERIFY_POST_TASK`, `RETRY`, `NEED_OPERATOR`)로 선형 흐름이 명확하고 의존성 0으로 빠른 통합·단위 검증 가능. |
| **Stage C 진입 (전환 제안 시점)** | **Behavior Tree (`py_trees`)** | 아래 조건 중 **2개 이상**이 동시에 필요해지는 시점에 BT로 이식:<br>1. `EXECUTING` 도중 타깃 이동·시야 가림·음성 정정에 의한 **실시간 선점(Preemption)** 필요<br>2. 실패 시 **3단계 이상 다단 폴백**(예: RGB 재정렬 → 거리 확보 재관측 → LOOKOUT 재탐색 → 사용자 확인)<br>3. `WATCHING_IDLE` 백그라운드 관찰과 대화/확인 브랜치의 **병렬 평가(`Parallel`)** 필요 |

---

## 4. `RefineGrasp` 예외 처리(향후 실험 검증 과제)

깊이 기반 2-Step(`enable_closed_loop_refine`)은 실기에서 기본 `false`로 유지하며, 추후 근접 보정을 재실험할 때 아래 2가지 가설을 실기/시뮬 테스트로 검증합니다.

1. **`REFINE_IMPLAUSIBLE` 이원화 폴백**:
   - **높이 급증** (예: `+40 mm` 이상): 그리퍼 잔여 물체 또는 손/장애물 가림 가능성이 있으므로 하강 차단 또는 상방 거리 확보 후 재확인.
   - **높이·폭 급감** (예: 깊이 결손으로 `65 → 4 mm` 또는 `65 → 48 mm`): 근거리 스테레오 왜곡 가능성이 높으므로 **초기 Lookout 관측값으로 폴백**하거나 **D435i 최소 유효 거리(`≥ 30~35 cm`) 밖으로 상승 후 재관측**.
2. **`TARGET_LOST` 대응**:
   - `< 28 cm` 하드웨어 깊이 사각지대에서의 제자리 반복 촬영은 효과가 제한적이므로, **RGB 2D 객체 추적·정렬** 또는 **유효 거리 밖 재관측**으로 대체.
