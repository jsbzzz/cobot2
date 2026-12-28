# Known Issues, Technical Debt & Backlog

2026-12-28 실기 검증 및 코드 점검에서 확인된 **미해결 과제·보류된 기술 부채·차기 마일스톤**을 간략히 정리한 문서입니다.  
*(개선 전 기준선 산출물 및 상세 HTML 리포트는 로컬 `runs/reports/index.html` 참조)*

## 1. 최근 해결 완료 (`2026-12-28`)
- **`/cobot2/emergency_stop` 직통 서비스 추가 (`3c9407f`)**: `Trigger` 기반 복구 서비스(`/cobot2/recover_place_down`, `/cobot2/recover_release`)에도 `cancel_event`를 연결해 실행 중인 Action/Service 종류와 무관하게 비상 정지 및 Fail-Hold 유지 가능. 잠재 `recover_release_here()` 오타 및 직통 정지 시 `rcl_action` 상태 전이(`EXECUTING → abort()`) 오류 함께 수정.
- **HMI 반응형 창 크기 및 전체화면 토글 (`a39a5d6`)**: 화면 비율 기반 초기 크기 적용 및 `F11`/`Esc` 토글.
- **외부 카메라(`camera_publisher`) 30 Hz 수정 (`common_ros_ws` `3bfb3e7`)**: udev 심볼릭 링크 `os.path.realpath` 판별 및 `CAP_PROP_BUFFERSIZE=2` 더블 버퍼링으로 `2560×720 MJPG @ 30.00 Hz` 확보.

## 2. 인식 · 파지 알고리즘 보류 과제
| 항목 | 현상 및 원인 | 예정 대응 방향 |
| :--- | :--- | :--- |
| **근접 2-Step(`RefineGrasp`) 깊이 오차** | Pre-grasp(물체 상면 +12 cm)가 D435i 최소 유효 거리(`< 28 cm`)에 근접해 구형 물체에서 `Δyaw = ±75~90°` 및 폭 급감(`65.8 → 48.1 mm`) 발생 (`stage2_20261228_165009`, `164440`, `151423`). | 기본 비활성화 유지. 근접 보정이 필요할 경우 **RGB 기반 2D 객체 추적·정렬**로 대체하거나 최소 유효 거리(`≥ 30~35 cm`) 밖에서만 재측정 + 급변 가드 적용. |
| **구형·고곡률 물체 폭 과소 추정 / `grip_depth` 과다** | 상단 시야에서 적도면이 가려져 폭이 작게 측정되며, 기본 `grip_depth_mm=75 mm`가 사과 높이(`~66 mm`)를 초과해 바닥 직전까지 하강하며 측면/바닥 반력 유발. | 폭 마진 및 물체 높이 기반 깊이 상한 보정, 시뮬레이션/실기 재검증. |
| **`PUSH_SLIDE` 밀기 열림폭 전략** | 물체 크기·형상에 따른 그리퍼 개방폭(비례 vs 고정) 정책 미확정. | 시뮬레이션 테스트 후 파라미터화. |
| **로컬 2-Step OFF 비교 검증** | `stage2_20261228_164440`/`165009`는 모두 `enable_closed_loop_refine=True`로 기록됨. | 필요 시 `2-Step OFF` + Decxin `2560×720` 비교 bag 1회 추가. |

## 3. 제어 노드(`task_executor_node`) 구조적 기술 부채 *(보류 — 기능 구현 우선)*
실제 장애 발생 여부가 미확정인 리팩터링 항목으로, 핵심 기능 구현 이후 필요 시 반영합니다.

| 항목 | 현재 구조 (`코드 좌표`) | 개선 방향 |
| :--- | :--- | :--- |
| **단일 `ReentrantCallbackGroup`** | 모든 Action·Service·Client·Sub·Timer가 단일 `self.cb_group` 공유 (`task_executor_node.py`, `MultiThreadedExecutor(6)`). `_tick_telemetry` 내부 idle 폴백 서비스 지연 시 타이머 재진입 여지 존재. | 역할별 `MutuallyExclusiveCallbackGroup` 4분리 (구독/텔레메트리, 하위 Client 응답, 제어 진입점, 비상정지/확인) + 타이머 내 동기 I/O 제거. |
| **Action 취소 시 이중 `move_stop`** | `_task_cancel_cb`와 `execute_arm_step`이 각각 `arm.stop()`을 호출해 `dsr_controller2`의 `move_stop` 전용 `cb_group_` 및 공유 `Drfl`에 중복 도달 (`executor.py#L424-L425`, `dsr_controller2.cpp#L2387,L2436`). | 취소 처리 경로에서 `move_stop` 1회만 발행하도록 가드 추가. |
| **`enable_closed_loop_refine` 이중 경로** | Dynamic Parameter(`SetParameters`)와 Action Goal 필드(`TaskGoalSpec`) 양쪽에 중복 정의. | 단일 원본(Parameter 또는 Goal)으로 통일. |
| **Future 대기 `time.sleep` 폴링** | `M0609Arm`, `RG2ActionAdapter`, `RefineGrasp`에서 콜백 스레드 내 `while not fut.done(): time.sleep(0.02)` 사용. | `threading.Event` + `add_done_callback` 이벤트 대기로 전환 또는 전용 워커 스레드 분리. |
| **기타 경미 항목** | `_srv_tare_ft` `_busy` 미검사, `TaskEventPublisher`가 `bag_recorder.py`에 동거, HMI `2-Step` 체크박스 라벨 `"ON"` 고정 및 토글 시 로컬 로그 미출력. | 관련 모듈 수정 시 함께 정리. |

## 4. 차기 마일스톤
1. **Closed-Loop Level 1 골격**: `scene_state_node` (`WATCHING_IDLE` 경량 동적 객체 리스트, `MOVING` 게이팅) + `task_orchestrator` (`WATCHING_IDLE → EXECUTING → VERIFY_POST_TASK → RETURN_LOOKOUT`, `GRASP_MISSED` 자동 재시도).
2. **네트워크 부하 실측**: `unicast` vs `multicast` 대역폭·지연 비교.
3. **실기 작업대 설정**: `zones_real.yaml` 4모서리 좌표 티칭 및 `user_handover` 좌표 확정.
4. **Real-to-Sim 캘리브레이션**: `common_ros_ws` `real/m0609/cal/` 기반 SysID 데이터 추가 수집 및 Isaac Sim 피팅.
5. **기존 테스트 정리**: `tests/test_wave1_tasks.py`의 `test_robot_tasks` 구식 임포트 정리.
