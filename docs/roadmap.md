# `cobot2_isaac` 구현 로드맵 (Roadmap v3)

`upstream/main` (`d304d4e` — `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_orchestrator`, `cobot2_hmi`, `cobot2_sim`, `universal_seg_tools`)와 **1:1 정합**을 유지하면서, Isaac Sim 5.1.0을 **① 실기 동일 계약 검증장(Digital Twin) → ② Phase 2/3 6-DoF/Active Grasp 테스트베드 → ③ 서브스킬 IL / 접촉 Residual RL 학습 공장**으로 활용하는 로드맵입니다.

- 전체 시스템 계약: [`interface_contract.md`](interface_contract.md)
- Isaac Sim 하위 계약 및 갭: [`isaac_interface_contract.md`](isaac_interface_contract.md)
- DL/RL 전환 실행 계획(단일 기준선): [`dl_rl_execution_plan.md`](dl_rl_execution_plan.md)
- 단위 동작 데이터셋·모델 A/B 후보 비교표(미확정 초안): [`dataset_and_model_ab_options.md`](dataset_and_model_ab_options.md)

---

## 현재 기준선 (`2026-12-31`, `upstream/main` `d304d4e` 기준)

### 완료된 기반
- **`upstream/main` 동기화 및 `src/` 무손상**: `src/`, `config/`, `docs/interface_contract.md`는 `upstream/main`(`d304d4e`)과 동일.
  - 포함 완료 기능: `SegmentAtPixel.action`(`16UC1` 2PC SAM 2 RTT `0.18 s`), `voice_gateway_node`(마이크/VAD/Whisper STT), `task_orchestrator_node`(Stage A FSM), Phase 1 공통 인프라(`query_point_3d`, 국소 `support_z`, 해제 폭 제한, `/motion/ikin` 사전 검사).
- **Isaac Sim 5.1.0 드롭인 연동 & 실기 SysID 프로파일**:
  - `sim/isaac_dsr_controller_node.py` (`10`개 `dsr_msgs2` 서비스 + `4`개 `/rt_topic/*` 50 Hz; *단, `motion/ikin` 미구현*)
  - `gz_rg2_bridge_node`·`gz_ft_and_button_bridge` 무수정 재사용, `assistive_room_drawer.yaml` 2단 서랍/YCB PBR 씬 + 교차 토픽 리셋 드레인 수정(`37cb170`)
  - 2026-12-30 실기 SysID/Hand-Eye/RG2 속도 프로파일(`configs/robot/m0609_rg2_d435i_real.yaml`, `sim/sim_calibration.py`)
- **DL 파이프라인 파일럿 아카이브**:
  - `drawer_6dof_pilot_v1`(`13 ep`) · `drawer_mt_act_v2`(`36 ep`, `ACT 14k steps`)로 수집→감사→LeRobot v3→학습→폐루프 평가 관통 확인 후 **파이프라인 검증용으로 마감**([`act_multitask_round2_plan_and_report.md`](act_multitask_round2_plan_and_report.md)).

### 확인된 실제 구현 현황 (Phase 2 / Phase 3)
> **중복 방지**: ThinkBook `feat/robot-tasks` (`bc643dd..f745d28`, **`upstream/main` 미푸시**)에서 **Phase 2 (Step 2-A/2-B/2-C) 구현 및 Gazebo 실기 검증이 진행 중**입니다. `src/` 재구현 없이 `upstream/main` 푸시 후 머지합니다.

| 항목 | 현재 상태 | 비고 |
| :--- | :--- | :--- |
| **Phase 2: 다중 후보 6-DoF 충돌/IK 필터** | **ThinkBook `feat/robot-tasks` 구현 완료 (`bc643dd..f745d28`)** | `grasp_6dof_selector.py`(7-링크 STL 충돌, `needs_nbv`), `surface_normal.py`, `solve_ik_deg` 벽면 `PRESS` 포함. `cobot2_isaac` 로컬 `src/`에는 아직 미반영 |
| **Isaac Sim `motion/ikin` · RG2 램프 · `contactOffset` · `j5` 완화** | **`Phase A-1` 반영 진행** | `0%` 겹침 (ThinkBook `src/` 미수정) — 머지 시 `solve_ik_deg()`/`check_pose_reachable()` 즉시 동작 |
| **Phase 3: `Viewpoint-Aligned Active Grasp` / NBV BT** | **설계 확정 (`needs_nbv` 훅만 존재)** | `docs/phase2_6dof_and_nbv_design.md` 기준 구현 대기 |
| **`COMPLIANCE` / `SERVO_STREAM`** | **열거형 예약만 존재** (`task_types.py#L61-L62`) | `m0609_arm.py` 및 가상 컨트롤러 실제 어댑터 미구현 |
| **`mcap_to_lerobot` + 압축 녹화** | **완료 (`data_gen/mcap_sync.py`, `mcap_to_npz.py`, `convert_to_lerobot.py`, `mcap_compress.py`, `record_episode_mcap.py`)** | Raw(`BagRecorder`)·압축(`JPEG q90 + 16UC1 + zstd_fast`, `160.9 → 1.54 MiB/s`, `104×` 절감) MCAP 자동 감지 변환, `--include-force`/`--phases` 슬라이스, `HANDOVER` `SUCCEEDED`·`PRESS` `FORCE_EXCEEDED` 자동 드롭 검증 완료 |

---

## 단계별 로드맵 (Phase A → Phase D)

### Phase A. Isaac Sim 물리 충실도 & 계약 정렬 *(최우선)*
- [x] `sim/run_tabletop_sim.py`: RG2 실측 속도(`42 / 37.2 mm/s`) 램프, `contactOffset=0.002 m / restOffset=0.0 m` 적용 (`runs/phase_a1_verify/` 확인)
- [x] `sim/isaac_dsr_controller_node.py`: `j5 ≈ 0°` 특이점 최소 변위 선택 + **`motion/ikin` (`Ikin`) 서비스 구현** (`runs/phase_a1_verify/` 확인)
- [x] `launch/cobot2_isaac.launch.py`: `sim_profile:=real_cal` 기본(`tcp_z_mm=210.43`), `enable_closed_loop_refine:=false`, `remote_seg_fallback_local:=false`, `BagRecorder` MCAP 연결 및 `banana` `PLACE_AT` 풀스택 `SUCCEEDED` (`runs/phase_a2_e2e_v3/`, 배치 오차 `1.9 mm`)
- [x] `baseline_before_6dof` 4개 대표 상황 상시 회귀/OOD 평가 씬 및 하네스 구축 (`configs/scenes/baseline_before_6dof.yaml`, `eval/verify_baseline_before_6dof.py`, `runs/baseline_before_6dof_isaac/`: 오렌지 폭 `66.1 mm` vs 실기 `67.1 mm` `-1.0 mm` 정합, 마커 `H=15.4 mm`, 해머/드라이버 분리 `W=25.9 mm`, 원거리 바나나 `r=639.9 mm` `lookout` 시야 밖 검출)

### Phase B. 원본 `cobot2` Phase 2 · Phase 3 · `MoveIt 2` 검토 머지 및 검증
- [ ] Phase 2: ThinkBook `feat/robot-tasks` 6-DoF 샘플링 + 7-link RG2 지지면 충돌 필터 + `/motion/ikin` + 벽면 `PRESS` 머지·검증 *(알고리즘 Teacher 고도화; `MoveIt 2` 연동 검토 결과 포함)*
- [ ] Phase 3: `Viewpoint-Aligned Active Grasp` (`Coarse → Look-at → Fine → TOOL Z`) 구현·검증
- [ ] `docs/experiments/baseline_before_6dof/report.md` 동일 지표로 Before/After 비교 후 `src/` 정식 PR 준비

### Phase C. 제어 확장 슬롯 & 단일 데이터 파이프라인
- [ ] `cobot2_control/m0609_arm.py`에 `ControllerType.COMPLIANCE` / `SERVO_STREAM` 구현
- [x] `BagRecorder(profile="train" | "debug")` Raw MCAP → 인과 동기화 `.npz` → LeRobot 0.6.2 단일 변환기 (`data_gen/mcap_sync.py`, `data_gen/mcap_to_npz.py`, `data_gen/convert_to_lerobot.py --include-force`, `tests/test_mcap_to_lerobot.py`, 검증 산출물 `runs/phase_c_mcap_verify/`)
- [x] 엄격 성공 필터·방향 일치·`(action, target, style)` 버킷 쿼터 순수 모듈 및 `mcap_to_npz.py` 연동 (`data_gen/episode_quality.py`, `tests/test_episode_quality.py`, Round 2 감사 `36/47 → 20/47` 결함 `16`건 차단 `runs/phase_c3_quality_verify/`)
- [ ] `ObjectAffordanceResolver` 분리 (ThinkBook `upstream/main` 머지 이후 `src/` 반영)

### Phase D. 단위 동작 DL/RL 학습 및 신규 동작 확장 *(VLM은 선택적 후속)*
- [ ] 단위 동작 IL (`ACT`/`Diffusion Policy`/`DP3`): `파지`(`DESCEND,GRASP,LIFT`), `HANDOVER`, `PRESS`, 필요 시 `TRANSPORT` → `SERVO_STREAM`
- [ ] 복잡·접촉·신규 확장 동작 (`과자봉지`, `수건`, `SLIDE_TO_EDGE_PICK`, `PULL_ARTICULATED`, `INSERT_DOCK`) Residual RL + `HIL-SERL` → `COMPLIANCE`
- [ ] *(선택적 후속 — 비공식 초안 `45915a7`)* Zero-shot VLM(`MOKA`/`ReKep`) 어포던스 & `PEEK_AROUND`/`CLEAR_BLOCKER`
