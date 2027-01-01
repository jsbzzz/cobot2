# 6-DoF Sub-skill (`DESCEND → GRASP → LIFT`) ACT 파이프라인 마일스톤 정리

- **브랜치 / 기준 커밋**: `feat/isaac-sim` (`8b3516d` 기준, `upstream/main` 대비 보호 경로 `src/ config/ docs/interface_contract.md` 변경 `0`줄)
- **범위**: `cobot2_isaac` 독립 비교 하네스 (`data_gen/`, `eval/`, `training/`, `sim/`, `configs/scenes/`)
- **HTML 상세/요약 뷰**: [`docs/subskill_act_6dof_milestone_report.html`](subskill_act_6dof_milestone_report.html)

---

## 1. 핵심 성과 요약 (실측 진행 추이)

| 평가 라운드 | 변경 핵심 (단일 변수 기준) | 평가 케이스 | `GRASP_SECURED` | `LIFT_SUCCEEDED` | `FORCE_EXCEEDED` | 주요 산출물 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`B-1 v5`** | `ExecuteTask` `20 ep` (`\|j6\|>100°` 30%, `DESCEND>3N` 50%) + `+0.16 rad` 압착 + `ENV: MEAN_STD` | 고정 4 | `3/4 (75.0%)` | `1/4 (25.0%)` | `2/4` | `runs/b1_closed_loop_eval_v5/` |
| **`clean v2 v6`** | 클린 교사 `30 ep` (`LIFT` 꼬리 정돈) + 평가기 구 `tcp_z_start` 버그 상태 | 고정 4 | `3/4 (75.0%)` | `0/4 (0.0%)`* | `1/4` | `runs/clean_v2_closed_loop_eval_v6/` |
| **`clean v2 v6b`** | 평가기 `tcp_z_lift_ref` + `optical_cam_up_z` 분기 수정 (`ce49846`) | 고정 4 | `3/4 (75.0%)` | `1/4 (25.0%)` | `1/4` | `runs/clean_v2_closed_loop_eval_v6b/` |
| **`clean v2 v7`** | `GRASP/LIFT` 단조 제한 압착 수정 (`rg2_cmd` 역방향 재개방 `350 → 0`, `3a94dd5`) | 고정 4 | **`4/4 (100%)`** | `2/4 (50.0%)` | `1/4` | `runs/clean_v2_closed_loop_eval_v7/` |
| **`clean v2 v8`** | 행동 좌표계 `delta_tcp_local` (TCP 로컬 프레임 통일, `4c8bacb`) | 고정 4 | **`4/4 (100%)`** | **`3/4 (75.0%)`** | `1/4` | `runs/clean_v2_closed_loop_eval_v8/` |
| **`v8_diverse`** | 신규 시드 `505`, 전 객체 6종 다양화 (평가기 구 샘플러 사용) | 다양 9 | `7/9 (77.8%)` | `3/9 (33.3%)` | `4/9` | `runs/clean_v2_diverse_eval_v8/` |
| **`v9_unified`** | 평가기 `pick_clean_6dof_plan` 통일 + 동적 `J1` `lookout` + 경량 물체 기준 (`591929f`) | 다양 9 | **`9/9 (100%)`** | **`8/9 (88.9%)`** | **`0/9 (0.0%)`** | `runs/clean_v2_diverse_eval_v9_unified/` |
| **회전 씬 스모크** | `azp45` (`+65.1°`), `azm60` (`-39.9°`, `-67.7°`) 제로샷 (`J1` 정면 학습 모델) | 회전 4 | **`4/4 (100%)`** | `2/4 (50.0%)` | `1/4` | `runs/multiscene_az_smoke/` |
| **`ms45` 기준선 (`low_noise`)** | 3씬(`az0/azp45/azm60`) `45 ep` + 동적 `J1` + `done_flag` (`12k steps`, 평가 `bias 8 mm/4°`) | 3씬 18 | **`18/18 (100%)`** | **`13/18 (72.2%)`** (학습 5종 **`12/15 = 80.0%`**) | `2/18` | `runs/il_baseline_eval_ms45/lownoise_eval_low/` |
| **`ms45` 기준선 (`real_cal`)** | 동일 `45 ep` `real_cal` 노이즈 모델 (`12k steps`, 평가 `bias 15 mm/8°`) | 3씬 18 | **`18/18 (100%)`** | **`13/18 (72.2%)`** (학습 5종 **`12/15 = 80.0%`**) | `2/18` | `runs/il_baseline_eval_ms45/realcal_eval_rc/` |

*\*`v6`의 `EP0 banana`는 실제로 `399.7 mm` 공중 리프트(`25.4 s` 유지)를 수행했으나 `tcp_z_start` 버그로 `MAX_STEPS` 오분류됨.*

- **학습 손실 추이 (`ACT chunk=40`, `bf16`, `RTX 5070`)**:
  - `B-1 v5` (`20 ep`, 혼입 데이터, `10k steps`): `loss = 0.333`, `l1_loss = 0.293`, `kld_loss = 0.004`
  - `clean v2` (`30 ep`, 꼬리 정돈, `10k steps`): `loss = 0.160`, `l1_loss = 0.121`, `kld_loss = 0.004` (`-52% / -59%`)
  - `clean v2 mono` (`30 ep`, 단조 압착, `10k steps`): `loss = 0.155`, `l1_loss = 0.116`, `kld_loss = 0.004`
  - `clean v2 tcp_local` (`30 ep`, TCP 로컬, `10k steps`): `loss = 0.183`, `l1_loss = 0.142`, `kld_loss = 0.004` *(행동 `std` 30× 축소에 따른 정규화 L1 상대 증가)*
  - `act_ms45_lownoise_c40_12k` (`45 ep`, `4,844`프레임, `12k steps`, `39.64 ep`): `loss = 0.139`, `l1_loss = 0.106`, `kld_loss = 0.003`
  - `act_ms45_realcal_c40_12k` (`45 ep`, `4,844`프레임, `12k steps`, `39.64 ep`): `loss = 0.140`, `l1_loss = 0.107`, `kld_loss = 0.003`

---

## 2. 5대 개념 도메인별 조정 분류

### ① 파라미터 수준 조정 (Parameter Tuning)
| 단계 | 조정 내용 | 전 → 후 / 수치 근거 | 커밋 / 산출물 |
| :--- | :--- | :--- | :--- |
| 초기 `6-DoF` | `rg2_max_force` 상향 및 특이점 감쇠 재시도 | `0.65 → 1.0 N·m` (손가락당 `~18.2 N`), `DLS` 감쇠 | `7310d7e` |
| `B-1` 노이즈 | `target_vec7` 오프라인 노이즈 주입 | `bias 12 mm / 6°`, `jitter 1.5 mm / 0.8°`, `dropout 0.0` | `49921b6` |
| `B-1` 학습 | `ACT chunk_size` / `n_action_steps` 확대 | `20 → 40`, `10,000 steps`, `bs=16` | `runs/b1_ab_models/` |
| `B-1` 그리퍼 | `GRASP/LIFT` 시뮬 위치 PD 압착 오프셋 | `+0.00 → +0.16 → +0.18 rad` | `3a94dd5` |
| `clean v2` | 페이즈별 정체 방지 상한(Anti-hang ceiling) 완화 | 단일 `210f → DESCEND 180 / GRASP 60 / LIFT 120` | `d4c1d16` |
| `v9_unified` | 경량 물체 `GRASP_SECURED` 외력 문턱 조정 | `fn >= 2.5 N → fn >= 1.2 N or lift_mm >= 15.0 mm` | `591929f` |

### ② 구조 / 환경 조정 (Architecture / Environment)
| 단계 | 조정 내용 | 효과 / 결과 | 커밋 / 산출물 |
| :--- | :--- | :--- | :--- |
| 기반 분리 | `SingleArticulation` + 외부 FSM + `use_sim_time` 분리 | 리부트 오차 `0.18°`, 2회 연속 9단계 통과 | `sim/run_tabletop_sim.py` |
| 6-DoF 씬 | 2단 서랍장(`Z=0.259 m`) + 동높이 카운터 + 3개 희소 로테이션 세트 | `top/oblique/side` `verify_drawer_sets_v9 4/4` | `7310d7e`, `assistive_room_drawer.yaml` |
| 캘리브레이션 | 기본 프로파일을 12-30 실측값(`real_cal`)으로 3분리 | `arm_delay=170ms`, `ft_std=[0.079,0.049,0.058] N` | `runs/phase_a2_real_cal_verify/` |
| 파이프라인 | `vla_lab` ↔ ROS 2 분리 (루프백 HTTP 추론 서버) | 의존성 충돌 제거, 추론 지연 `~4~6 ms` | `1727b2b`, `eval/act_policy_http_server.py` |
| 안전 래퍼 | `delta_tcp` + 외부 DLS IK / `j5` 특이점 / 스텝·작업공간 클램프 | 런타임 폭주·바닥 충돌 차단 | `data_gen/delta_tcp_safety.py` |
| 클린 교사 | `src/` 무수정 독립 `clean_6dof_teacher.py` (스윕 간섭 + closed-loop 서보) | `descF 0.39~0.92 N`, `descD <= 0.10 mm` | `bfdd163`, `d4c1d16` |
| 좌표계 정합 | **`delta_tcp_local`** (TCP 로컬 행동, `target_vec7`과 입출력 일치) | `dX std 1.204→0.040`(`30×`), `cracker_box` OOD 성공, `J1 128°` 일반화 | `4c8bacb`, `action_frame_before_after.png` |
| 평가기 통일 | 평가기를 `pick_clean_6dof_plan`으로 통일 + 동적 `q_lookout[0]=atan2(y,x)` | `v8_diverse 3/9 → v9_unified 8/9 (88.9%)`, `FORCE_EXCEEDED 0/9` | `591929f` |
| 멀티 씬 | `base_link` 기준 회전 멀티 씬 3종 생성 (`+45°`, `-60°`, `+120°`) | `switch_panel`·서랍·카메라 회전 검증, `mustard_bottle` `+65°/-40°` 성공 | `591929f`, `generate_rotated_scenes.py` |

### ③ 지표 / 상태 조정 (Metrics / State / Triage)
| 단계 | 조정 내용 | 근거 / 결과 | 커밋 / 산출물 |
| :--- | :--- | :--- | :--- |
| 품질 필터 | `attempts.jsonl` 원장 교차 필터 + 지속 외력(`0.25s @ 35N`) 컷 | 불량/미이송 `mcaps` 제거 | `49921b6` |
| 조건 표현 | GT 객체 중심(`legacy10`) → 실기 연산 가능 `target_vec7` | `dp_xyz_tcp + app_dir_tcp + est_width` | `49921b6`, `data_gen/target_vec.py` |
| 3단계 판정 | 단일 `lift>=40mm` → `CONTACT_ONLY` / `GRASP_SECURED` / `LIFT_SUCCEEDED` | 느슨한 감싸기와 실제 압착·리프트 엄격 분리 | `39efb18` |
| 정방향 지표 | `|j4|<=125°` / `|j6|<=95°` 폐기 → 실측 핸드아이 **`optical_cam_up_z`** | 측면/경사 `tilt>=25°` 전원 `cam_up_z=+0.629~+0.985` | `d4c1d16`, `ce49846` |
| 3단 분류 | 이진 폐기 → `accepted` / `review_candidates` / `rejected` | 경계 케이스 `.npz`·GIF 보존, `tcp_z_pre` 버그 조기 포착 | `d4c1d16` |
| `LIFT` 꼬리 | `review 22`건 정지 호버 꼬리 제거 (`last_moving + 2틱`) | `5,013 → 3,229`프레임 (`1,784` 정지 프레임 제거) | `runs/clean_v2_datasets/` |
| 3D 관측 로그 | `traj.csv` 15컬럼 → **26컬럼** (`tcp_xyz`, `target_xyz`, `act_dxyz`, `j1_deg`) | PNG 1장 추측 배제, 전 틱 3D 수치 진단 | `591929f` |

### ④ 진행 방식 / 방향 조정 (Methodology / Strategy)
| 단계 | 결정 / 전환 내용 | 기각된 대안과 이유 |
| :--- | :--- | :--- |
| 계층형 분할 | 3~8초 원자 서브스킬(`DESCEND→GRASP→LIFT`) 우선 학습 | Long-Horizon E2E (신용 할당 붕괴·수령 대기 비결정성) |
| 외력 제외 | 1차 비접촉/일반 파지 IL에서 F/T 입력 제외 (`cobot2_control` 안전 담당) | M0609 토크 F/T 히스테리시스(`2~3 N`) 노이즈 유입 방지 |
| VLM 분리 | 비공식 초안의 `D-1` VLM 선행 의존 해제, 알고리즘 데이터 기반 단위 동작 우선 | `upstream/main` 미구현 의존 차단 |
| 비품질 제거 | 객체명 하드코딩(`banana`/`pudding_box`), `align_cam` 가점, `±55°` 임의 컷 배제 | `major_axis_span_m` 일반화, 균일 샘플링, 물리/IK/충돌 게이트 |
| 오프라인 A/B | 1회 수집 후 오프라인 재인코딩(`no_vec`/`bias`/`mono`/`tcp_local`) | 반복 수집 비용 절감 + 정확한 1변수 인과 비교 |
| 진단 규율 | 실패 원인 판단 전 `traj.csv` 전수 + 핵심 시점 프레임 추출 필수 | `start.png` 1장 기반 오진 방지 |
| **기준선 우선** | **현재 알고리즘 기반 학습(`IL`)을 먼저 완결해 기준선으로 확정** | 이후 `Residual RL`·`Contact-GraspNet` 비교 근거 확보 |

### ⑤ 버그 수정 (Bug Fix)
| 커밋 / 단계 | 증상 | 근본 원인 | 수정 및 검증 |
| :--- | :--- | :--- | :--- |
| `ca306ff` | 리셋 후 이전 목표점으로 튐 | `hold_q_cmd` 미초기화 | `reset_done` 시 초기화 |
| `52d510f` | 평가 `EP 1..8`이 `44.5~61.9°` 시작 | DDS 잔여 명령이 리셋 직후 덮어씀 | 리셋 후 드레인 (`startErr=0.0°`) |
| `663ef29` | 타임아웃 후 연속 `GOAL_REJECTED` | `105s` 타임아웃 시 액션 취소 누락 | `cancel_goal_async()` 추가 |
| `d0f60a6` | `target_vec7` 출력 반응 `0.002 mm` | `lerobot 0.6.2` `ACTConfig`가 `ENV` 정규화 누락 | `"ENV":"MEAN_STD"` 기본 반영 (`641~699×` 복원) |
| `39efb18` | `EP1` 손목 `180°` 반전(`j6=-185.4°`) | RG2 대칭 IK 분기 오선택 | `|Δj6|` 최소 분기 + `q_cmd` 서보 기준 |
| `d4c1d16` | `review 22`건 전원 `LIFT_CEILING=120f` | `collect_clean_subskill.py` `tcp_z_pre` 기준점 오류 | `tcp_z_lift_start` 수정 (`err 40.9~133.5 → 0.2~11.9 mm`) |
| `ce49846` | `v6 EP0 banana` `399.7 mm` 오분류 | `eval_subskill_delta_tcp.py` 동일 `tcp_z_start` 오류 | `tcp_z_lift_ref` + `optical_cam_up_z` 반영 (`111s` 종료) |
| `3a94dd5` | 학습 `30/30`건 `LIFT` 시작 직후 재개방 | `collect_clean_subskill.py#L493` `max(rg2_cmd_cur, ...)` 누락 | 단조 제한 압착 (`350 → 0`회, `v7 EP2` 해결) |
| `4c8bacb` | `v7 EP3 mug`(`26.4°`) 월드 `-Z` 낙하 | `delta_tcp`가 TCP 로컬이 아닌 `base_link` 변위 | `delta_tcp_local` 구현 (`v8 3/4`, OOD `cracker_box` 성공) |
| `591929f` | `azp45`/`azm60` 스위치·수식 오류 | `world_builder.py` `math` 임포트·`switch_panel` `yaw` 누락 | 반영 및 양방향 스모크 검증 |

---

## 3. 단계별 핵심 산출물 위치 (`runs/`, Git 미추적)
- `runs/b1_ab_datasets/` · `runs/b1_closed_loop_eval_v5/` — `B-1` 데이터셋 및 `v5` 평가(`1/4`)
- `runs/clean_teacher_v2_balanced/` — `accepted 8` + `review_candidates 22`, `attempts.jsonl`, `manifest.json`
- `runs/clean_v2_datasets/rg2_mono_before_after.png` — 단조 압착 수정 전/후 (`350 → 0`회)
- `runs/clean_v2_datasets/action_frame_before_after.png` — `base_link` vs `tcp_local` `DESCEND` 분포
- `runs/clean_v2_models/` — `act_clean_v2_c40_10k`, `act_clean_v2_mono_c40_10k`, `act_clean_v2_tcplocal_c40_10k`
- `runs/clean_v2_closed_loop_eval_{v6,v6b,v7,v8}/` — 1변수 A/B 평가 GIF·PNG·`traj.csv`·`summary.json`
- `runs/clean_v2_diverse_eval_{v8,v9_unified}/` — 9케이스 다양화 평가(`3/9 → 8/9`)
- `runs/multiscene_az_smoke/{azp45,azm60}/` — 회전 멀티 씬 제로샷 스모크
- `runs/il_baseline_multiscene/` — 3씬 균형 수집 `45 ep`(`4,844`프레임, `GRASP/LIFT` 역행 `0`회), `j1_coverage_before_after.png` (`J1 p10~p90 = -63.5°~+67.9°`)
- `runs/il_baseline_models/` — `act_ms45_lownoise_c40_12k`, `act_ms45_realcal_c40_12k` (`12,000 steps`)
- `runs/il_baseline_eval_ms45/` — 최종 36에피소드 멀티 씬 벤치마크 (`seed=909`, `lownoise_eval_low` · `realcal_eval_rc` 모두 `13/18`, 학습 5종 `12/15 = 80.0%`, `GRASP_SECURED 18/18 = 100%`)

---

## 4. 최종 `ms45` 알고리즘 기반 IL 기준선 확정 결과 & 후속 트랙

### 4.1 수집 · 커버리지 요약 (`8b3516d`, `runs/il_baseline_multiscene/`)
- **씬별 수율**: `az0` `15/23` (`REVIEW 1`, `REJECT 7`), `azp45` `15/19` (`REVIEW 0`, `REJECT 4`), `azm60` `15/22` (`REVIEW 1`, `REJECT 6`) → **합계 `45 ep` (`4,844`프레임, `GRASP/LIFT` 역행 `0`회)**.
- **`J1` 분포 확장**: `p10~p90 = -13.3°~+18.1°` (`31.4°`) → **`-63.5°~+67.9°` (`131.4°`, `4.2×` 확대)**, 전체 `[-103.5°, +94.5°]`.
- **객체 분포**: `tomato_soup_can 14`, `pudding_box 9`, `mustard_bottle 8`, `mug 8`, `banana 6`, **`cracker_box 0`** *(8회 시도 전부 `DESCEND_PUSH 3.5~10.5 mm`로 탈락)*.
- **`azp120` 후방 씬 차단 원인 확정**: `0/28 ACCEPTED` (`REVIEW 20`, `REJECT 8`). `rev_0000.npz` 기준 목표가 `X=-0.491 m`이나 **`data_gen/delta_tcp_safety.py:43`의 `workspace_min_m = (0.12, -0.65, 0.031)`**가 후방 TCP를 `X=+0.120 m`에 고정 클램프함.

### 4.2 36-에피소드 멀티 씬 벤치마크 (`seed=909`, `J1 = [-100.7°, +88.5°]`)
- **`low_noise` (`bias 8 mm / 4°`)** vs **`real_cal` (`bias 15 mm / 8°`)**: 두 조건 모두 **`GRASP_SECURED 18/18 (100%)`**, **`LIFT_SUCCEEDED 13/18 (72.2%)`**, **학습 5종 `12/15 (80.0%)`**, `FORCE_EXCEEDED 2/18` — **노이즈 상향에 따른 정확도 저하 `0`건**.
- **씬별 / 객체별 (`low_noise` · `real_cal` 동일)**:
  - 씬: `az0 4/6 (F=2)`, `azp45 4/6 (F=0)`, `azm60 5/6 (F=0)`
  - 객체: `banana 3/3`, `mustard_bottle 3/3`, `tomato_soup_can 3/3`, `mug 2/3`, `pudding_box 1/3`, `cracker_box (OOD) 1/3`
- **미통과 5건 원인 요약**:
  - `az0/ep1_mug` (`FORCE_EXCEEDED`, `peak_lift 51.3/49.2 mm`, `peakF 67.8/123.2 N`), `az0/ep5_pudding_box` (`FORCE_EXCEEDED`, `peak_lift 66.2/64.0 mm`, `peakF 60.6/56.9 N` — `70 mm` 직전)
  - `azp45/ep5_pudding_box` (`MAX_STEPS`, `102.6/105.6 mm` 상승 후 직립 낙하, `end 2.5/0.3 mm`)
  - `azp45/ep3_cracker_box` (OOD, `MAX_STEPS`, `low_noise 278.5 mm` / `real_cal 66.3 mm` 후 낙하), `azm60/ep3_cracker_box` (OOD, `MAX_STEPS`, `0.7/0.3 mm`)

### 4.3 다음 비교 트랙
1. **후방 작업공간 & 데이터 보강**: `delta_tcp_safety.py` 방사형 클램프(`r ∈ [0.12, 0.78] m`) 전환으로 `azp120` 해금, `cracker_box` 수율 확보 및 `done_flag` 보조 헤드 실험.
2. **`Residual RL` 비교**: `act_ms45_realcal_c40_12k` (`13/18`, `100% GRASP_SECURED`)를 기준 정책으로 고정하고 잔차 행동 학습으로 미통과 5건(`pudding_box`·`mug`·OOD) 돌파 여부 측정.
3. **`Contact-GraspNet` 비교**: 강체 6-DoF 파지점 생성기 교체 시 `cracker_box` 및 비정형 자세 성공률 비교.
