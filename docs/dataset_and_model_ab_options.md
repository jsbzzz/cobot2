# 단위 동작 데이터셋 · 모델 선정 · 학습 A/B 후보안 (미확정 초안)

> **문서 성격**: ThinkBook `feat/robot-tasks`의 6-DoF · `MoveIt 2` 작업이 `upstream/main`에 반영된 직후, 첫 단위 동작 학습 파일럿의 스펙을 결정하기 위한 **후보군 비교표**입니다. `[추천]` 표시는 실기 `cobot2`(`M0609 + RG2 + 손목 D435i 단독`, `RTX 5070 12 GiB`) 주행 기준 우선 후보이며, `[재검토]` 항목은 ThinkBook 머지 및 실프레임 확인 후 최종 확정합니다.

## 0. 검증 환경 사양 및 기존 파일럿 기준선
- **하드웨어 / 런타임**: `NVIDIA GeForce RTX 5070` (`12,227 MiB VRAM`), `~/venvs/vla_lab` (`lerobot 0.6.2`, `torch 2.11.0+cu130`), ROS 2 Jazzy + Isaac Sim 5.1.0 (`real_cal`)
- **준비 완료 파이프라인**: `data_gen/record_episode_mcap.py` (`10 Hz` JPEG q90 + 선택적 `16UC1` depth + `zstd_fast`, `1.54 MiB/s`) → `data_gen/mcap_to_npz.py` (`--phases`, `--strict-quality`, `--max-per-bucket`) → `data_gen/convert_to_lerobot.py` (`--include-force`)
- **Round 2 `ACT` 기준선 수치** (`drawer_mt_act_v2`, `36 ep` 통째 `pick→transport→place`, `52 M`, `bf16`, `chunk=20`):
  - 학습: `14,000 steps` / `11m 45s` (`loss 6.500 → 0.086`)
  - 추론: `12.48 ms`/호출
  - 결함 근거: `observation.environment_state[10]` 반응폭 `Δzero ≤ 0.0030 rad` (사실상 무시), `scene_set` 시각 특징 단축 학습, 폐루프 `0/9`
- **상시 회귀/OOD 평가 씬**: `configs/scenes/baseline_before_6dof.yaml` (`eval/verify_baseline_before_6dof.py`)

---

## 1. 축 1 — 단위 동작 분할 (`mcap_to_npz.py --phases`)

| 후보 | 포함 구간 | 예상 길이 (`10 Hz`) | 근거 / 장점 | 한계 / 주의 |
| :--- | :--- | :--- | :--- | :--- |
| **A-1. 파지 원자 단위 우선** *(기본 `[추천]` · 경계 `[재검토]`)* | `DESCEND,GRASP,LIFT` *(또는 `APPROACH` 후반부 포함 검토)* | `~120~180 frames` | 변이(물체·각도·자세)가 가장 핵심인 구간에 모델 용량 집중, 짧은 지평으로 수렴 빠름 | `pre_grasp` 시점 손목 시야/가림 확인 후 `APPROACH` 후반 포함 여부 결정 필요 |
| **A-2. 다중 단위 데이터셋 분리** *(`[추천]` 확장 구조)* | ① `DESCEND,GRASP,LIFT` ② `TRANSPORT` ③ `DELIVER,RELEASE` ④ `PRESS` | 각 `60~180 frames` | 단위 동작별 독립 평가·교체 가능, `MoveIt 2` 이동 궤적을 별도 비교 가능, 외력 유무 분리 용이 | 데이터셋·체크포인트 관리 수 증가 |
| **A-3. 서브태스크 통째(`HANDOVER` 등)** | `APPROACH..RELEASE` | `~350~480 frames` | 전환부(진입→파지→들기) 연결성 자연스러움, A-1 대비 비교 기준선으로 유용 | Round 2에서 확인된 긴 구간 모드 평균화·목적지 단축 학습 재발 위험 |

---

## 2. 축 2 — 데이터셋 규모 · 다양성 · 분할

| 규모 후보 | 버킷당 목표 (`action × object × style`) | 총 에피소드 (예: 6버킷 기준) | 용도 및 근거 | 한계 |
| :--- | :--- | :--- | :--- | :--- |
| **B-1. 스모크 파일럿** *(`[추천]` 1단계 관문)* | `5 ~ 10 ep` | `30 ~ 60 ep` | 단위 구간 파이프라인·조건 입력 민감도(`Δzero`/`Δflip`) 빠른 확인 | 일반화·성공률 통계 신뢰도 낮음 |
| **B-2. 초기 본 학습** *(`[추천]` 2단계 A/B)* | `15 ~ 25 ep` | `90 ~ 150 ep` | 단일 정책 A/B 비교(`ACT` vs `Diffusion` vs `SmolVLA`)가 의미 있게 갈리는 최소 구간 | 조명·배경 변화 및 미등록 물체 취약 가능 |
| **B-3. 강건화/전이용** *(+ 실기 `20~30 ep` 파인튜닝 `[추천]`)* | `30 ~ 50 ep` | `180 ~ 300+ ep` | 다중 씬·조명·마찰·지연 DR(`real_cal` 범위) + 실기 소량 파인튜닝 기반 | 수집 시간·씬 다양화 설계 비용 증가 |

**규모 무관 공통 원칙(Round 2 검증 교훈)**:
- `(action, object, scene_set)` 디커플링 — 특정 물체/태스크가 특정 배경에만 묶이지 않도록 배치 회전
- `BucketQuotaTracker` 균형 쿼터 유지 (`mustard_bottle=2` vs `banana=5`류 편중 방지)
- 평가셋 분리: **동일 분포 홀드아웃** + **`baseline_before_6dof.yaml` OOD 평가** 병행

---

## 3. 축 3 — 관측 입력 · 해상도 · 조건 표현

### 3.1 시각 입력
| 선택지 | 대역폭 / VRAM 영향 | 장점 | 단점 / Sim-to-Real 고려 |
| :--- | :--- | :--- | :--- |
| **`wrist` 단독** *(`[추천]`)* | 낮음 (`RGB-only ~1.16 MiB/s`) | 실기 구성(손목 D435i 단독)과 1:1 일치, 단위 동작은 이미 시야 내 대상이므로 충분 | `OUT_OF_LOOKOUT_FOV`처럼 시야 밖 대상 관측 불가(접근 전 시점 이동 필요) |
| **`wrist + overview/top`** | 약 `2×` | 시뮬 디버그·초기 전역 위치 파악 유리 *(실기 외장 `Decxin` 추가 시 반드시 강체 고정 마운트 필요)* | 비고정/핸드헬드 카메라는 학습 입력으로 사용 불가; 실기 고정 위치 미확정 |
| **`320×240` `[추천]` vs `640×360`** | `640×360`은 픽셀 수 `3×` | `320×240`은 고속 학습; 정밀 실패 시에만 `640×360` 상향 | `12 GiB` VRAM에서 `640×360` + 큰 배치/`SmolVLA` 조합 시 OOM 주의 |
| **Depth (`16UC1` `[mm]`)** *(1차 RGB-only `[추천]`)* | `+~0.38 MiB/s` (`zstd` 후) | 3D 거리·단차 모호성 완화 | 실기 D435i `near=0.28 m` 결측 구간이 파지 직전과 중첩됨 |

### 3.2 외력 (`observation.force`, 3D N)
- **모델 입력 제외** *(1차 IL 전체 `[추천]`)*: `StopFlags` 비상 정지·`Fail-Hold`·`HANDOVER` 잡아당김 감지(`|ΔF| ≥ 4 N`)는 `cobot2_control`이 별도 수행하므로, 모델 입력에서 외력을 제외해도 안전성이 유지되며 M0609 토크 F/T 히스테리시스(`2~3 N`) 노이즈를 차단할 수 있음
- **포함 (`--include-force`)** *(연속 접촉 Residual RL 전용)*: `PULL_ARTICULATED`(서랍)·`INSERT_DOCK`(삽입)·`SLIDE_TO_EDGE_PICK` 등 시각적으로 반력이 보이지 않는 접촉 조작에서만 사용

### 3.3 목표·태스크 조건 입력 (Round 2 `env_state` 무시 대응)
| 후보 | 작동 방식 | 장점 | 한계 |
| :--- | :--- | :--- | :--- |
| **C-1. `env_state` 정규화 + 드롭아웃/FiLM** | 수치 벡터를 표준화하고 시각 단축 학습을 줄여 조건 반영 강제 | `ACT`/`Diffusion`과 바로 호환, 경량 | Round 2에서 수치 무시 확인됨 — 단독 사용 비추천 |
| **C-2. 시각 프롬프팅(타깃 픽셀/마스크 오버레이)** *(`[추천]`)* | 손목 RGB에 클릭 점/윤곽을 직접 그려 단일 모달로 전달 | `ACT`/`Diffusion`이 시각 채널로 강하게 조건을 읽음 | 추론 시 클릭/마스크 파이프라인과 항상 결합 필요 |
| **C-3. 자연어 조건화 (`SmolVLA` / `pi0`)** *(`[추천]` 비교)* | `task` 문자열 토큰을 사전학습 VLM 백본에 입력 | 미지 표현·멀티태스크 확장성 우수 | VRAM·추론 지연·학습률 민감도 검증 필요 |

---

## 4. 축 4 — 행동 표현 및 제어 주파수

| 축 | 후보 A | 후보 B | 후보 C |
| :--- | :--- | :--- | :--- |
| **행동 공간** | **절대 관절 `q1..6 + rg2`** *(비교 기준선: 특이점 안전, 단 시뮬↔실기 높이/Hand-Eye 오차에 민감)* | **관절 변화량 `Δq + rg2`** *(경량 대안: IK 불필요, 드리프트/과적합 완화)* | **작업 공간 `ΔTCP 6D + rg2`** *(`[추천]` 주력: 손목 시야 상대 일반화 최강, 외부 `SERVO_STREAM` DLS IK/`j5` 특이점 보정 래퍼와 결합)* |
| **제어 주파수** | **`10 Hz`** *(`[추천]` 1차 기본: `chunk=20 → 2.0 s` 예측, `170 ms` 지연과 안정 정합)* | **`20 Hz`** (빠른 접촉·RL 구간에서 추후 검토, 프레임 수 `2×`) | — |

---

## 5. 축 5 — 모델 후보군 (`~/venvs/vla_lab` `lerobot 0.6.2` 설치 확인 기준)

| 모델 | `lerobot 0.6.2` 내장 | 장점 / 적합한 단위 동작 | 단점 / `12 GiB VRAM` 제약 |
| :--- | :---: | :--- | :--- |
| **`ACT`** *(`[추천]` 기준선)* | **내장 (`act`)** | 소수 데모 수렴 빠름, RTX 5070 실측 검증 완료(`11m45s`, `12.5 ms`) → **필수 기준선(Baseline)** | 단일 가우시안/CVAE 특성상 다봉성(좌/우 우회, 다중 파지각)에서 모드 평균화 취약, Round 2에서 `env_state` 무시 관찰 |
| **`Diffusion Policy`** *(`[추천]` 비교 2)* | **내장 (`diffusion`)** | 행동 분포 **다봉성** 표현 우수, `6-DoF` 복수 접근각·비정형 파지에 강점 | DDIM 스텝 수에 따른 추론 지연(`ACT` 대비 느림), 하이퍼파라미터·학습 시간 증가 |
| **`VQ-BeT`** | **내장 (`vqbet`)** | 이산 코드북으로 다봉성 처리 + 빠른 추론 | 코드북 학습 불안정 가능, 로봇 6-DoF 파지 사례 검증 적음 |
| **`SmolVLA`** *(`[추천]` 비교 3)* | **내장 (`smolvla`)** | 경량 VLA + **언어 조건화**·사전학습 시각 백본 → 멀티태스크/객체 일반화 유리 | `12 GiB` VRAM에서 `batch_size`/해상도 튜닝 필요, `real_cal` 추론 지연 실측 필요 |
| **`Pi0` / `Pi0.5`** | **내장 (`pi0`, `pi05`)** | 대규모 사전학습 기반 범용성 최상 | `12 GiB` VRAM으로 풀 파인튜닝 불가(양자화/LoRA 또는 상위 GPU 서버 필요) |
| **`DP3`** | *미내장 (외부)* | 3D 포인트클라우드 입력으로 카메라 시점/배경 변화 강건 | 별도 설치·변환기 필요, 실기 D435i 깊이 결측·노이즈 민감 |
| **`Residual RL` + `HIL-SERL`** | *별도 RL 루프* | `서랍 열기`·`삽입`·`가장자리 슬라이드` 등 **접촉 반력·끼임** 보정 | `ControllerType.COMPLIANCE` 슬롯 선구현 + 보상/지속(`dwell`) 설계 필요 |

---

## 6. 공정 A/B 실험 설계 및 채택 판정 기준

동일한 데이터셋·고정 시드(`seed=42`)·동일 평가 씬에서 아래 4개 지표를 함께 기록해 비교합니다.

1. **폐루프 성공률**: In-distribution 홀드아웃 + `baseline_before_6dof.yaml` OOD (`N ≥ 10~20`/케이스)
2. **조건 민감도 (`env_state` / 언어 무시 방지 진단)**:
   - 타깃/목적지/태스크 조건 반전 시 행동 변화량(`Δzero`, `Δflip`)이 유의미하게 출력되는지 확인
3. **물리 안전·품질 지표**:
   - `peak_force_n`, `sustained_exceed_duration_s`, 인접 물체 변위(`collateral_disp`), 배치 `XY/Z` 오차, `HANDOVER` 해제 직전 3D 오차
4. **실시간성 / 자원**:
   - 추론 지연(`p50`/`p95 ms`, `10 Hz`는 `< 50 ms`, `20 Hz`는 `< 25 ms`), 학습 시간, 피크 VRAM (`≤ 11 GiB`)

---

## 7. ThinkBook 머지 후 확정할 결정 체크리스트

- [ ] **축 1**: 첫 파일럿 구간 최종 경계 확정 (`A-1`/`A-2` 파지 단독 `[추천]` — **`DESCEND,GRASP,LIFT` vs `APPROACH` 후반 포함 `[재검토]`**)
- [ ] **축 2**: 초기 목표 규모 (`B-1` `30~60 ep` 관문 → `B-2` `90~150 ep` A/B → 실기 `20~30 ep` 파인튜닝 `[추천]`)
- [ ] **축 3**: `wrist` 단독 · `320×240` · RGB-only · **외력 제외** · 조건 `C-2`/`C-3` `[추천]` (`force`는 접촉 RL 전용)
- [ ] **축 4**: **`ΔTCP 6D + rg2` (+ 외부 `SERVO_STREAM` DLS IK/특이점 래퍼)** · `10 Hz` `[추천]` (`절대 q` 기준선 · `Δq` 경량 대안 병기)
- [ ] **축 5**: 1차 A/B 모델 조합 (`ACT` 기준선 + `Diffusion Policy` + `SmolVLA` `[추천]`)
- [ ] **제어 경계**: 학습 정책 추론은 기존 파일럿 직결 경로(`eval_act_closed_loop.py`) 대신 `cobot2_control` `SERVO_STREAM` 슬롯 경유로 편입 (`StopFlags`·`Fail-Hold` 상시 감시)

---

## 8. 실행 구상 계획 (Stage 0 → Stage 5)

| 단계 | 작업 내용 | 핵심 산출물 / 통과 게이트 | `src/` 변경 여부 |
| :--- | :--- | :--- | :---: |
| **Stage 0. 기반 *(완료)*** | `real_cal` Isaac Sim · 압축 MCAP(`1.54 MiB/s`) · `mcap_to_npz` · `LeRobot 0.6.2` · `episode_quality` · `baseline_before_6dof.yaml` | `pytest 30/30`, 압축 `104×`, 회귀 씬 실기 `1.0 mm` 정합 | `0`건 |
| **Stage 1. 알고리즘 베이스라인 머지** | ThinkBook `6-DoF + MoveIt 2 + 벽면 PRESS` 머지 → `baseline_before_6dof.yaml` `Before → After` 비교 + `pre_grasp` 손목 프레임 확인으로 파지 구간 경계 확정(`DESCEND,GRASP,LIFT` vs `APPROACH` 후반 포함) | `Before/After` 정량 표·개별 PNG, `--phases` 최종 확정 | 머지 반영 |
| **Stage 2. `ΔTCP 6D` 변환 & 외부 안전 IK 래퍼** *(①② 완료 / ③ 머지 후)* | ① **[완료]** `mcap_to_npz.py --action-space delta_tcp \| delta_q \| abs_q` (`data_gen/action_space.py`)<br/>② **[완료]** 공유 순수 Python `ΔTCP → DLS IK / j5 특이점 감쇠 / 스텝·반경 클램프` 래퍼(`data_gen/delta_tcp_safety.py`) 단위 테스트 및 실물 MCAP 재생 검증(`pos max=0.187 mm, rot max=0.092°`, `runs/stage2_delta_tcp_verify/`)<br/>③ **[대기]** `cobot2_control` `ControllerType.SERVO_STREAM` 슬롯으로 승격 연결 | 왕복 오차(`< 0.5 mm / 0.1°`)·특이점(`j5≈0°`)·범위 이탈 클램프·연속 리셋 테스트 | ①② `0`건 / ③ `src/` |
| **Stage 3. `B-1` 스모크 파일럿 (`30~60 ep`)** | `wrist` 단독 · `320×240` · RGB-only · **외력 제외** · `10 Hz` · `ΔTCP 6D` 데이터 수집 → `ACT` 스모크 학습 + `C-2`(시각 마킹)/`C-3`(`SmolVLA` 언어) 민감도 확인 | **`Δzero` / `Δflip` 반응 통과** (Round 2 `0.003 rad` 무시 재발 차단) | `0`건 |
| **Stage 4. `B-2` 본 학습 & 공정 A/B (`90~150 ep`)** | `(action, object, scene_set)` 디커플링 + `BucketQuotaTracker` + `real_cal` DR(조명·마찰·지연) 수집 → 동일 시드 `ACT` vs `Diffusion Policy` vs `SmolVLA` 비교 | In-dist + `baseline_before_6dof.yaml` OOD 성공률, 추론 `≤ 50 ms`, `VRAM ≤ 11 GiB`, `peakF`/`collateral` | `0`건 |
| **Stage 5. 실기 주행 → 확장 & 접촉 RL** | 선정 모델 + `SERVO_STREAM` 실기 저속 주행 → 실기 `20~30 ep` 파인튜닝 → `HANDOVER`/`PRESS`/`TRANSPORT` 단위 확장 → `COMPLIANCE` 개방 후 `서랍`/`삽입`/`슬라이드`(`force` 포함 `Residual RL + HIL-SERL`) | 실기 시나리오 완주율·안전 정지 `0`누락 (`StopFlags` 상시 활성) | `COMPLIANCE` 슬롯 |

### `[검증·관측 계획]`
- **Before 기준선**: Stage 1에서 `baseline_before_6dof.yaml` `Before` 수치(`runs/baseline_before_6dof_isaac/summary.json`)와 Round 2 `ACT` 결함(`Δzero ≤ 0.003 rad`, `0/9`)을 고정 기준선으로 사용합니다.
- **중간 상태 기록(`runs/`)**: Stage 2의 `ΔTCP ↔ IK` 왕복 오차 CSV/PNG 및 `j5≈0°` 관절 속도 플롯, Stage 3의 조건 민감도(`Δzero`/`Δflip`) 표, Stage 4의 케이스별 개별 원본 폐루프 영상·메트릭 JSON을 남깁니다.
- **경계 계약 검증**: `mcap_to_npz --action-space delta_tcp`의 실제 단위(`m`, `rad`)와 `SERVO_STREAM` 래퍼의 비정상 입력(`NaN`, 과대 델타, 특이점, 작업 반경 이탈)·연속 실행(`Cycle 1 → Reset → Cycle 2`) 무오염을 검증합니다.
