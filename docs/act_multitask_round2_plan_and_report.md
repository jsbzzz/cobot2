# Round 2 Multi-Task 6-DoF Data Collection & ACT Retraining Report

> [!NOTE]
> **문서 상태 — 파이프라인 검증 파일럿 아카이브 (`2026-12-31` 마감)**  
> 본 실험(`drawer_mt_act_v2`, `act_mt_v2`)은 `수집 → 감사 → LeRobot v3 변환 → 학습 → 폐루프 평가` 전 구간 파이프라인 검증을 완료한 뒤 아카이브되었습니다. 이후 본 개발은 [`dl_rl_execution_plan.md`](dl_rl_execution_plan.md)의 `cobot2` 정합 로드맵(물리 보정 → Phase 2/3 → `COMPLIANCE`/`SERVO_STREAM` → 서브스킬 IL/RL)으로 전환합니다.  
> **영상 검토 및 사후 점검에서 확인된 제한사항 (차기 재발 방지 기준)**:
> 1. `env_state[7:10]`에 시뮬 중심 GT(`/sim/debug/object_poses`)가 주입되어 실기 D435i 표면점 노이즈와 괴리 존재.
> 2. `pick_and_place`/`clear_obstacle` 종료 필터에 `Z`·직립·정지 조건이 빠져 있고, `handover`의 `lift >= 50 mm OR disp >= 80 mm` 허점으로 미이송 낙하 2건(`ep_0018`, `ep_0024`)이 저장셋에 유입됨.
> 3. `run_tabletop_sim.py` RG2 스텝 입력(`max_dq=0.927 rad`), 기본 `contactOffset` 갭, `j5≈0°` 특이점 손목 급변(`joint_4/6 p99 dq=0.16 rad`), `arm_delay=0 ms`/`ft_noise=False` 미적용 상태.
> 4. `ep_0005`/`0006` 등 하드코딩 목표 위치와 `left`/`right`/`aside` 텍스트 의미 불일치, 탈락 미보충으로 인한 객체 불균형(`mustard_bottle=2`).
> 5. 에피소드 리셋 교차 토픽 stale 명령 버그는 `37cb170`에서 수정 완료.

## 1. 목적 및 배경

1차 파일럿(`drawer_6dof_pilot_v1`, `13` 에피소드, `pick_and_place` 단일 태스크)을 통해 `데이터 수집 → 감사 → LeRobot v3 변환 → ACT 학습 → Isaac Sim 폐루프 평가` 전 구간 파이프라인 관통을 확인했으나, 아래 3가지 구조적 병목이 드러났다.

1. **다중 객체·다중 태스크 모드 평균화**: `ACT`는 자연어 `task` 문자열을 입력받지 않으며, 1차 `env_state[4]`에는 목적지(`tidy_tray`) 좌표만 포함되어 서랍 위 2개 물체 중 어느 것을 집을지 구분할 정보가 없었다.
2. **비타겟 물체 간섭 미필터링 & 좁은 접근 각도**: 타겟 물체의 도달 여부만 검사해 인접 물체 밀림/전도가 학습셋에 유입될 수 있었고, `side`/`oblique` 접근 방위각이 방사형으로 고정되어 있었다.
3. **테이블(`top`) 객체의 `MoveLine IK failed` (`ARM_ERROR`)**: M0609 + `tcp_z_mm=222.0 mm` 기구학에서 수직 하향(`ry=180°`) 자세로 높은 `drop_counter_base` 상공(`Z=406~460 mm, r≈560 mm`)에 도달할 수 없어(`pe=38~93 mm` 워크스페이스 초과), `banana`·`pudding_box`·`mug(top)`이 파일럿에서 전량 탈락했다.

---

## 2. 개선 설계 및 알고리즘 정리

### 2.1 6-DoF 기하 전문가 샘플링 (`data_gen/grasp_expert_6dof.py`)

하네스 전용 기하 전문가는 시뮬레이터가 제공하는 객체 초기 6-DoF 포즈(`/sim/debug/object_states`)와 측정 OBB 사양(`OBJECT_GEOM_SPECS`)을 이용해 `cobot2_control`의 기존 `ExecuteTask` 액션(`+Z=approach`, `+Y=closing`)을 호출한다. 학생 정책(`ACT`)은 RGB 영상, 관절 상태, 태스크/목표/초기 클릭 조건만 입력받는다.

| 스타일 | `tilt` 분포 | `azimuth` 분포 | 지지면 하한 클램프 |
| --- | --- | --- | --- |
| `side` | `Uniform(76°, 86°)` | `atan2(y, x) ± 8°` | `support_z + 28 mm` |
| `oblique` | `Uniform(40°, 60°)` | `atan2(y, x) ± 8°` | `support_z + 8 mm + 14 mm × |sin(tilt)|` |
| `top` | `Uniform(0°, min(max_tilt, spec.max_tilt))` | 대칭 객체 `±0.7 rad`, 일반 객체 양방향 `±` | `support_z + 8 mm + 14 mm × |sin(tilt)|` |

- **파지·배치 프레임 정합**: `grasp_pose`는 `rg2` 프레임(`R_LINK6_TO_RG2.T` 변환 대상)이고 `destination_pose`는 `link_6` TCP 프레임이므로, `upright_side_dest_quat_xyzw`에 `R_LINK6_TO_RG2.T`를 적용해 `side`/`oblique` 이송 및 해제 중 죠 축 수평(`z=0.000`)을 유지한다.
- **씬 도메인 랜덤화**: 객체 `XY ±1.5 cm`, `yaw ±18°`, 조명 `dome 680~1050` / `key 1100~1850`.

### 2.2 바닥 충돌 및 비타겟 물체 간섭 필터 (`data_gen/collect_lerobot_demos.py`)

- **사전/외력 방어**: 지지면 하한 클램프 + `--safety-max-force-n 55.0 N` 초과 시 `FORCE_EXCEEDED` 드롭.
- **비타겟 물체 교란 필터(`_check_non_target_disturbance`)**: 에피소드 전/후 활성 비타겟 객체(`x < 1.2 m`, 파킹 객체 제외)에 대해:
  - 수평 이동량 `max_other_disp_mm > 25.0 mm` **또는**
  - 월드 Z축 기울기 변화량 `max_other_tilt_deg > 15.0°`
  인 경우 `COLLISION_OTHER(<object>)`로 학습셋에서 자동 제외한다.

### 2.3 멀티태스크 공간 분리 및 `env_state[10]` 조건 계약

M0609 기구학 도달성 검증(`14/14`, `pe <= 0.49 mm`)을 통과한 태스크별·지지면별 목적지를 정의하고, 세트(`3`종)와 태스크(`3`종) 간 상관관계를 없애기 위해 `task_idx = (attempt + attempt // n_sets) % n_tasks` 스케줄을 사용한다.

| 태스크 | `one_hot` | 서랍(`side`/`oblique`) 목적지 | 테이블(`top`/`oblique`) 목적지 |
| --- | --- | --- | --- |
| `pick_and_place` | `[1, 0, 0]` | `tidy_tray` 원측 `[0.53±0.025, -0.20±0.025, drop_top+gz+0.012]` | 빈 테이블 `[0.27±0.025, -0.22±0.025, floor+gz+0.012]` |
| `pick_and_handover` | `[0, 1, 0]` | 상공 전달 `[0.46±0.02, -0.04±0.05, 0.44]` | 상공 전달 `[0.46±0.02, -0.04±0.05, 0.44]` |
| `clear_obstacle` | `[0, 0, 1]` | `tidy_tray` 근측 `[0.44±0.02, -0.29±0.02, drop_top+gz+0.012]` | 빈 테이블 `[0.27±0.02, -0.12±0.02, floor+gz+0.012]` |

- **`observation.environment_state` (`float32[10]`)**:
  `[t_pick_place, t_handover, t_clear, goal_x_m, goal_y_m, goal_z_m, goal_yaw_rad, target_x_m, target_y_m, target_z_m]`
  *(실기 추론 시 태스크 명령 + 목적지 존/사용자 좌표 + 시선/클릭 초기 3D 좌표로 동일하게 주입 가능.)*

### 2.4 학습 및 폐루프 평가 아키텍처

- **학습 환경**: `vla_lab` 격리 venv (`torch 2.11.0+cu130`, `lerobot 0.6.2`, `bf16`, `NVIDIA GeForce RTX 5070 12 GB`)
- **모델**: `ACT` (`chunk_size=20`, `dim_model=512`, `ResNet-18` × 2, `observation.environment_state[10]` 토큰 프로젝션 자동 정합)
- **평가 경계**: `eval/act_policy_http_server.py` (`127.0.0.1` 루프백 JSON API, `env_state_dim` 자동 노출) ↔ `eval/eval_act_closed_loop.py` (ROS 2 Jazzy, 관절 변화량 클램프 `0.25 rad/step`, 비타겟 교란 측정, 측면 병합 `wrist | top` H.264 MP4 자동 기록)

---

## 3. 단계별 실행 계획

1. **스모크 검증 (`smoke_mt_v2`)**: 3태스크 × 3세트 × `side`/`oblique`/`top` 9회 실행 → IK 오류, 비타겟 충돌 필터, `env_state[10]` 검증
2. **Checkpoint 커밋/푸시**: Round 2 수집·비디오·평가 코드 정리
3. **데이터 수집 (`drawer_mt_act_v2`)**: 목표 `30` 저장 에피소드(`max_attempts=50`, 3태스크 균등 순환) + 학습 데이터 대표 MP4 추출(`runs/reports/act_mt_v2/train_videos/`)
4. **감사 & LeRobot v3 변환**: `audit_dataset.py` 분포 차트 + `convert_to_lerobot.py --overwrite`
5. **ACT 재학습 (`act_mt_v2`)**: `14,000 steps`, `batch_size=16`, `chunk_size=20`, `bf16` + 손실/그래디언트 곡선 CSV/PNG
6. **폐루프 평가 & 대표 영상 추출**: 3태스크 × 각 2~3회 (`runs/eval/act_mt_v2/`) + 대표 MP4(`runs/reports/act_mt_v2/eval_videos/`)

---

## 4. 검증 결과

### 4.1 스모크 검증 (`smoke_mt_v4`)

- `assistive_table` 후단 경계 조정(`X=0.160→0.210 m`), `switch_panel` 이동(`X=0.255→0.285 m`), `handover` 목적지 조정(`[0.46, -0.04, 0.44]`), `settle_ticks` 상향(`6s→12s`) 적용 후 **8/9 (88.9%)** 통과
- `goal_xy_err_mm` 평균 `10.7 mm / p95 20.6 mm`, 비타겟 교란 `max_other_disp=0.3 mm / tilt=0.2°`

### 4.2 멀티태스크 데이터 수집 및 변환 (`drawer_mt_act_v2`)

| 항목 | 수치 |
| --- | --- |
| 저장 / 시도 (성공률) | **`36 / 47 (76.6%)`** |
| 총 프레임 / 에피소드 길이 | `16,185 frames` (min `339` / mean `449.6` / max `585`) |
| 태스크 분포 | `clear_obstacle 14`, `pick_and_handover 11`, `pick_and_place 11` |
| 접근 스타일 분포 | `top 16`, `side 15`, `oblique 5` |
| 세트 분포 | `desk_mixed 11`, `kitchen_breakfast 11`, `pantry_shelf 14` |
| 객체 분포 | `tomato_soup_can 9`, `mug 8`, `pudding_box 7`, `banana 5`, `cracker_box 5`, `mustard_bottle 2` |
| 배치 정확도 (`goal_xy_err`) | 평균 **`16.2 mm` / p95 `50.8 mm`** |
| 비타겟 교란 (저장셋 최대) | 수평 `0.7 mm` / 기울기 `3.9°` |
| 외력 (`p95 / p99 / max`) | `15.95 / 26.74 / 64.59 N` |
| 탈락 사유 (`11건`) | `FORCE_EXCEEDED 4`, `ARM_ERROR 3`, `GRIPPER_OCCUPIED 3`, `GOAL_MISS 1` |
| LeRobot v3 변환 | `3.0 GB (.npz) → 192 MB` (`H.264`, `env_shape=(10,)`, readback `16,185 frames`) |

- 감사 차트: `runs/dataset_audit/drawer_mt_act_v2/{audit_summary.json, dist_goals_xy.png, dist_attempts_by_object.png, dist_force_n.png, dist_joint_velocity.png}`
- 학습 데이터 대표 영상 (`6`개, `wrist | top`): `runs/reports/act_mt_v2/train_videos/`
  - `train_ep_0000_pick_and_place_mustard_bottle.mp4`
  - `train_ep_0001_pick_and_handover_cracker_box.mp4`
  - `train_ep_0002_clear_obstacle_tomato_soup_can.mp4`
  - `train_ep_0003_pick_and_handover_mug.mp4`
  - `train_ep_0004_clear_obstacle_tomato_soup_can.mp4`
  - `train_ep_0005_pick_and_place_mug.mp4`

### 4.3 `ACT` 재학습 (`act_mt_v2`)

- **환경/설정**: `NVIDIA GeForce RTX 5070 12 GB`, `bf16`, `batch_size=16`, `chunk_size=20`, `n_action_steps=20`, `lr=1e-5`, `kl_weight=10.0`, `14,000 steps` (`~20.0 step/s`, `11분 45초`, `epoch=13.84`)
- **손실 수렴**: `step 200 loss=6.500 (l1=0.404, kld=0.610, grad=124.45)` → `step 14,000 loss=0.086 (l1=0.057, kld=0.003, grad=6.38)`
- **체크포인트**: `runs/training/act_mt_v2/checkpoints/014000/pretrained_model` (중간 `007000` 보존)
- **곡선/CSV**: `runs/training/act_mt_v2/plots/{loss_curve.png, grad_norm_curve.png, training_metrics.csv}`

### 4.4 폐루프 평가 및 원인 분석

| 평가 실행 | 조건 | 리셋 시작 오차 (`EP 0 / EP 1~8`) | 성공률 | 추론 지연 | 영상 경로 |
| --- | --- | --- | --- | --- | --- |
| `act_mt_v2_eval` (수정 전) | `014000`, `te=0.01` | `0.0° / 오염(F=1.55~1.69 N)` | `0 / 9` | `12.99 ms` | `runs/reports/act_mt_v2/eval_videos/` |
| `act_mt_v2_eval_chunk20` (1차 드레인) | `014000`, `n_action_steps=20` | `0.0° / 44.5~61.9°` | `0 / 9` | `6.45 ms` | `runs/reports/act_mt_v2/eval_videos_chunk20/` |
| `act_mt_v2_eval_clean_te001` (수정 후) | `014000`, `te=0.01` | **`0.0° / 0.0° (g=-0.55)`** | `0 / 9` | `12.48 ms` | `runs/reports/act_mt_v2/eval_videos_clean_te001/` |

1. **에피소드 리셋 시 교차 토픽 stale 명령 덮어쓰기 결함 수정 완료 (`sim/run_tabletop_sim.py`, `eval/eval_act_closed_loop.py`)**
   - 직전 에피소드의 `/sim/robot/joint_cmd` 및 `/sim/rg2/*/cmd_pos` 잔여 메시지가 `/sim/reset_scene` 이후 `accept_commands=True` 직후 유입되어 `EP 1..8`이 직전 종료 자세에서 출발하던 문제를 확인했다.
   - 리셋 중 명령 차단 및 충분한 콜백 드레인(`drained=2+1 / 2+1 / 1+0` 로그 확인), 평가 측 `lookout` 명시 전송 및 관절 오차(`<0.05 rad`)·신규 프레임 대기를 추가해 `9/9` 전 에피소드가 `startErr=0.0° / g=-0.55`로 시작함을 검증했다.
2. **오프라인 `env_state[10]` 민감도 측정 결과 — 조건 입력 무시(Shortcut Learning)**
   - 학습셋 프레임 5종에서 `env_state[10]`을 0으로 치환(`Δzero`), 태스크 one-hot을 반전(`Δflip_task`), 목적지를 40 cm 이동(`Δgoal`)했을 때 예측 청크 변화량은 아래와 같다.
     - `Δzero`: `0.0009~0.0030 rad`
     - `Δflip_task`: `0.0011~0.0026 rad`
     - `Δgoal`: `0.0000~0.0006 rad`
   - 동일 `scene_set` 내에서는 시각 토큰과 `observation.state`만으로 에피소드 평균 궤적을 거의 결정할 수 있었고, `observation.environment_state`는 정규화 대상에서 제외된 단일 토큰(`1 / 153+`)이어서 학습 신호가 약화됐다.
   - 실제 `act_mt_v2_eval_clean_te001` 롤아웃에서도 태스크/목적지와 무관하게 `scene_set`별로 동일한 평균 궤적으로 수렴했다:
     - `kitchen_breakfast` (`EP 0, EP 6`): 동일 상공 정지(`g=-0.13 / +0.03`)
     - `pantry_shelf` (`EP 1, EP 7`): 동일 상공 정지(`g=-0.05 / -0.06`)
     - `desk_mixed` (`EP 2, EP 5, EP 8`): 작업대 중앙 방향으로 진입 후 `g=+0.61~+0.66` 정지
3. **데이터 편향 및 `temporal_ensemble` 모드 평균화**
   - `drawer_mt_act_v2` 내 `(task, object)` 교차 분포가 희소(`banana`·`tomato_soup_can`→`clear_obstacle` 전용, `cracker_box`→`pick_and_handover` 전용, `mustard_bottle`→`pick_and_place` 2건 전용)했다.
   - 동일 초기 `lookout` 영상에서 서로 다른 3개 물체로 갈라지는 궤적을 `temporal_ensemble_coeff=0.01`로 평균화하면서 물체 사이 상공으로 수렴하고 그리퍼가 중간 각도(`g≈-0.05`)에 머물렀다.

---

## 5. 다음 단계 (Round 3 개선 방향)

1. **`(task, object, scene_set)` 디커플링 및 데이터 확장**: 각 객체가 최소 2~3개 태스크 모두에 등장하도록 스케줄 재설계 + `mustard_bottle` 성공률 보강(`100~150` 저장 에피소드 목표).
2. **조건 주입 강화**:
   - `ACT` 계열 유지 시 `observation.environment_state` 정규화 및 FiLM/cross-attention 조건화 또는 토큰 반복 주입 검토, `action` 학습 스텝/청크(`chunk_size=30~50`, `lr=2e-5~5e-5`, `30,000+ steps`) 상향.
   - 대안으로 자연어 `task` 문자열을 직접 사용하는 `SmolVLA` 파인튜닝과 동일 데이터셋(`drawer_mt_act_v2` / v3)에서 A/B 비교.
3. **평가 기준선 분리**: `n_action_steps=20`과 `temporal_ensemble`을 동일 리셋 수정본에서 분리 비교 기록.
