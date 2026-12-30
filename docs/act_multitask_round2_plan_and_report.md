# Round 2 Multi-Task 6-DoF Data Collection & ACT Retraining Report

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
| `side` | `Uniform(76°, 86°)` | `atan2(y, x) ± 16°` | `support_z + 28 mm` |
| `oblique` | `Uniform(40°, 60°)` | `atan2(y, x) ± 16°` | `support_z + 8 mm + 14 mm × |sin(tilt)|` |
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
| `pick_and_handover` | `[0, 1, 0]` | 상공 전달 `[0.40±0.03, -0.04±0.05, 0.42]` (`ry=92°`/`128°`) | 상공 전달 `[0.40±0.03, -0.04±0.05, 0.42]` (`ry=135°`) |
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
5. **ACT 재학습 (`act_mt_v2`)**: `12,000 steps`, `batch_size=16`, `chunk_size=20`, `bf16` + 손실/그래디언트 곡선 CSV/PNG
6. **폐루프 평가 & 대표 영상 추출**: 3태스크 × 각 2~3회 (`runs/eval/act_mt_v2/`) + 대표 MP4(`runs/reports/act_mt_v2/eval_videos/`)

---

## 4. 검증 결과 *(진행 중 갱신)*

- *스모크 테스트 (`smoke_mt_v2`)*: 실행 중
- *데이터 수집 (`drawer_mt_act_v2`)*: 대기
- *ACT 재학습 (`act_mt_v2`)*: 대기
- *폐루프 평가 (`act_mt_v2_eval`)*: 대기
