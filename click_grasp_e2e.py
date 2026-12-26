#!/usr/bin/env python3
"""하위 호환 진입점: 순수 파지 추정 함수 재수출 + 모듈형 HMI(`cobot2_hmi.py`) 실행.

아키텍처 분리 이후 역할 분담:
  - 인식·파지 추정 노드 : `grasp_estimator_node.py` (로컬 또는 4060 컴퓨터 독립 실행)
  - 실행·수동 제어 노드 : `task_executor_node.py` (태스크 + 조그/임의 좌표 + 런타임 제약 + 텔레메트리)
  - 모듈형 GUI 콘솔     : `cobot2_hmi.py` (`hmi/` 패널 패키지)

기존 `python3 click_grasp_e2e.py` 및 `from click_grasp_e2e import ...` 호출을 그대로 유지합니다.
"""

from __future__ import annotations

import argparse

from grasp_estimator_node import (  # noqa: F401
    _self_test,
    backproject_pixel_to_base,
    compute_drag_yaw_base_deg,
    depth_image_to_meters,
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
    pointcloud2_xyz_to_numpy,
    render_grasp_overlay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 클릭 파지점 + 태스크 E2E (cobot2_hmi.py 진입점)")
    parser.add_argument("--self-test", action="store_true", help="합성 RGB-D 역투영+드래그 축+PCA 자가 검증")
    parser.add_argument("--rgb-topic", default="/camera/color/image_raw")
    parser.add_argument("--grasp-overlay-topic", default="/cobot2/grasp_overlay")
    parser.add_argument("--seg-overlay-topic", default="/seg/overlay")
    args, _unknown = parser.parse_known_args()

    if args.self_test:
        _self_test()
        return

    from cobot2_hmi import run_hmi

    run_hmi(
        rgb_topic=args.rgb_topic,
        grasp_overlay_topic=args.grasp_overlay_topic,
        seg_overlay_topic=args.seg_overlay_topic,
    )


if __name__ == "__main__":
    main()
