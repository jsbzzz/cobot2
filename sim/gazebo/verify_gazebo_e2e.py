#!/usr/bin/env python3
"""Gazebo Harmonic 물리 시뮬레이션 + GT-Free RGB-D 파지점 + 태스크 실행 재현 검증 스크립트.

전제:
  별도 터미널에서 `ros2 launch sim/gazebo/launch_cobot2_gazebo.py` (또는 `headless:=true`) 기동 상태.

검증 항목:
  1. 핵심 ROS 2 센서/브리지 토픽 수신 (RGB, Depth, CameraInfo, F/T, RG2 status, 스위치, DRCF joint_states, TF)
  2. Gazebo 물리 RG2 `/onrobot/gripper_cmd` 빈손 닫기(`stalled=False`) → 열기 왕복
  3. `/cobot2/task_command` `RETURN_LOOKOUT` 실행 → Gazebo 팔 관찰 자세 이동 확인
  4. 관찰 자세에서 실시간 D435i 깊이 영상만으로(GT 0%) 작업대 위 물체 픽셀 탐지 →
     `click_grasp_e2e.estimate_grasp_from_rgbd_click` 파지점 산출 확인
  5. (옵션 `--run-pick`) 산출한 `GraspTarget`을 `/selected_object`에 발행하고 `PLACE_AT` 물리 파지·이송 검증
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # guard:allow standalone script sibling import

from click_grasp_e2e import depth_image_to_meters, estimate_grasp_from_rgbd_click
from rg2_gripper import MAX_WIDTH_MM, joint_rad_to_width_mm, width_mm_to_joint_rad
from robot_tasks import DestinationSpec, TaskCommand, load_zone_config


def main() -> int:
    parser = argparse.ArgumentParser(description="cobot2 Gazebo Harmonic E2E 자동 검증")
    parser.add_argument("--timeout", type=float, default=20.0, help="토픽/액션 대기 제한 시간 (s)")
    parser.add_argument("--run-pick", action="store_true", help="GT-free 추정 물체로 실제 물리 PLACE_AT까지 실행")
    parser.add_argument("--save-image", default="", help="관찰 자세 D435i RGB+클릭 오버레이 PNG 저장 경로")
    args = parser.parse_args()

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.qos import qos_profile_sensor_data
    from control_msgs.action import GripperCommand
    from onrobot_rg_msgs.msg import OnRobotRGInput
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import Float64MultiArray, String
    import tf2_ros

    cfg = load_zone_config()
    floor_z_m = float(cfg.floor_z_mm) * 0.001

    rclpy.init()
    node = rclpy.create_node("cobot2_gazebo_e2e_verifier")
    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer, node)

    latest: Dict[str, object] = {}
    results: Dict[str, dict] = {}

    def _store(k: str):
        def _cb(msg):
            latest[k] = msg
        return _cb

    def _on_result(msg: String):
        try:
            d = json.loads(msg.data)
            tid = str(d.get("task_id", ""))
            if tid:
                results[tid] = d
        except Exception:
            pass

    node.create_subscription(Image, "/camera/color/image_raw", _store("rgb"), qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", _store("depth"), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/camera/color/camera_info", _store("info"), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/camera/aligned_depth_to_color/camera_info", _store("info_aligned"), qos_profile_sensor_data)
    node.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", _store("ft"), 10)
    node.create_subscription(OnRobotRGInput, "/onrobot/status", _store("rg2_status"), 10)
    node.create_subscription(JointState, "/sim/rg2/joint_states", _store("rg2_js"), 10)
    node.create_subscription(JointState, "/sim/switch_panel/joint_states", _store("sw_js"), 10)
    node.create_subscription(JointState, "/dsr01/joint_states", _store("dsr_js"), 10)
    node.create_subscription(String, "/cobot2/task_result", _on_result, 10)

    sel_pub = node.create_publisher(String, "/selected_object", 10)
    cmd_pub = node.create_publisher(String, "/cobot2/task_command", 10)
    grip_client = ActionClient(node, GripperCommand, "/onrobot/gripper_cmd")

    def spin_until(pred, timeout_s: float) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if pred():
                return True
        return False

    def lookup_T_base_cam(frame_id: str) -> Optional[np.ndarray]:
        src = frame_id.strip("/") or "camera_color_optical_frame"
        try:
            tf = tf_buffer.lookup_transform("base_link", src, rclpy.time.Time())
            t = tf.transform.translation
            q = tf.transform.rotation
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [t.x, t.y, t.z]
            return T
        except Exception:
            return None

    try:
        # 1) 모든 핵심 센서/상태 토픽 수신 대기
        required = ["rgb", "depth", "info", "info_aligned", "ft", "rg2_status", "rg2_js", "sw_js", "dsr_js"]
        ok_topics = spin_until(lambda: all(k in latest for k in required), args.timeout)
        missing = [k for k in required if k not in latest]
        assert ok_topics, f"필수 토픽 미수신: {missing}"
        ft_vals = list(latest["ft"].data)
        print(f"[1/5] 토픽 정상 (9/9) | F/T={[round(v, 2) for v in ft_vals[:3]]} N | RG2={latest['rg2_status'].ggwd/10.0:.1f} mm")

        # TF 확인
        cam_frame = latest["info"].header.frame_id or "camera_color_optical_frame"
        assert spin_until(lambda: lookup_T_base_cam(cam_frame) is not None, 5.0), f"TF base_link<-{cam_frame} 미수신"
        print(f"      TF OK: base_link <- {cam_frame}")

        # 2) 물리 RG2 GripperCommand 액션 왕복 (빈손 닫기 stalled=False -> 열기)
        assert grip_client.wait_for_server(timeout_sec=5.0), "/onrobot/gripper_cmd 액션 서버 없음"
        for label, w_mm, expect_stalled in (("empty_close", 0.0, False), ("open", MAX_WIDTH_MM, False)):
            goal = GripperCommand.Goal()
            goal.command.position = width_mm_to_joint_rad(w_mm, clamp_to_urdf=True)
            goal.command.max_effort = 15.0
            send_fut = grip_client.send_goal_async(goal)
            assert spin_until(lambda: send_fut.done(), 5.0), f"RG2 {label} goal send timeout"
            gh = send_fut.result()
            assert gh is not None and gh.accepted, f"RG2 {label} goal rejected"
            res_fut = gh.get_result_async()
            assert spin_until(lambda: res_fut.done(), 8.0), f"RG2 {label} result timeout"
            res = res_fut.result().result
            actual_w = joint_rad_to_width_mm(res.position)
            assert bool(res.stalled) is expect_stalled, f"RG2 {label} stalled={res.stalled} (exp {expect_stalled})"
            print(f"[2/5] RG2 {label} OK | width={actual_w:.1f} mm | stalled={res.stalled} | reached={res.reached_goal}")

        # 3) RETURN_LOOKOUT 태스크 실행 (DRCF + Gazebo 물리 동기화 검증)
        tid_look = f"gz-verify-lookout-{int(time.time())}"
        cmd_msg = String()
        cmd_msg.data = json.dumps(TaskCommand(task_id=tid_look, action="RETURN_LOOKOUT").to_dict())
        cmd_pub.publish(cmd_msg)
        assert spin_until(lambda: tid_look in results, 30.0), "RETURN_LOOKOUT 결과 대기 시간 초과"
        r_look = results[tid_look]
        assert r_look.get("status") == "SUCCEEDED", f"RETURN_LOOKOUT 실패: {r_look}"
        # Gazebo 물리 팔이 정지·렌더 갱신할 짧은 안정화 대기
        t_settle = time.monotonic()
        while time.monotonic() - t_settle < 1.5:
            rclpy.spin_once(node, timeout_sec=0.05)
        dsr_deg = [round(np.degrees(p), 1) for p in latest["dsr_js"].position[:6]]
        ft_look = [round(v, 2) for v in latest["ft"].data[:3]]
        print(f"[3/5] RETURN_LOOKOUT SUCCEEDED | joints_deg={dsr_deg} | F/T={ft_look} N")

        # 4) GT-Free 실시간 Gazebo D435i 깊이 영상에서 작업대 위 물체 자동 클릭 & PCA 파지점 산출
        latest.pop("depth", None)
        latest.pop("rgb", None)
        assert spin_until(lambda: "depth" in latest and "rgb" in latest, 5.0), "관찰 자세 카메라 프레임 미수신"
        d_msg = latest["depth"]
        info_msg = latest["info"]
        T_base_cam = lookup_T_base_cam(info_msg.header.frame_id or cam_frame)
        assert T_base_cam is not None

        if d_msg.encoding == "32FC1":
            raw_d = np.frombuffer(d_msg.data, dtype=np.float32).reshape(d_msg.height, d_msg.width)
        else:
            raw_d = np.frombuffer(d_msg.data, dtype=np.uint16).reshape(d_msg.height, d_msg.width)
        depth_m = depth_image_to_meters(raw_d)
        fx, fy, cx, cy = float(info_msg.k[0]), float(info_msg.k[4]), float(info_msg.k[2]), float(info_msg.k[5])

        # 깊이 영상 전체를 base_link로 역투영해 작업대 위(z > floor+35mm) 물체 픽셀 선택 (GT 0%)
        # 하단 28%는 손목 카메라 FOV에 걸리는 자가 RG2 그리퍼 영역이므로 자동 클릭 후보에서 제외
        vs, us = np.where(np.isfinite(depth_m) & (depth_m >= 0.18) & (depth_m <= 1.5))
        keep_fov = vs < int(d_msg.height * 0.72)
        vs, us = vs[keep_fov], us[keep_fov]
        assert us.size > 1000, f"유효 깊이 픽셀 부족: {us.size}"
        zs = depth_m[vs, us]
        pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
        pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]
        obj_mask = (
            (pts_base[:, 0] >= 0.28) & (pts_base[:, 0] <= 0.58)
            & (pts_base[:, 1] >= -0.22) & (pts_base[:, 1] <= 0.22)
            & (pts_base[:, 2] >= floor_z_m + 0.035) & (pts_base[:, 2] <= floor_z_m + 0.16)
        )
        obj_idx = np.where(obj_mask)[0]
        assert obj_idx.size >= 50, (
            f"관찰 자세 FOV 내 작업대 물체 점군 부족 ({obj_idx.size} pts). "
            f"T_base_cam pos={T_base_cam[:3, 3].round(3)}"
        )
        # 가장 중심에 가까운 물체 후보군 선택
        sub_pts = pts_base[obj_idx]
        # X=0.43, Y=0.0 부근에서 가장 가까운 높은 물체 픽셀을 '사용자 클릭'으로 모사
        dist_center = np.linalg.norm(sub_pts[:, :2] - np.array([0.43, 0.0]), axis=1)
        pick_i = obj_idx[int(np.argmin(dist_center))]
        click_u, click_v = int(us[pick_i]), int(vs[pick_i])

        gt = estimate_grasp_from_rgbd_click(
            depth_m, click_u, click_v, (fx, fy, cx, cy), T_base_cam, floor_z_m=floor_z_m, label="clicked_object"
        )
        assert gt.grasp_ok, f"GT-free 파지점 산출 실패: {gt}"
        assert 250.0 <= gt.base_mm[0] <= 620.0, gt.base_mm
        assert gt.height_mm >= 25.0, gt.height_mm
        assert 15.0 <= gt.width_mm <= 95.0, gt.width_mm
        print(
            f"[4/5] GT-Free RGB-D PCA OK | click=({click_u},{click_v}) | "
            f"base_mm={gt.base_mm} | W={gt.width_mm} mm | H={gt.height_mm} mm | yaw={gt.angle_deg} deg"
        )

        if args.save_image:
            import cv2
            rgb_msg = latest["rgb"]
            rgb = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3).copy()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.drawMarker(bgr, (click_u, click_v), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(
                bgr,
                f"GT-free click base={gt.base_mm} W={gt.width_mm:.0f}mm H={gt.height_mm:.0f}mm",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
            )
            out_p = Path(args.save_image)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), bgr)
            print(f"      시각 검증 이미지 저장: {out_p}")

        # 5) (옵션) 실제 Gazebo 물리 파지 + 이송 (PLACE_AT -> place_default)
        if args.run_pick:
            sel_msg = String()
            sel_msg.data = json.dumps(gt.to_dict(), ensure_ascii=False)
            sel_pub.publish(sel_msg)
            time.sleep(0.2)
            tid_pick = f"gz-verify-place-{int(time.time())}"
            pick_cmd = TaskCommand(
                task_id=tid_pick,
                action="PLACE_AT",
                target=gt,
                destination=DestinationSpec(zone="place_default"),
            )
            c2 = String()
            c2.data = json.dumps(pick_cmd.to_dict(), ensure_ascii=False)
            cmd_pub.publish(c2)
            assert spin_until(lambda: tid_pick in results, 90.0), "PLACE_AT 완료 대기 시간 초과"
            r_pick = results[tid_pick]
            print(f"[5/5] 물리 PLACE_AT 결과: status={r_pick.get('status')} code={r_pick.get('error_code')} msg={r_pick.get('message')}")
            assert r_pick.get("status") == "SUCCEEDED", f"물리 PLACE_AT 실패: {r_pick}"
        else:
            print("[5/5] 물리 PLACE_AT 건너뜀 (--run-pick 지정 시 실제 물리 파지·이송까지 검증)")

        print("ALL GAZEBO HARMONIC E2E CHECKS PASSED!")
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
