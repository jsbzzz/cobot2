#!/usr/bin/env python3
"""GT 미사용 클릭 기반 인식·파지점 추정 + Wave 1/2 태스크 E2E 대시보드.

Gazebo 시뮬레이션 또는 실기 카메라 영상(`/camera/color/image_raw` + aligned depth + CameraInfo)
위에서 마우스로 물체/버튼을 클릭하면, 시뮬레이터 GT 좌표를 전혀 쓰지 않고 실제 RGB-D 센서 또는
별도 PC(예: 4060 컴퓨터)에서 실행 중인 세그멘테이션/파지 모델 결과를 받아 `GraspTarget`을 산출하고
`task_executor_node.py`에 표준 ROS 2 토픽/서비스로 태스크 실행을 지시합니다.

지원 인식 모드 (`--perception`):
  - `auto` (기본): 클릭 시 `/seg/target_uv`를 발행하고,
      1) 원격/로컬 `universal_seg_tools` (`/seg/target_cloud` + `/seg/detections_3d`)가 활성이면
         해당 3D 점군 + `pca_2d`로 파지점 계산 (`from="universal_seg_tools+pca2d"`)
      2) 원격 `live_object.py` 등 외부 `/selected_object`가 수신되면 그대로 사용
      3) 모델 서버 미기동 시에도 GT 없이 `/camera/aligned_depth_to_color/image_raw` + `CameraInfo`
         + `tf2` + `pca_2d` 순수 센서 연산으로 파지점 계산 (`from="rgbd_click_pca2d"`)
  - `remote_seg`: `/seg/target_uv` → `/seg/target_cloud` + `/seg/detections_3d` 전용
  - `external_selected`: 4060 PC 등에서 발행하는 `/selected_object` 수신 전용
  - `local_rgbd_pca`: 로컬 RGB-D 깊이 역투영 + `pca_2d` 전용

사용 예:
  # 1) 순수 기하·역투영·PCA 단위 자가 검증 (ROS 불필요)
  python3 click_grasp_e2e.py --self-test

  # 2) Gazebo 또는 실기 카메라 연결 대시보드 (4060 PC 모델 자동 감지 + 로컬 RGB-D 폴백)
  python3 click_grasp_e2e.py
  python3 click_grasp_e2e.py --perception remote_seg
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pca_2d.grasp_2d_pca import Pca2DConfig, estimate_grasp_2d_pca
from robot_tasks import DestinationSpec, GraspTarget, TaskCommand, load_zone_config


# ---------------------------------------------------------------------------
# 순수 RGB-D 역투영 · 클러스터링 · PCA 파지점 추정 (GT 0%, ROS 비의존)
# ---------------------------------------------------------------------------

def depth_image_to_meters(depth_img: np.ndarray) -> np.ndarray:
    """`16UC1`(mm, RealSense) 또는 `32FC1`(m, Gazebo) 깊이 영상을 float64 미터 단위로 정규화."""
    arr = np.asarray(depth_img)
    if arr.dtype == np.uint16:
        out = arr.astype(np.float64) * 0.001
        out[arr == 0] = np.nan
        return out
    out = arr.astype(np.float64)
    out[~np.isfinite(out) | (out <= 0.0)] = np.nan
    return out


def pointcloud2_xyz_to_numpy(msg) -> np.ndarray:
    """`sensor_msgs/msg/PointCloud2`에서 유한한 `(N, 3)` XYZ float64 배열을 추출합니다."""
    if msg.width * msg.height == 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float64)
    offsets = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offsets):
        return np.empty((0, 3), dtype=np.float64)
    step = int(msg.point_step)
    raw = memoryview(msg.data)
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    endian = ">" if msg.is_bigendian else "<"
    n_pts = int(msg.width) * int(msg.height)
    pts = np.empty((n_pts, 3), dtype=np.float64)
    k = 0
    for i in range(n_pts):
        base = i * step
        x = struct.unpack_from(endian + "f", raw, base + ox)[0]
        y = struct.unpack_from(endian + "f", raw, base + oy)[0]
        z = struct.unpack_from(endian + "f", raw, base + oz)[0]
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            pts[k, 0] = x
            pts[k, 1] = y
            pts[k, 2] = z
            k += 1
    return pts[:k]


def _compute_side_obstacle_mm(
    all_roi_base: Optional[np.ndarray],
    pts_obj_base: np.ndarray,
    center_xy_m: np.ndarray,
    width_m: float,
    angle_deg: float,
    floor_z_m: float,
) -> float:
    """그리퍼 닫힘축(±u_close) 양옆의 실제 손가락 진입 회랑에만 존재하는 인접 장애물 높이(mm)를 계산합니다.

    원형 링 대신 파지 방향(angle_deg)의 손가락 진입 포켓만 검사하고, 물체 자체 점군 반폭(98%ile)
    바깥(+12~36 mm)만 보므로 길쭉한 물체나 가장자리 클릭 시 물체 자신을 장애물로 오인하지 않습니다.
    """
    if all_roi_base is None or all_roi_base.shape[0] == 0:
        return 0.0
    yaw = math.radians(float(angle_deg))
    u_close = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    u_orth = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)

    rel_obj = pts_obj_base[:, :2] - center_xy_m[None, :]
    obj_half_close = float(np.percentile(np.abs(rel_obj @ u_close), 98.0)) if rel_obj.shape[0] >= 5 else width_m * 0.5
    half_clear = max(width_m * 0.5, obj_half_close)

    rel_all = all_roi_base[:, :2] - center_xy_m[None, :]
    p_close = np.abs(rel_all @ u_close)
    p_orth = np.abs(rel_all @ u_orth)
    pocket = all_roi_base[
        (p_close >= half_clear + 0.012)
        & (p_close <= half_clear + 0.036)
        & (p_orth <= 0.016)
        & (all_roi_base[:, 2] > floor_z_m + 0.008)
        & (all_roi_base[:, 2] <= floor_z_m + 0.25)
    ]
    if pocket.shape[0] < 12:
        return 0.0
    side_h_m = float(np.percentile(pocket[:, 2], 85.0)) - floor_z_m
    return round(max(0.0, side_h_m * 1000.0), 1)


def estimate_grasp_from_cloud_base(
    pts_base: np.ndarray,
    T_base_cam: np.ndarray,
    *,
    floor_z_m: float = 0.099,
    label: str = "object",
    source: str = "universal_seg_tools+pca2d",
    score: float = 80.0,
    all_roi_base: Optional[np.ndarray] = None,
) -> GraspTarget:
    """`base_link` 기준 3D 물체 점군 `(N, 3)` [m]로부터 `GraspTarget`을 산출합니다."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 8:
        return GraspTarget(
            grasp_ok=False,
            reason="유효한 3D 물체 점군이 부족합니다 (< 8 pts).",
            name=label,
            stamp=time.time(),
            source=source,
        )

    above_floor = pts[pts[:, 2] >= floor_z_m + 0.002]
    if above_floor.shape[0] >= 8:
        pts = above_floor

    z_top_m = float(np.percentile(pts[:, 2], 92.0))
    height_mm = max(2.0, (z_top_m - floor_z_m) * 1000.0)
    center_xy_m = np.median(pts[:, :2], axis=0)
    angle_deg = 0.0
    width_mm = float(np.ptp(pts[:, 0]) * 1000.0)

    # 충분한 점군이면 pca_2d 정석 파이프라인으로 폭·회전각·중심 산출
    if pts.shape[0] >= 25:
        pca_cfg = Pca2DConfig(
            floor_z_m=floor_z_m,
            floor_point_margin_m=0.003,
            min_valid_points=20,
            max_gripper_open_m=0.095,
            width_occlusion_scale=1.12,
            tool_convention="doosan_z",
        )
        res = estimate_grasp_2d_pca(pts, cfg=pca_cfg)
        if res is not None:
            center_xy_m = res.pos_m[:2]
            angle_deg = float(res.yaw_deg)
            # 원통형(머그·컵) 5~95%ile 과소추정 보정: 닫힘축 실측 2~98%ile 스팬과 큰 값 채택
            yaw_r = math.radians(angle_deg)
            u_close = np.array([math.cos(yaw_r), math.sin(yaw_r)], dtype=np.float64)
            proj_c = (pts[:, :2] - center_xy_m[None, :]) @ u_close
            span_96_mm = float(np.percentile(proj_c, 98.0) - np.percentile(proj_c, 2.0)) * 1000.0
            width_mm = max(6.0, float(res.width_minor_m) * 1000.0, min(95.0, span_96_mm))
            z_top_m = max(z_top_m, float(res.z_surface_m))
            height_mm = max(2.0, (z_top_m - floor_z_m) * 1000.0)
    else:
        dx = float(np.ptp(pts[:, 0]))
        dy = float(np.ptp(pts[:, 1]))
        width_mm = max(6.0, min(dx, dy) * 1000.0)

    spot_base_m = np.array([float(center_xy_m[0]), float(center_xy_m[1]), z_top_m], dtype=np.float64)
    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64))
    spot_cam_m = (T_cam_base @ np.append(spot_base_m, 1.0))[:3]

    side_mm = _compute_side_obstacle_mm(all_roi_base, pts, center_xy_m, width_mm * 0.001, angle_deg, floor_z_m)
    return GraspTarget(
        grasp_ok=True,
        reason="",
        name=label,
        stamp=time.time(),
        frame_id="camera_color_optical_frame",
        camera_mm=[round(float(v) * 1000.0, 2) for v in spot_cam_m],
        base_mm=[round(float(v) * 1000.0, 2) for v in spot_base_m],
        height_mm=round(height_mm, 1),
        width_mm=round(width_mm, 1),
        angle_deg=round(angle_deg, 1),
        side_mm=side_mm,
        score=round(float(score), 1),
        source=source,
    )


def estimate_grasp_from_rgbd_click(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    floor_z_m: float = 0.099,
    label: str = "object",
    roi_radius_px: int = 160,
    cluster_radius_m: float = 0.095,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.5,
) -> GraspTarget:
    """클릭 픽셀 `(u, v)` + 실제 깊이 영상 + `CameraInfo` + `tf2`만으로 파지점을 계산합니다 (GT 0%).

    ROI 내 작업대 평면 위 전경 마스크에서 8-연결 컴포넌트(Connected Component)로 클릭 물체 전체를
    정확히 분리하므로, 물체 가장자리를 클릭해도 잘림·중심 치우침 없이 중심·폭·회전각을 복원합니다.
    """
    h, w = depth_m.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return GraspTarget(grasp_ok=False, reason="클릭 좌표가 영상 범위 밖입니다.", name=label)

    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return GraspTarget(grasp_ok=False, reason="CameraInfo 내부 파라미터(fx, fy)가 유효하지 않습니다.", name=label)

    # 1) 클릭 지점 5×5 패치에서 시드 깊이 추출
    patch = depth_m[max(0, v - 2):min(h, v + 3), max(0, u - 2):min(w, u + 3)]
    valid_patch = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid_patch.size == 0:
        return GraspTarget(
            grasp_ok=False,
            reason=f"클릭 지점({u},{v})에 유효한 깊이 값이 없습니다.",
            name=label,
            source="rgbd_click_pca2d",
        )
    z_seed = float(np.median(valid_patch))
    p_seed_cam = np.array([(u - cx) * z_seed / fx, (v - cy) * z_seed / fy, z_seed, 1.0], dtype=np.float64)
    p_seed_base = (T_base_cam @ p_seed_cam)[:3]

    # 2) 클릭 주변 넓은 ROI 전체를 3D 역투영 → base_link 변환
    # 손목 장착 카메라 하단(v > 0.72*H) 근거리(< 0.27 m)에 항상 찍히는 자가 RG2 그리퍼 몸체 픽셀은 제외
    u0, u1 = max(0, u - roi_radius_px), min(w, u + roi_radius_px + 1)
    v0, v1 = max(0, v - roi_radius_px), min(h, v + roi_radius_px + 1)
    roi = depth_m[v0:v1, u0:u1]
    rh, rw = roi.shape
    v_grid = np.arange(v0, v1)[:, None]
    self_gripper_mask = (v_grid > int(h * 0.72)) & (roi < 0.27)
    valid_roi = np.isfinite(roi) & (roi >= min_depth_m) & (roi <= max_depth_m) & (~self_gripper_mask)
    ys, xs = np.where(valid_roi)
    if xs.size < 10:
        return GraspTarget(
            grasp_ok=False,
            reason="ROI 내 유효 깊이 점군이 부족합니다.",
            name=label,
            source="rgbd_click_pca2d",
        )
    us = (xs + u0).astype(np.float64)
    vs = (ys + v0).astype(np.float64)
    zs = roi[ys, xs].astype(np.float64)
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]

    above_mask = (pts_base[:, 2] >= (floor_z_m + 0.008)) & (pts_base[:, 2] <= (floor_z_m + 0.25))
    pts_above = pts_base[above_mask]

    # 3) 작업대 위 전경 픽셀 중 시드 높이 대역(±55 mm)의 2D 연결 컴포넌트(8-연결)로 클릭 물체만 분리
    #    (높이가 다른 인접 물체—예: 91 mm 머그 옆 22 mm 스푼—가 2D 투영에서 닿아도 병합되지 않음)
    cluster: Optional[np.ndarray] = None
    seed_band = (
        above_mask
        & (pts_base[:, 2] >= max(floor_z_m + 0.008, p_seed_base[2] - 0.055))
        & (pts_base[:, 2] <= p_seed_base[2] + 0.055)
    )
    pts_band = pts_base[seed_band]
    if pts_band.shape[0] >= 12:
        fg_grid = np.zeros((rh, rw), dtype=np.uint8)
        fg_ys = ys[seed_band]
        fg_xs = xs[seed_band]
        fg_grid[fg_ys, fg_xs] = 1
        su, sv = u - u0, v - v0
        seed_label = 0
        comp_labels = None
        try:
            import cv2

            _, comp_labels = cv2.connectedComponents(fg_grid, connectivity=8)
            seed_label = int(comp_labels[sv, su])
            if seed_label == 0:
                win = comp_labels[max(0, sv - 4):min(rh, sv + 5), max(0, su - 4):min(rw, su + 5)]
                nz = win[win > 0]
                if nz.size > 0:
                    seed_label = int(nz[0])
        except Exception:
            comp_labels = None

        if comp_labels is not None and seed_label > 0:
            in_comp = comp_labels[fg_ys, fg_xs] == seed_label
            comp_pts = pts_band[in_comp]
            if comp_pts.shape[0] >= 10:
                # 접촉된 같은 높이 인접 물체로 과도하게 퍼진 경우만 클릭 중심 반경으로 안전 클리핑
                med_xy = np.median(comp_pts[:, :2], axis=0)
                if float(np.max(np.linalg.norm(comp_pts[:, :2] - med_xy[None, :], axis=1))) > 0.14:
                    d_seed = np.linalg.norm(comp_pts[:, :2] - p_seed_base[None, :2], axis=1)
                    comp_pts = comp_pts[d_seed <= cluster_radius_m]
                if comp_pts.shape[0] >= 8:
                    cluster = comp_pts

    # 연결 컴포넌트 비해당(예: 두께 6 mm 카드·스위치 표면) 시 시드 반경 폴백
    if cluster is None:
        pool = pts_above if pts_above.shape[0] >= 8 else pts_base
        dxy = np.linalg.norm(pool[:, :2] - p_seed_base[None, :2], axis=1)
        dz = np.abs(pool[:, 2] - p_seed_base[2])
        cluster = pool[(dxy <= cluster_radius_m) & (dz <= 0.12)]
        if cluster.shape[0] < 8:
            cluster = pool[dxy <= cluster_radius_m * 1.35]

    return estimate_grasp_from_cloud_base(
        cluster,
        T_base_cam,
        floor_z_m=floor_z_m,
        label=label,
        source="rgbd_click_pca2d",
        score=82.0,
        all_roi_base=pts_above if pts_above.shape[0] >= 8 else pts_base,
    )


# ---------------------------------------------------------------------------
# ROS 2 클라이언트 + Tkinter E2E 대시보드
# ---------------------------------------------------------------------------

def run_dashboard(args) -> None:
    import cv2
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PointStamped
    from PIL import Image as PilImage, ImageTk
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2
    from std_msgs.msg import Empty, String
    from std_srvs.srv import Trigger
    import tf2_ros
    import tkinter as tk
    from tkinter import ttk

    cfg = load_zone_config()
    floor_z_m = float(cfg.floor_z_mm) * 0.001

    rclpy.init()
    node = rclpy.create_node("cobot2_click_grasp_e2e")
    bridge = CvBridge()
    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer, node)

    state_lock = threading.Lock()
    latest_rgb: List[Optional[np.ndarray]] = [None]
    latest_overlay: List[Optional[np.ndarray]] = [None]
    latest_depth_m: List[Optional[np.ndarray]] = [None]
    latest_info: List[Optional[Tuple[float, float, float, float]]] = [None]
    latest_cam_frame: List[str] = ["camera_color_optical_frame"]
    latest_seg_cloud: List[Optional[Tuple[Any, float]]] = [None]
    latest_seg_det: List[Optional[dict]] = [None]
    rgb_times = deque(maxlen=25)
    depth_times = deque(maxlen=25)

    primary_target: List[Optional[GraspTarget]] = [None]
    secondary_target: List[Optional[GraspTarget]] = [None]
    click_uv_primary: List[Optional[Tuple[int, int]]] = [None]
    click_uv_secondary: List[Optional[Tuple[int, int]]] = [None]
    pending_remote_slot: List[Optional[str]] = [None]  # "primary" | "secondary"
    log_q: "queue.Queue[str]" = queue.Queue()
    task_seq = [0]

    def log(msg: str) -> None:
        log_q.put(f"[{time.strftime('%H:%M:%S')}] {msg}")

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
        except Exception as exc:
            log(f"TF 조회 실패 (base_link ← {src}): {exc}")
            return None

    # --- 퍼블리셔 & 서비스 클라이언트 ---
    uv_pub = node.create_publisher(PointStamped, args.target_uv_topic, 10)
    sel_pub = node.create_publisher(String, "/selected_object", 10)
    cmd_pub = node.create_publisher(String, "/cobot2/task_command", 10)
    cancel_pub = node.create_publisher(Empty, "/cobot2/task_cancel", 10)
    confirm_pub = node.create_publisher(Empty, "/cobot2/handover_confirm", 10)

    rec_place_cli = node.create_client(Trigger, "/cobot2/recover_place_down")
    rec_rel_cli = node.create_client(Trigger, "/cobot2/recover_release")
    reset_tidy_cli = node.create_client(Trigger, "/cobot2/reset_tidy_slots")
    tare_ft_cli = node.create_client(Trigger, "/sim/tare_ft")

    # --- 구독 콜백 ---
    sensor_qos = qos_profile_sensor_data
    reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

    def _on_rgb(msg: Image) -> None:
        try:
            bgr = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        with state_lock:
            latest_rgb[0] = bgr
            if msg.header.frame_id:
                latest_cam_frame[0] = msg.header.frame_id
            rgb_times.append(time.monotonic())

    def _on_overlay(msg: Image) -> None:
        try:
            bgr = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        with state_lock:
            latest_overlay[0] = bgr

    def _on_depth(msg: Image) -> None:
        try:
            raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            dm = depth_image_to_meters(raw)
        except Exception:
            return
        with state_lock:
            latest_depth_m[0] = dm
            depth_times.append(time.monotonic())

    def _on_info(msg: CameraInfo) -> None:
        with state_lock:
            latest_info[0] = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

    def _on_seg_det(msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        with state_lock:
            latest_seg_det[0] = data

    def _on_seg_cloud(msg: PointCloud2) -> None:
        now = time.monotonic()
        with state_lock:
            latest_seg_cloud[0] = (msg, now)
            slot = pending_remote_slot[0]
            det = latest_seg_det[0]
            if slot is None:
                return
            pending_remote_slot[0] = None

        T = lookup_T_base_cam(msg.header.frame_id or latest_cam_frame[0])
        if T is None:
            return
        pts_cam = pointcloud2_xyz_to_numpy(msg)
        if pts_cam.shape[0] < 8:
            return
        pts_base = (pts_cam @ T[:3, :3].T) + T[:3, 3]
        label = label_var.get().strip() or "object"
        score = 85.0
        if isinstance(det, dict):
            tgt_det = det.get("target") or {}
            if tgt_det.get("class_name"):
                label = str(tgt_det["class_name"])
            if tgt_det.get("score") is not None:
                score = float(tgt_det["score"]) * 100.0
        gt = estimate_grasp_from_cloud_base(
            pts_base, T, floor_z_m=floor_z_m, label=label, source="universal_seg_tools+pca2d", score=score
        )
        _apply_target(slot, gt, publish_selected=(slot == "primary"))

    def _on_ext_selected(msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        if data.get("_origin") == "click_grasp_e2e":
            return
        if mode_var.get() not in ("auto", "external_selected"):
            return
        tgt = GraspTarget.from_dict(data)
        # 외부 모델이 camera_mm만 보낸 경우 TF로 base_mm 자동 보강
        if tgt.base_mm is None and tgt.camera_mm is not None:
            T = lookup_T_base_cam(tgt.frame_id)
            if T is not None:
                spot = (T @ np.append(np.asarray(tgt.camera_mm) * 0.001, 1.0))[:3] * 1000.0
                tgt.base_mm = [round(float(v), 2) for v in spot]
        if not tgt.source:
            tgt.source = "external_selected"
        with state_lock:
            primary_target[0] = tgt
        log(f"[외부 모델 /selected_object] {tgt.name} base={tgt.base_mm} W={tgt.width_mm} H={tgt.height_mm}")

    def _on_task_event(msg: String) -> None:
        try:
            ev = json.loads(msg.data)
            h = "HOLD" if ev.get("holding_object") else "FREE"
            log(f"[{ev.get('phase', ''):9s}|{h}] {ev.get('event')} {ev.get('detail') or ''}")
        except Exception:
            pass

    def _on_task_result(msg: String) -> None:
        try:
            r = json.loads(msg.data)
            log(
                f"=== RESULT [{r.get('status')}] phase={r.get('phase')} "
                f"holding={r.get('holding_object')} err={r.get('error_code')!r} "
                f"flags={r.get('stop_flags')} :: {r.get('message')} ==="
            )
            if r.get("recovery_hint"):
                log(f"복구 안내: {r['recovery_hint']}")
        except Exception:
            pass

    def _on_btn_event(msg: String) -> None:
        try:
            b = json.loads(msg.data)
            log(
                f"[물리 스위치] {b.get('button')} pressed={b.get('pressed')} "
                f"depth={b.get('depth_mm')}mm (누적 {b.get('press_count')}회)"
            )
        except Exception:
            pass

    node.create_subscription(Image, args.rgb_topic, _on_rgb, sensor_qos)
    node.create_subscription(Image, args.depth_topic, _on_depth, sensor_qos)
    node.create_subscription(CameraInfo, args.camera_info_topic, _on_info, sensor_qos)
    node.create_subscription(Image, args.overlay_topic, _on_overlay, sensor_qos)
    node.create_subscription(PointCloud2, args.target_cloud_topic, _on_seg_cloud, sensor_qos)
    node.create_subscription(String, args.detections_topic, _on_seg_det, reliable_qos)
    node.create_subscription(String, "/selected_object", _on_ext_selected, reliable_qos)
    node.create_subscription(String, "/cobot2/task_event", _on_task_event, 20)
    node.create_subscription(String, "/cobot2/task_result", _on_task_result, 10)
    node.create_subscription(String, "/sim/button_events", _on_btn_event, 10)

    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spin_th = threading.Thread(target=ex.spin, daemon=True)
    spin_th.start()

    # --- Tkinter UI ---
    root = tk.Tk()
    root.title("cobot2 GT-Free Click-to-Grasp E2E Dashboard (Gazebo / Real / Remote 4060)")
    root.geometry("1220x740")

    mode_var = tk.StringVar(value=args.perception)
    show_overlay_var = tk.BooleanVar(value=True)
    label_var = tk.StringVar(value="cup")
    release_var = tk.StringVar(value="hybrid")

    main_pane = ttk.Frame(root, padding=8)
    main_pane.pack(fill="both", expand=True)

    # 왼쪽: 카메라 화면 (클릭으로 타깃 선택)
    left = ttk.LabelFrame(main_pane, text="손목 D435i 영상 — 좌클릭: 1차 타깃 / 우클릭: 2차 대상(PLACE_ON)", padding=6)
    left.pack(side="left", fill="both", expand=False, padx=(0, 8))

    canvas = tk.Canvas(left, width=640, height=480, bg="#1e1e1e", cursor="crosshair")
    canvas.pack()
    cam_status_var = tk.StringVar(value="카메라 대기 중... (/camera/color/image_raw)")
    ttk.Label(left, textvariable=cam_status_var, font=("TkFixedFont", 9)).pack(anchor="w", pady=(6, 0))

    opt_row = ttk.Frame(left)
    opt_row.pack(fill="x", pady=(6, 0))
    ttk.Label(opt_row, text="인식 모드:").pack(side="left")
    ttk.Combobox(
        opt_row,
        textvariable=mode_var,
        values=("auto", "remote_seg", "external_selected", "local_rgbd_pca"),
        state="readonly",
        width=18,
    ).pack(side="left", padx=(4, 12))
    ttk.Checkbutton(opt_row, text="/seg/overlay 표시", variable=show_overlay_var).pack(side="left")
    ttk.Label(opt_row, text="라벨(폴백용):").pack(side="left", padx=(12, 4))
    ttk.Combobox(
        opt_row,
        textvariable=label_var,
        values=("cup", "mug", "water_bottle", "remote", "smartphone", "medicine_bottle", "snack_box", "spoon_tool", "flat_card", "call_button", "lamp_switch", "coaster_plate"),
        width=15,
    ).pack(side="left")

    # 오른쪽: 타깃 정보 + 태스크 실행 버튼 + 로그
    right = ttk.Frame(main_pane)
    right.pack(side="right", fill="both", expand=True)

    tgt_frame = ttk.LabelFrame(right, text="센서/모델 산출 파지점 (GT 미사용)", padding=8)
    tgt_frame.pack(fill="x", pady=(0, 6))
    t1_var = tk.StringVar(value="1차 타깃: 영상에서 물체를 좌클릭하세요")
    t2_var = tk.StringVar(value="2차 대상: (PLACE_ON_OBJECT 시 우클릭)")
    ttk.Label(tgt_frame, textvariable=t1_var, font=("TkFixedFont", 9, "bold"), foreground="#1b5e20").pack(anchor="w")
    ttk.Label(tgt_frame, textvariable=t2_var, font=("TkFixedFont", 9), foreground="#0d47a1").pack(anchor="w", pady=(4, 0))

    def _apply_target(slot: str, tgt: GraspTarget, *, publish_selected: bool = True) -> None:
        with state_lock:
            if slot == "primary":
                primary_target[0] = tgt
            else:
                secondary_target[0] = tgt
        if publish_selected and tgt.grasp_ok:
            payload = tgt.to_dict()
            payload["_origin"] = "click_grasp_e2e"
            sel_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        log(
            f"[{'1차' if slot == 'primary' else '2차'} 파지점 | {tgt.source}] "
            f"ok={tgt.grasp_ok} name={tgt.name} base={tgt.base_mm} "
            f"W={tgt.width_mm}mm H={tgt.height_mm}mm ang={tgt.angle_deg}° side={tgt.side_mm}mm"
            + (f" ({tgt.reason})" if not tgt.grasp_ok else "")
        )

    def _handle_click(u: int, v: int, slot: str) -> None:
        with state_lock:
            if slot == "primary":
                click_uv_primary[0] = (u, v)
            else:
                click_uv_secondary[0] = (u, v)
            dm = latest_depth_m[0]
            intr = latest_info[0]
            cam_frame = latest_cam_frame[0]
            seg_c = latest_seg_cloud[0]

        mode = mode_var.get()
        # 1) 항상 /seg/target_uv 발행 (4060 PC에서 universal_seg_tools가 떠 있으면 즉시 반응!)
        pt = PointStamped()
        pt.header.stamp = node.get_clock().now().to_msg()
        pt.header.frame_id = cam_frame
        pt.point.x = float(u)
        pt.point.y = float(v)
        pt.point.z = 0.0
        uv_pub.publish(pt)

        if mode == "external_selected":
            log(f"클릭 ({u},{v}) -> /seg/target_uv 발행 (external_selected 수신 대기)")
            return

        seg_alive = seg_c is not None and (time.monotonic() - seg_c[1]) < 3.0
        if mode == "remote_seg" or (mode == "auto" and seg_alive):
            with state_lock:
                pending_remote_slot[0] = slot
            log(f"클릭 ({u},{v}) -> /seg/target_uv 발행 (원격 모델 /seg/target_cloud 대기 중)")
            return

        # 2) 로컬 RGB-D + TF + pca_2d 순수 센서 연산 (GT 0%)
        if dm is None or intr is None:
            log("ERROR: 깊이 영상 또는 CameraInfo가 아직 수신되지 않았습니다.")
            return
        T = lookup_T_base_cam(cam_frame)
        if T is None:
            return
        lbl = label_var.get().strip() or ("coaster_plate" if slot == "secondary" else "object")
        gt = estimate_grasp_from_rgbd_click(dm, u, v, intr, T, floor_z_m=floor_z_m, label=lbl)
        _apply_target(slot, gt, publish_selected=(slot == "primary"))

    canvas.bind("<Button-1>", lambda e: _handle_click(int(e.x), int(e.y), "primary"))
    canvas.bind("<Button-3>", lambda e: _handle_click(int(e.x), int(e.y), "secondary"))

    # 태스크 버튼 패널
    act_frame = ttk.LabelFrame(right, text="태스크 실행 (task_executor_node 표준 ROS 2 계약)", padding=8)
    act_frame.pack(fill="x", pady=(0, 6))

    def _send_task(action: str) -> None:
        with state_lock:
            t1 = primary_target[0]
            t2 = secondary_target[0]
        if action != "RETURN_LOOKOUT" and (t1 is None or not t1.grasp_ok):
            log(f"ERROR: {action} 실행 전 먼저 카메라 화면에서 유효한 1차 타깃을 좌클릭하세요.")
            return
        if action == "PLACE_ON_OBJECT" and (t2 is None or not t2.grasp_ok):
            log("ERROR: PLACE_ON_OBJECT는 카메라 화면에서 2차 대상을 우클릭해 선택하세요.")
            return
        task_seq[0] += 1
        tid = f"e2e-{task_seq[0]:03d}-{action.lower()}"
        cmd = TaskCommand(
            task_id=tid,
            action=action,
            target=t1 if action != "RETURN_LOOKOUT" else None,
            secondary_target=t2 if action == "PLACE_ON_OBJECT" else None,
            destination=DestinationSpec(),
            release_mode=release_var.get(),
            raw_utterance=f"[click_e2e] {action} {t1.name if t1 else ''}",
            gaze_context={"click_uv": click_uv_primary[0]},
            environment="gazebo",
        )
        cmd_pub.publish(String(data=json.dumps(cmd.to_dict(), ensure_ascii=False)))
        log(f">>> SEND TaskCommand [{tid}] {action} (target={t1.name if t1 else 'None'})")

    def _call_trigger(cli, name: str) -> None:
        def _w():
            if not cli.wait_for_service(timeout_sec=1.5):
                log(f"ERROR: 서비스 없음 ({name})")
                return
            fut = cli.call_async(Trigger.Request())
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 25.0:
                time.sleep(0.05)
            res = fut.result() if fut.done() else None
            if res is None:
                log(f"ERROR: 서비스 응답 시간 초과 ({name})")
            else:
                log(f"SERVICE [{name}] success={res.success} :: {res.message}")

        threading.Thread(target=_w, daemon=True).start()

    row_a = ttk.Frame(act_frame)
    row_a.pack(fill="x", pady=2)
    for txt, act in (
        ("관찰자세 (LOOKOUT)", "RETURN_LOOKOUT"),
        ("전달 (HANDOVER)", "HANDOVER"),
        ("배치 (PLACE_AT)", "PLACE_AT"),
        ("위에올리기 (PLACE_ON)", "PLACE_ON_OBJECT"),
    ):
        ttk.Button(row_a, text=txt, command=lambda a=act: _send_task(a)).pack(side="left", padx=2)

    row_b = ttk.Frame(act_frame)
    row_b.pack(fill="x", pady=4)
    for txt, act in (
        ("정리 (TIDY)", "TIDY"),
        ("버튼 누르기 (PRESS)", "PRESS"),
        ("밀기 (PUSH_SLIDE)", "PUSH_SLIDE"),
    ):
        ttk.Button(row_b, text=txt, command=lambda a=act: _send_task(a)).pack(side="left", padx=2)
    ttk.Label(row_b, text="해제:").pack(side="left", padx=(8, 2))
    ttk.Combobox(
        row_b, textvariable=release_var, values=("hybrid", "force_pull", "confirm", "immediate"), state="readonly", width=10
    ).pack(side="left")

    row_c = ttk.Frame(act_frame)
    row_c.pack(fill="x", pady=4)
    ttk.Button(row_c, text="수령 확인 (Confirm)", command=lambda: (confirm_pub.publish(Empty()), log("CONFIRM 발송"))).pack(side="left", padx=2)
    ttk.Button(row_c, text="복구: 안전 배치", command=lambda: _call_trigger(rec_place_cli, "/cobot2/recover_place_down")).pack(side="left", padx=2)
    ttk.Button(row_c, text="복구: 현재 해제", command=lambda: _call_trigger(rec_rel_cli, "/cobot2/recover_release")).pack(side="left", padx=2)
    ttk.Button(row_c, text="슬롯 리셋", command=lambda: _call_trigger(reset_tidy_cli, "/cobot2/reset_tidy_slots")).pack(side="left", padx=2)
    ttk.Button(row_c, text="F/T 영점", command=lambda: _call_trigger(tare_ft_cli, "/sim/tare_ft")).pack(side="left", padx=2)
    tk.Button(
        row_c,
        text="STOP / Fail-Hold",
        bg="#c62828",
        fg="white",
        activebackground="#b71c1c",
        activeforeground="white",
        padx=10,
        command=lambda: (cancel_pub.publish(Empty()), log("STOP / 취소(Fail-Hold) 발송!")),
    ).pack(side="right", padx=2)

    # 이벤트 로그 창
    lf = ttk.LabelFrame(right, text="E2E 파이프라인 · 물리 스위치 · 태스크 이벤트 로그", padding=6)
    lf.pack(fill="both", expand=True)
    log_text = tk.Text(lf, height=20, state="disabled", font=("TkFixedFont", 9))
    scroll = ttk.Scrollbar(lf, command=log_text.yview)
    log_text.configure(yscrollcommand=scroll.set)
    log_text.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    photo_ref: List[Optional[Any]] = [None]

    def _hz(times: deque) -> float:
        if len(times) < 2 or (time.monotonic() - times[-1]) > 1.5:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 1e-6 else 0.0

    def _poll_ui() -> None:
        with state_lock:
            ov = latest_overlay[0] if show_overlay_var.get() else None
            img = ov if ov is not None else latest_rgb[0]
            rgb_hz = _hz(rgb_times)
            dep_hz = _hz(depth_times)
            seg_ok = latest_seg_cloud[0] is not None and (time.monotonic() - latest_seg_cloud[0][1]) < 3.0
            t1, t2 = primary_target[0], secondary_target[0]
            uv1, uv2 = click_uv_primary[0], click_uv_secondary[0]

        cam_status_var.set(
            f"RGB: {rgb_hz:4.1f} Hz | Depth: {dep_hz:4.1f} Hz | "
            f"원격 세그모델: {'CONNECTED' if seg_ok else 'OFF (로컬 RGB-D+PCA 폴백)'}"
        )

        if img is not None:
            vis = cv2.resize(img, (640, 480)) if img.shape[:2] != (480, 640) else img.copy()
            if uv1 is not None:
                cv2.drawMarker(vis, uv1, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
                if t1 is not None and t1.grasp_ok:
                    rad = math.radians(t1.angle_deg)
                    dx, dy = int(28 * math.cos(rad)), int(28 * math.sin(rad))
                    cv2.line(vis, (uv1[0] - dx, uv1[1] - dy), (uv1[0] + dx, uv1[1] + dy), (0, 255, 255), 2)
                    cv2.putText(
                        vis, f"{t1.name} W={t1.width_mm:.0f} H={t1.height_mm:.0f}",
                        (max(4, uv1[0] - 40), max(18, uv1[1] - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                    )
            if uv2 is not None:
                cv2.drawMarker(vis, uv2, (255, 160, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.putText(vis, "2nd", (uv2[0] + 8, uv2[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 2)
            rgb_pil = PilImage.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            photo = ImageTk.PhotoImage(rgb_pil)
            photo_ref[0] = photo
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=photo)

        if t1 is not None:
            t1_var.set(
                f"1차 [{t1.source}] {t1.name} | ok={t1.grasp_ok} | "
                f"base={t1.base_mm} | W={t1.width_mm}mm H={t1.height_mm}mm ang={t1.angle_deg}° side={t1.side_mm}mm"
            )
        if t2 is not None:
            t2_var.set(
                f"2차 [{t2.source}] {t2.name} | ok={t2.grasp_ok} | "
                f"base={t2.base_mm} | H={t2.height_mm}mm"
            )

        while True:
            try:
                line = log_q.get_nowait()
            except queue.Empty:
                break
            log_text.configure(state="normal")
            log_text.insert("end", line + "\n")
            log_text.see("end")
            log_text.configure(state="disabled")

        root.after(80, _poll_ui)

    def _on_close() -> None:
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    log("준비 완료. 먼저 '관찰자세 (LOOKOUT)'를 눌러 작업대를 촬영한 뒤, 영상에서 물체나 버튼을 클릭하세요.")
    root.after(80, _poll_ui)
    try:
        root.mainloop()
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


# ---------------------------------------------------------------------------
# 순수 RGB-D 역투영 + PCA 자가 검증 (`python3 click_grasp_e2e.py --self-test`)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    # 합성 640x480 깊이 영상: 카메라가 base [0.40, 0.0, 0.55]에서 수직 아래(-Z)를 바라봄
    # optical frame: +X_cam = +X_base, +Y_cam = -Y_base, +Z_cam = -Z_base
    T_base_cam = np.array([
        [1.0,  0.0,  0.0, 0.40],
        [0.0, -1.0,  0.0, 0.00],
        [0.0,  0.0, -1.0, 0.55],
        [0.0,  0.0,  0.0, 1.00],
    ], dtype=np.float64)
    fx = fy = 600.0
    cx, cy = 320.0, 240.0
    floor_z = 0.099
    depth_table = 0.55 - floor_z  # 0.451 m

    depth = np.full((480, 640), depth_table, dtype=np.float32)
    # 컵(지름 60 mm, 높이 90 mm)을 base (0.40, 0.00) -> 중심 픽셀 (320, 240)에 합성
    # 반지름 0.030 m -> 픽셀 반지름 ~ 0.030 * 600 / 0.361 ≈ 50 px
    yy, xx = np.ogrid[:480, :640]
    mask_cup = ((xx - 320) ** 2 + (yy - 240) ** 2) <= 49 ** 2
    depth[mask_cup] = 0.55 - (floor_z + 0.090)  # 0.361 m

    gt = estimate_grasp_from_rgbd_click(
        depth_image_to_meters(depth),
        320,
        240,
        (fx, fy, cx, cy),
        T_base_cam,
        floor_z_m=floor_z,
        label="cup",
    )
    assert gt.grasp_ok is True, gt
    assert gt.source == "rgbd_click_pca2d"
    assert abs(gt.base_mm[0] - 400.0) < 4.0, gt.base_mm
    assert abs(gt.base_mm[1] - 0.0) < 4.0, gt.base_mm
    assert abs(gt.height_mm - 90.0) < 4.0, gt.height_mm
    # 원판의 5~95 퍼센타일은 0.782*D -> width_occlusion_scale=1.12 적용 시 ~52.5 mm
    assert 48.0 <= gt.width_mm <= 66.0, gt.width_mm

    # 30도 회전된 직사각형(120x60 mm, 높이 50 mm) 검증: 단축 폭 ~60 mm, 닫힘 각도 ~-60 deg
    depth_box = np.full((480, 640), depth_table, dtype=np.float32)
    z_box = 0.55 - (floor_z + 0.050)
    x_cam = (xx - cx) * z_box / fx
    y_cam = (yy - cy) * z_box / fy
    # optical +Y = -Y_base
    xb, yb = x_cam, -y_cam
    th = math.radians(30.0)
    u_rot = xb * math.cos(th) + yb * math.sin(th)
    v_rot = -xb * math.sin(th) + yb * math.cos(th)
    depth_box[(np.abs(u_rot) <= 0.060) & (np.abs(v_rot) <= 0.030)] = z_box
    gt_box = estimate_grasp_from_rgbd_click(
        depth_image_to_meters(depth_box),
        320,
        240,
        (fx, fy, cx, cy),
        T_base_cam,
        floor_z_m=floor_z,
        label="snack_box",
    )
    assert gt_box.grasp_ok is True, gt_box
    assert abs(gt_box.width_mm - 60.0) < 5.0, gt_box.width_mm
    assert abs(gt_box.angle_deg - (-60.0)) < 6.0, gt_box.angle_deg
    print(
        f"click_grasp_e2e.py --self-test OK "
        f"(cup: base={gt.base_mm}, W={gt.width_mm}mm, H={gt.height_mm}mm | "
        f"box: W={gt_box.width_mm}mm, yaw={gt_box.angle_deg}deg)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 GT-Free 클릭 파지점 + 태스크 E2E 대시보드")
    parser.add_argument("--self-test", action="store_true", help="합성 RGB-D 역투영+PCA 순수 자가 검증")
    parser.add_argument(
        "--perception",
        default="auto",
        choices=("auto", "remote_seg", "external_selected", "local_rgbd_pca"),
        help="인식 소스 모드 (기본: auto — 4060 PC 원격 모델 자동 감지 + 로컬 RGB-D 폴백)",
    )
    parser.add_argument("--rgb-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/aligned_depth_to_color/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--overlay-topic", default="/seg/overlay")
    parser.add_argument("--target-uv-topic", default="/seg/target_uv")
    parser.add_argument("--target-cloud-topic", default="/seg/target_cloud")
    parser.add_argument("--detections-topic", default="/seg/detections_3d")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return
    run_dashboard(args)


if __name__ == "__main__":
    main()
