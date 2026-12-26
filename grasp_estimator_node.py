#!/usr/bin/env python3
"""GT 미사용 RGB-D / 원격 세그멘테이션 파지점 추정 + 파지축 오버레이 ROS 2 노드.

단일 GUI 프로세스에서 인식·기하 연산을 분리해 로컬 노트북 또는 별도 GPU PC(예: 4060 컴퓨터)
어디에서나 독립 실행할 수 있는 Part 2 경량 파지 추정 노드입니다.

구독 토픽:
  - `/camera/color/image_raw` (`sensor_msgs/Image`)
  - `/camera/aligned_depth_to_color/image_raw` (`sensor_msgs/Image`)
  - `/camera/color/camera_info` (`sensor_msgs/CameraInfo`)
  - `/seg/target_uv` (`geometry_msgs/PointStamped`) — 단순 클릭·시선 픽셀 입력
  - `/cobot2/grasp_request` (`std_msgs/String` JSON) — 클릭/드래그 축 지정/수동 타깃/3D 좌표 질의
  - `/seg/target_cloud` (`sensor_msgs/PointCloud2`), `/seg/detections_3d` (`std_msgs/String`) — 원격 세그 연동

발행 토픽:
  - `/selected_object` (`std_msgs/String`, `GraspTarget` JSON)
  - `/cobot2/secondary_target` (`std_msgs/String`, 2차 목표/받침대 `GraspTarget` JSON)
  - `/cobot2/point_query_result` (`std_msgs/String`, 클릭 픽셀의 3D `base_mm` 역투영 응답)
  - `/cobot2/grasp_overlay` (`sensor_msgs/Image`, 파지 중심·닫힘축 화살표·손가락 패드 위치 오버레이)

사용 예:
  python3 grasp_estimator_node.py --self-test
  python3 grasp_estimator_node.py --ros-args -p perception_mode:=auto
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pca_2d.grasp_2d_pca import Pca2DConfig, estimate_grasp_2d_pca, normalize_pi_yaw
from robot_tasks import GraspTarget, load_zone_config


# ---------------------------------------------------------------------------
# 순수 RGB-D 역투영 · 8-연결 분리 · 드래그 파지축 · PCA 추정 · 오버레이 (GT 0%, ROS 비의존)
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


def backproject_pixel_to_base(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    patch_radius: int = 2,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.5,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """단일 클릭 픽셀 `(u, v)`의 5×5 중앙값 깊이를 `(p_cam_m, p_base_m)`로 역투영합니다."""
    h, w = depth_m.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return None
    patch = depth_m[
        max(0, v - patch_radius):min(h, v + patch_radius + 1),
        max(0, u - patch_radius):min(w, u + patch_radius + 1),
    ]
    valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size == 0:
        return None
    z_m = float(np.median(valid))
    p_cam = np.array([(u - cx) * z_m / fx, (v - cy) * z_m / fy, z_m], dtype=np.float64)
    p_base = (np.asarray(T_base_cam, dtype=np.float64) @ np.append(p_cam, 1.0))[:3]
    return p_cam, p_base


def compute_drag_grasp_base(
    depth_m: np.ndarray,
    u1: int,
    v1: int,
    u2: int,
    v2: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """영상 드래그 `(u1,v1)->(u2,v2)`에서 `base_link` XY `(중점_m, 닫힘축_deg, 드래그길이_mm)`를 계산."""
    if math.hypot(u2 - u1, v2 - v1) < 6.0:
        return None
    p1 = backproject_pixel_to_base(depth_m, u1, v1, intrinsics, T_base_cam)
    p2 = backproject_pixel_to_base(depth_m, u2, v2, intrinsics, T_base_cam)
    if p1 is None and p2 is None:
        return None
    fx, fy, cx, cy = intrinsics
    T = np.asarray(T_base_cam, dtype=np.float64)
    if p1 is not None:
        p1_cam, p1_base = p1
        z_ref = float(p1_cam[2])
    else:
        assert p2 is not None
        z_ref = float(p2[0][2])
        p1_cam = np.array([(u1 - cx) * z_ref / fx, (v1 - cy) * z_ref / fy, z_ref], dtype=np.float64)
        p1_base = (T @ np.append(p1_cam, 1.0))[:3]

    # 끝점에 직접 깊이가 있으면 사용하되, 배경(바닥)으로 튀면 시작점 깊이 평면으로 투영
    if p2 is not None and abs(float(p2[0][2]) - z_ref) <= 0.12:
        p2_base = p2[1]
    else:
        p2_cam = np.array([(u2 - cx) * z_ref / fx, (v2 - cy) * z_ref / fy, z_ref], dtype=np.float64)
        p2_base = (T @ np.append(p2_cam, 1.0))[:3]

    dxy = p2_base[:2] - p1_base[:2]
    dist_m = float(np.linalg.norm(dxy))
    if dist_m < 1e-4:
        return None
    mid_xy = (0.5 * float(p1_base[0] + p2_base[0]), 0.5 * float(p1_base[1] + p2_base[1]))
    yaw_deg = round(math.degrees(normalize_pi_yaw(math.atan2(float(dxy[1]), float(dxy[0])))), 1)
    span_mm = round(max(8.0, min(94.0, dist_m * 1000.0)), 1)
    return mid_xy, yaw_deg, span_mm


def compute_drag_yaw_base_deg(
    depth_m: np.ndarray,
    u1: int,
    v1: int,
    u2: int,
    v2: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
) -> Optional[float]:
    """영상 드래그 벡터 `(u1,v1)->(u2,v2)`를 `base_link` XY 평면의 닫힘축 각도(deg, [-90, 90])로 변환."""
    out = compute_drag_grasp_base(depth_m, u1, v1, u2, v2, intrinsics, T_base_cam)
    return None if out is None else out[1]


def _compute_side_obstacle_mm(
    all_roi_base: Optional[np.ndarray],
    pts_obj_base: np.ndarray,
    center_xy_m: np.ndarray,
    width_m: float,
    angle_deg: float,
    floor_z_m: float,
) -> float:
    """그리퍼 닫힘축(±u_close) 양옆의 손가락 진입 회랑에만 존재하는 인접 장애물 높이(mm)를 계산합니다."""
    if all_roi_base is None or all_roi_base.shape[0] == 0:
        return 0.0
    yaw = math.radians(float(angle_deg))
    u_close = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    u_orth = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)

    rel_obj = pts_obj_base[:, :2] - center_xy_m[None, :]
    obj_half_close = (
        float(np.percentile(np.abs(rel_obj @ u_close), 98.0))
        if rel_obj.shape[0] >= 5
        else width_m * 0.5
    )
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
    override_yaw_deg: Optional[float] = None,
    override_width_mm: Optional[float] = None,
    override_center_xy_m: Optional[Tuple[float, float]] = None,
    override_grasp_z_mm: Optional[float] = None,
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

    # 사용자가 드래그·수동 입력으로 중심/축/폭/높이를 지정한 경우 해당 수동 값을 최우선 유지
    manual_used = False
    if override_center_xy_m is not None:
        center_xy_m = np.array([float(override_center_xy_m[0]), float(override_center_xy_m[1])], dtype=np.float64)
        manual_used = True
    if override_yaw_deg is not None:
        angle_deg = float(math.degrees(normalize_pi_yaw(math.radians(float(override_yaw_deg)))))
        yaw_r = math.radians(angle_deg)
        u_close = np.array([math.cos(yaw_r), math.sin(yaw_r)], dtype=np.float64)
        proj_c = (pts[:, :2] - center_xy_m[None, :]) @ u_close
        if proj_c.size >= 8 and override_width_mm is None:
            span_manual = float(np.percentile(proj_c, 98.0) - np.percentile(proj_c, 2.0)) * 1000.0
            width_mm = max(6.0, min(94.0, span_manual))
        manual_used = True
    if override_width_mm is not None:
        width_mm = max(6.0, min(94.0, float(override_width_mm)))
        manual_used = True
    if manual_used and not source.startswith("manual"):
        source = f"manual_drag({source})"

    spot_base_m = np.array([float(center_xy_m[0]), float(center_xy_m[1]), z_top_m], dtype=np.float64)
    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64))
    spot_cam_m = (T_cam_base @ np.append(spot_base_m, 1.0))[:3]

    side_mm = _compute_side_obstacle_mm(
        all_roi_base, pts, center_xy_m, width_mm * 0.001, angle_deg, floor_z_m
    )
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
        grasp_z_mm=None if override_grasp_z_mm is None else round(float(override_grasp_z_mm), 1),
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
    override_yaw_deg: Optional[float] = None,
    override_width_mm: Optional[float] = None,
    override_center_xy_m: Optional[Tuple[float, float]] = None,
    override_grasp_z_mm: Optional[float] = None,
    pin_click_center: bool = False,
) -> GraspTarget:
    """클릭 픽셀 `(u, v)` + 실제 깊이 영상 + `CameraInfo` + `tf2`만으로 파지점을 계산합니다 (GT 0%).

    `pin_click_center=True`면 클릭한 지점 자체를 파지 중심으로 고정하고, `override_yaw_deg`를 주면
    사용자가 드래그·입력한 파지 닫힘축을 그대로 반영합니다.
    """
    h, w = depth_m.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return GraspTarget(grasp_ok=False, reason="클릭 좌표가 영상 범위 밖입니다.", name=label)

    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return GraspTarget(grasp_ok=False, reason="CameraInfo 내부 파라미터(fx, fy)가 유효하지 않습니다.", name=label)

    seed = backproject_pixel_to_base(
        depth_m, u, v, intrinsics, T_base_cam, min_depth_m=min_depth_m, max_depth_m=max_depth_m
    )
    if seed is None:
        return GraspTarget(
            grasp_ok=False,
            reason=f"클릭 지점({u},{v})에 유효한 깊이 값이 없습니다.",
            name=label,
            source="rgbd_click_pca2d",
        )
    _, p_seed_base = seed

    # 손목 장착 카메라 하단(v > 0.72*H) 근거리(< 0.27 m) 자가 RG2 픽셀 제외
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

    # 시드 높이 대역(±55 mm) 내 8-연결 컴포넌트로 클릭 물체만 분리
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
                med_xy = np.median(comp_pts[:, :2], axis=0)
                if float(np.max(np.linalg.norm(comp_pts[:, :2] - med_xy[None, :], axis=1))) > 0.14:
                    d_seed = np.linalg.norm(comp_pts[:, :2] - p_seed_base[None, :2], axis=1)
                    comp_pts = comp_pts[d_seed <= cluster_radius_m]
                if comp_pts.shape[0] >= 8:
                    cluster = comp_pts

    if cluster is None:
        pool = pts_above if pts_above.shape[0] >= 8 else pts_base
        dxy = np.linalg.norm(pool[:, :2] - p_seed_base[None, :2], axis=1)
        dz = np.abs(pool[:, 2] - p_seed_base[2])
        cluster = pool[(dxy <= cluster_radius_m) & (dz <= 0.12)]
        if cluster.shape[0] < 8:
            cluster = pool[dxy <= cluster_radius_m * 1.35]

    eff_center = override_center_xy_m
    if eff_center is None and pin_click_center:
        eff_center = (float(p_seed_base[0]), float(p_seed_base[1]))

    return estimate_grasp_from_cloud_base(
        cluster,
        T_base_cam,
        floor_z_m=floor_z_m,
        label=label,
        source="rgbd_click_pca2d",
        score=82.0,
        all_roi_base=pts_above if pts_above.shape[0] >= 8 else pts_base,
        override_yaw_deg=override_yaw_deg,
        override_width_mm=override_width_mm,
        override_center_xy_m=eff_center,
        override_grasp_z_mm=override_grasp_z_mm,
    )


def _project_base_to_px(
    p_base_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_cam_base: np.ndarray,
) -> Optional[Tuple[int, int]]:
    p_c = (T_cam_base @ np.append(p_base_m, 1.0))[:3]
    if p_c[2] <= 0.05:
        return None
    fx, fy, cx, cy = intrinsics
    u = int(round(p_c[0] * fx / p_c[2] + cx))
    v = int(round(p_c[1] * fy / p_c[2] + cy))
    return (u, v)


def render_grasp_overlay(
    rgb: np.ndarray,
    primary: Optional[GraspTarget],
    *,
    intrinsics: Optional[Tuple[float, float, float, float]] = None,
    T_base_cam: Optional[np.ndarray] = None,
    secondary: Optional[GraspTarget] = None,
    click_uv: Optional[Tuple[int, int]] = None,
    drag_uv: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """파지 중심, 그리퍼 닫힘축(양쪽 손가락 패드 위치), 2차 목표를 RGB 영상 위에 시각화합니다."""
    import cv2

    vis = rgb.copy()
    T_cam_base = np.linalg.inv(T_base_cam) if T_base_cam is not None else None

    # 1) 클릭 원점 & 드래그 화살표
    if click_uv is not None:
        cv2.circle(vis, click_uv, 5, (255, 230, 40), 2)
    if click_uv is not None and drag_uv is not None:
        cv2.arrowedLine(vis, click_uv, drag_uv, (255, 190, 0), 2, tipLength=0.22)

    # 2) 주 타깃 파지 중심 + 닫힘축 + 양쪽 RG2 손가락 패드 막대
    if primary is not None and primary.grasp_ok and primary.base_mm is not None and intrinsics is not None and T_cam_base is not None:
        c_m = np.asarray(primary.base_mm, dtype=np.float64) * 0.001
        c_px = _project_base_to_px(c_m, intrinsics, T_cam_base)
        yaw_r = math.radians(float(primary.angle_deg))
        u_close = np.array([math.cos(yaw_r), math.sin(yaw_r), 0.0], dtype=np.float64)
        u_orth = np.array([-math.sin(yaw_r), math.cos(yaw_r), 0.0], dtype=np.float64)
        half_w = max(0.015, float(primary.width_mm) * 0.0005)
        pad_half = 0.014  # RG2 손가락 패드 폭(시각 표시용)

        p_left = _project_base_to_px(c_m - u_close * half_w, intrinsics, T_cam_base)
        p_right = _project_base_to_px(c_m + u_close * half_w, intrinsics, T_cam_base)
        if p_left is not None and p_right is not None:
            cv2.line(vis, p_left, p_right, (0, 240, 120), 3)
            # 양쪽 손가락 패드 막대
            for sign in (-1.0, 1.0):
                jaw_c = c_m + sign * u_close * half_w
                j1 = _project_base_to_px(jaw_c - u_orth * pad_half, intrinsics, T_cam_base)
                j2 = _project_base_to_px(jaw_c + u_orth * pad_half, intrinsics, T_cam_base)
                if j1 is not None and j2 is not None:
                    cv2.line(vis, j1, j2, (0, 255, 200), 4)
        if c_px is not None:
            cv2.drawMarker(vis, c_px, (255, 60, 60), cv2.MARKER_CROSS, 18, 2)
            label_txt = (
                f"{primary.name} W={primary.width_mm:.0f} H={primary.height_mm:.0f} "
                f"yaw={primary.angle_deg:+.0f}deg"
            )
            cv2.putText(
                vis, label_txt, (max(8, c_px[0] - 80), max(22, c_px[1] - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3,
            )
            cv2.putText(
                vis, label_txt, (max(8, c_px[0] - 80), max(22, c_px[1] - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 255, 140), 1,
            )

    # 3) 2차 목표 / 임의 배치 지점 표시
    if secondary is not None and secondary.grasp_ok and secondary.base_mm is not None and intrinsics is not None and T_cam_base is not None:
        s_m = np.asarray(secondary.base_mm, dtype=np.float64) * 0.001
        s_px = _project_base_to_px(s_m, intrinsics, T_cam_base)
        if s_px is not None:
            cv2.drawMarker(vis, s_px, (60, 180, 255), cv2.MARKER_DIAMOND, 20, 2)
            cv2.putText(
                vis, f"DEST {secondary.name}", (max(8, s_px[0] - 40), min(vis.shape[0] - 10, s_px[1] + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 200, 255), 2,
            )

    return vis


# ---------------------------------------------------------------------------
# 독립 ROS 2 노드 (`GraspEstimatorNode`)
# ---------------------------------------------------------------------------

def _create_estimator_node():
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PointStamped
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2
    from std_msgs.msg import String
    import tf2_ros
    try:
        from vision_msgs.msg import Detection3DArray
    except Exception:
        Detection3DArray = None

    class GraspEstimatorNode(Node):
        def __init__(self):
            super().__init__("cobot2_grasp_estimator")
            self.cb = ReentrantCallbackGroup()
            self.declare_parameter("perception_mode", "auto")
            self.declare_parameter("zones_config", "")
            self.declare_parameter("rgb_topic", "/camera/color/image_raw")
            self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
            self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
            self.declare_parameter("target_uv_topic", "/seg/target_uv")
            self.declare_parameter("target_cloud_topic", "/seg/target_cloud")
            self.declare_parameter("detections_topic", "/seg/detections_3d")
            self.declare_parameter("selected_object_topic", "/selected_object")
            self.declare_parameter("overlay_topic", "/cobot2/grasp_overlay")
            self.declare_parameter("overlay_hz", 10.0)

            self.mode = str(self.get_parameter("perception_mode").value)
            zones_p = str(self.get_parameter("zones_config").value).strip()
            self.zone_cfg = load_zone_config(zones_p if zones_p else None)
            self.floor_z_m = float(self.zone_cfg.floor_z_mm) * 0.001

            self.bridge = CvBridge()
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

            self.lock = threading.Lock()
            self.latest_rgb: Optional[np.ndarray] = None
            self.latest_depth_m: Optional[np.ndarray] = None
            self.latest_info: Optional[Tuple[float, float, float, float]] = None
            self.latest_cam_frame: str = "camera_color_optical_frame"
            self.latest_seg_dets_3d: List[Tuple[np.ndarray, str, float]] = []
            self.primary_target: Optional[GraspTarget] = None
            self.secondary_target: Optional[GraspTarget] = None
            self.last_click_uv: Optional[Tuple[int, int]] = None
            self.last_drag_uv: Optional[Tuple[int, int]] = None
            self._pending_remote_meta: Optional[dict] = None

            self.sel_pub = self.create_publisher(
                String, str(self.get_parameter("selected_object_topic").value), 10
            )
            self.sec_pub = self.create_publisher(String, "/cobot2/secondary_target", 10)
            self.query_pub = self.create_publisher(String, "/cobot2/point_query_result", 10)
            self.overlay_pub = self.create_publisher(
                Image, str(self.get_parameter("overlay_topic").value), qos_profile_sensor_data
            )
            self.uv_fwd_pub = self.create_publisher(
                PointStamped, str(self.get_parameter("target_uv_topic").value), 10
            )

            self.create_subscription(
                Image, str(self.get_parameter("rgb_topic").value), self._on_rgb,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.create_subscription(
                Image, str(self.get_parameter("depth_topic").value), self._on_depth,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.create_subscription(
                CameraInfo, str(self.get_parameter("camera_info_topic").value), self._on_info,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.create_subscription(
                PointStamped, str(self.get_parameter("target_uv_topic").value), self._on_target_uv,
                10, callback_group=self.cb,
            )
            self.create_subscription(
                PointStamped, "/clicked_point", self._on_rviz_clicked_point,
                10, callback_group=self.cb,
            )
            self.create_subscription(
                String, "/cobot2/grasp_request", self._on_grasp_request,
                10, callback_group=self.cb,
            )
            self.create_subscription(
                PointCloud2, str(self.get_parameter("target_cloud_topic").value), self._on_seg_cloud,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            if Detection3DArray is not None:
                self.create_subscription(
                    Detection3DArray,
                    str(self.get_parameter("detections_topic").value),
                    self._on_seg_det3d,
                    qos_profile_sensor_data,
                    callback_group=self.cb,
                )

            hz = max(1.0, float(self.get_parameter("overlay_hz").value))
            self.create_timer(1.0 / hz, self._tick_overlay, callback_group=self.cb)
            self.get_logger().info(
                f"cobot2_grasp_estimator ready | mode={self.mode} floor_z={self.zone_cfg.floor_z_mm:.1f}mm"
            )

        def _lookup_T_base_cam(self, frame_id: str) -> Optional[np.ndarray]:
            src = frame_id.strip("/") or "camera_color_optical_frame"
            try:
                tf = self.tf_buffer.lookup_transform("base_link", src, rclpy.time.Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                T[:3, 3] = [t.x, t.y, t.z]
                return T
            except Exception:
                return None

        def _on_rgb(self, msg: Image) -> None:
            try:
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            except Exception:
                return
            with self.lock:
                self.latest_rgb = rgb

        def _on_depth(self, msg: Image) -> None:
            try:
                raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                dm = depth_image_to_meters(raw)
            except Exception:
                return
            with self.lock:
                self.latest_depth_m = dm

        def _on_info(self, msg: CameraInfo) -> None:
            intr = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
            with self.lock:
                self.latest_info = intr
                if msg.header.frame_id:
                    self.latest_cam_frame = msg.header.frame_id

        def _on_seg_det3d(self, msg) -> None:
            parsed: List[Tuple[np.ndarray, str, float]] = []
            for det in msg.detections:
                pos = det.bbox.center.position
                c = np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=np.float64)
                lbl = ""
                sc = 0.0
                if det.results:
                    hyp = det.results[0].hypothesis
                    lbl = str(hyp.class_id or "").strip()
                    sc = float(hyp.score)
                parsed.append((c, lbl, sc))
            with self.lock:
                self.latest_seg_dets_3d = parsed

        def _publish_target(self, target: GraspTarget, slot: str = "primary") -> None:
            out = String()
            out.data = json.dumps(target.to_dict(), ensure_ascii=False)
            with self.lock:
                if slot == "secondary":
                    self.secondary_target = target
                else:
                    self.primary_target = target
            if slot == "secondary":
                self.sec_pub.publish(out)
            else:
                self.sel_pub.publish(out)

        def _on_seg_cloud(self, msg: PointCloud2) -> None:
            if self.mode == "local_rgbd_pca":
                return
            now = time.monotonic()
            with self.lock:
                meta = self._pending_remote_meta
                if meta is None:
                    return
                dt = now - meta.get("t", 0.0)
                if dt > 3.5:
                    self._pending_remote_meta = None
                    return
                # 새 /seg/target_uv 전송 직전 프레임의 래치된 점군과 섞이지 않도록 최소 1프레임 대기
                if dt < 0.12:
                    return
                self._pending_remote_meta = None
                dets_3d = list(self.latest_seg_dets_3d)
                cam_frame = msg.header.frame_id or self.latest_cam_frame

            T_base_cam = self._lookup_T_base_cam(cam_frame)
            if T_base_cam is None:
                return
            pts_cam = pointcloud2_xyz_to_numpy(msg)
            if pts_cam.shape[0] < 8:
                return
            pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]
            label = meta.get("label") or "object"
            score = 85.0
            # Detection3DArray에서 점군 중심과 가장 가까운 객체의 클래스명·신뢰도 자동 매칭
            if dets_3d:
                cloud_c = np.median(pts_cam, axis=0)
                best_d, best_lbl, best_sc = 0.15, "", 0.0
                for c, lbl, sc in dets_3d:
                    d = float(np.linalg.norm(c - cloud_c))
                    if d < best_d and lbl:
                        best_d, best_lbl, best_sc = d, lbl, sc
                if best_lbl:
                    label = best_lbl
                    if best_sc > 0.0:
                        score = round(best_sc * 100.0, 1)
            gt = estimate_grasp_from_cloud_base(
                pts_base,
                T_base_cam,
                floor_z_m=self.floor_z_m,
                label=label,
                source="universal_seg_tools+pca2d",
                score=score,
                override_yaw_deg=meta.get("override_yaw_deg"),
                override_width_mm=meta.get("override_width_mm"),
            )
            self._publish_target(gt, slot=meta.get("slot", "primary"))

        def _on_target_uv(self, msg: PointStamped) -> None:
            # 외부 노드(시선 추적기 등)가 /seg/target_uv로 직접 발행한 경우 처리
            if msg.header.frame_id == "cobot2_estimator_self":
                return
            self._handle_click(
                u=int(round(msg.point.x)),
                v=int(round(msg.point.y)),
                slot="primary",
                label="object",
                forward_uv=False,
            )

        def _on_rviz_clicked_point(self, msg: PointStamped) -> None:
            """RViz2 'Publish Point'(/clicked_point)로 3D 점군 위의 원하는 높이(X, Y, Z)를 직접 파지점으로 설정."""
            src_frame = (msg.header.frame_id or "base_link").strip("/")
            pt = np.array([float(msg.point.x), float(msg.point.y), float(msg.point.z)], dtype=np.float64)
            if src_frame != "base_link":
                T_b_s = self._lookup_T_base_cam(src_frame)
                if T_b_s is None:
                    self.get_logger().warning(f"RViz /clicked_point TF 변환 실패: base_link <- {src_frame}")
                    return
                pt = (T_b_s @ np.append(pt, 1.0))[:3]
            x_mm, y_mm, z_mm = round(pt[0] * 1000.0, 1), round(pt[1] * 1000.0, 1), round(pt[2] * 1000.0, 1)
            with self.lock:
                prev = self.primary_target
            w_mm = prev.width_mm if (prev is not None and prev.grasp_ok) else 55.0
            yaw_deg = prev.angle_deg if (prev is not None and prev.grasp_ok) else 0.0
            h_mm = max(25.0, round(z_mm - self.zone_cfg.floor_z_mm + 20.0, 1))
            gt = GraspTarget(
                grasp_ok=True,
                name="rviz_point",
                stamp=time.time(),
                frame_id="base_link",
                base_mm=[x_mm, y_mm, max(z_mm, self.zone_cfg.floor_z_mm + 20.0)],
                grasp_z_mm=z_mm,
                height_mm=h_mm,
                width_mm=w_mm,
                angle_deg=yaw_deg,
                side_mm=0.0,
                score=100.0,
                source="manual_rviz_3d",
            )
            self._publish_target(gt, slot="primary")
            self.get_logger().info(f"RViz 3D 점 파지 설정: base=({x_mm}, {y_mm}, Zg={z_mm}) mm W={w_mm} yaw={yaw_deg}°")

        def _on_grasp_request(self, msg: String) -> None:
            try:
                req = json.loads(msg.data)
            except Exception as exc:
                self.get_logger().warning(f"grasp_request JSON 파싱 실패: {exc}")
                return
            kind = str(req.get("kind", "pick_click"))

            if kind == "clear":
                with self.lock:
                    self.primary_target = None
                    self.secondary_target = None
                    self.last_click_uv = None
                    self.last_drag_uv = None
                return

            if kind == "manual_target":
                slot = str(req.get("slot", "primary"))
                t_dict = req.get("target") or {}
                gt = GraspTarget.from_dict(t_dict)
                gt.stamp = time.time()
                if not gt.source:
                    gt.source = "manual_override"
                self._publish_target(gt, slot=slot)
                return

            if kind == "query_point":
                u, v = int(req.get("u", -1)), int(req.get("v", -1))
                with self.lock:
                    dm = self.latest_depth_m
                    intr = self.latest_info
                    cam_frame = self.latest_cam_frame
                T_base_cam = self._lookup_T_base_cam(cam_frame)
                res_payload: Dict[str, Any] = {
                    "request_id": req.get("request_id", ""),
                    "ok": False,
                    "u": u,
                    "v": v,
                }
                if dm is not None and intr is not None and T_base_cam is not None:
                    bp = backproject_pixel_to_base(dm, u, v, intr, T_base_cam)
                    if bp is not None:
                        p_cam, p_base = bp
                        res_payload.update(
                            {
                                "ok": True,
                                "camera_mm": [round(float(x) * 1000.0, 2) for x in p_cam],
                                "base_mm": [round(float(x) * 1000.0, 2) for x in p_base],
                            }
                        )
                out = String()
                out.data = json.dumps(res_payload, ensure_ascii=False)
                self.query_pub.publish(out)
                return

            # 기본: kind == "pick_click"
            u = int(req.get("u", -1))
            v = int(req.get("v", -1))
            drag_u = req.get("drag_u")
            drag_v = req.get("drag_v")
            self._handle_click(
                u=u,
                v=v,
                slot=str(req.get("slot", "primary")),
                label=str(req.get("label", "object") or "object"),
                drag_uv=(int(drag_u), int(drag_v)) if drag_u is not None and drag_v is not None else None,
                drag_defines_span=bool(req.get("drag_defines_span", True)),
                override_yaw_deg=req.get("override_yaw_deg"),
                override_width_mm=req.get("override_width_mm"),
                override_grasp_z_mm=req.get("override_grasp_z_mm"),
                pin_click_center=bool(req.get("pin_click_center", False)),
                forward_uv=True,
            )

        def _handle_click(
            self,
            *,
            u: int,
            v: int,
            slot: str,
            label: str,
            drag_uv: Optional[Tuple[int, int]] = None,
            drag_defines_span: bool = True,
            override_yaw_deg: Optional[float] = None,
            override_width_mm: Optional[float] = None,
            override_grasp_z_mm: Optional[float] = None,
            pin_click_center: bool = False,
            forward_uv: bool = True,
        ) -> None:
            with self.lock:
                dm = self.latest_depth_m
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
                self.last_click_uv = (u, v)
                self.last_drag_uv = drag_uv

            T_base_cam = self._lookup_T_base_cam(cam_frame)
            eff_yaw = override_yaw_deg
            eff_width = override_width_mm
            eff_center_xy: Optional[Tuple[float, float]] = None
            if drag_uv is not None and dm is not None and intr is not None and T_base_cam is not None:
                drag_res = compute_drag_grasp_base(dm, u, v, drag_uv[0], drag_uv[1], intr, T_base_cam)
                if drag_res is not None:
                    mid_xy, d_yaw, d_span_mm = drag_res
                    if eff_yaw is None:
                        eff_yaw = d_yaw
                    if drag_defines_span:
                        eff_center_xy = mid_xy
                        if eff_width is None:
                            eff_width = d_span_mm

            # 수동 드래그(중심+축+폭 직접 지정)가 아닐 때만 원격 universal_seg_tools에 UV 전달
            is_manual_drag = (drag_uv is not None) or (override_width_mm is not None) or (override_yaw_deg is not None)
            if forward_uv and self.mode in ("auto", "remote_seg") and not is_manual_drag:
                with self.lock:
                    self._pending_remote_meta = {
                        "t": time.monotonic(),
                        "slot": slot,
                        "label": label,
                        "override_yaw_deg": eff_yaw,
                        "override_width_mm": eff_width,
                    }
                pt = PointStamped()
                pt.header.stamp = self.get_clock().now().to_msg()
                pt.header.frame_id = "cobot2_estimator_self"
                pt.point.x = float(u)
                pt.point.y = float(v)
                self.uv_fwd_pub.publish(pt)

            if self.mode == "remote_seg" and not is_manual_drag:
                return

            if dm is None or intr is None or T_base_cam is None:
                gt = GraspTarget(
                    grasp_ok=False,
                    reason="깊이 영상·CameraInfo 또는 TF(base_link←camera)가 아직 수신되지 않았습니다.",
                    name=label,
                    source="rgbd_click_pca2d",
                )
                self._publish_target(gt, slot=slot)
                return

            gt = estimate_grasp_from_rgbd_click(
                dm,
                u,
                v,
                intr,
                T_base_cam,
                floor_z_m=self.floor_z_m,
                label=label,
                override_yaw_deg=eff_yaw,
                override_width_mm=eff_width,
                override_center_xy_m=eff_center_xy,
                override_grasp_z_mm=override_grasp_z_mm,
                pin_click_center=pin_click_center,
            )
            self._publish_target(gt, slot=slot)

        def _tick_overlay(self) -> None:
            with self.lock:
                rgb = self.latest_rgb
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
                primary = self.primary_target
                secondary = self.secondary_target
                c_uv = self.last_click_uv
                d_uv = self.last_drag_uv
            if rgb is None:
                return
            T_base_cam = self._lookup_T_base_cam(cam_frame)
            vis = render_grasp_overlay(
                rgb,
                primary,
                intrinsics=intr,
                T_base_cam=T_base_cam,
                secondary=secondary,
                click_uv=c_uv,
                drag_uv=d_uv,
            )
            try:
                out_msg = self.bridge.cv2_to_imgmsg(vis, encoding="rgb8")
                out_msg.header.stamp = self.get_clock().now().to_msg()
                out_msg.header.frame_id = cam_frame
                self.overlay_pub.publish(out_msg)
            except Exception:
                pass

    return GraspEstimatorNode()


def _self_test() -> None:
    T_base_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.40],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.55],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    fx = fy = 600.0
    cx, cy = 320.0, 240.0
    floor_z = 0.099
    depth_table = 0.55 - floor_z

    depth = np.full((480, 640), depth_table, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 49 ** 2] = 0.55 - (floor_z + 0.090)
    dm = depth_image_to_meters(depth)

    # 1) 기본 RGB-D PCA
    gt = estimate_grasp_from_rgbd_click(dm, 320, 240, (fx, fy, cx, cy), T_base_cam, floor_z_m=floor_z, label="cup")
    assert gt.grasp_ok and abs(gt.base_mm[0] - 400.0) < 4.0 and abs(gt.height_mm - 90.0) < 4.0

    # 2) 드래그 기반 수동 파지축: +u (+X_base), -v (+Y_base) 45도 드래그 -> +45 deg
    drag_yaw = compute_drag_yaw_base_deg(dm, 320, 240, 360, 200, (fx, fy, cx, cy), T_base_cam)
    assert drag_yaw is not None and abs(drag_yaw - 45.0) < 2.0, drag_yaw

    gt_manual = estimate_grasp_from_rgbd_click(
        dm, 320, 240, (fx, fy, cx, cy), T_base_cam, floor_z_m=floor_z, label="cup",
        override_yaw_deg=drag_yaw, pin_click_center=True,
    )
    assert gt_manual.grasp_ok and abs(gt_manual.angle_deg - 45.0) < 1.0
    assert gt_manual.source.startswith("manual_drag")

    # 3) 오버레이 렌더링 점검
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    vis = render_grasp_overlay(rgb, gt_manual, intrinsics=(fx, fy, cx, cy), T_base_cam=T_base_cam, click_uv=(320, 240), drag_uv=(360, 200))
    assert vis.shape == rgb.shape and int(vis.sum()) > 0
    print(f"grasp_estimator_node.py --self-test OK (drag_yaw={drag_yaw}deg, base={gt_manual.base_mm})")


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 GT-Free 파지점 추정 + 오버레이 ROS 2 노드")
    parser.add_argument("--self-test", action="store_true", help="순수 기하·드래그 축·오버레이 자가 검증")
    args, ros_args = parser.parse_known_args()
    if args.self_test:
        _self_test()
        return

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=ros_args)
    node = _create_estimator_node()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
