#!/usr/bin/env python3
"""Standalone GPU HTTP server for SAM 2.1-s + Contact-GraspNet 6-DoF proposals.

Runs in the CUDA/Ultralytics/Contact-GraspNet venv (`~/venvs/rokey_venv/bin/python`) so
ROS 2 Jazzy evaluation/collection scripts never mix `torch`/`contact_graspnet_pytorch`
into `/usr/bin/python3`.

Endpoints:
  GET  /health  -> {"ok": true, "sam_model": ..., "cgn_ckpt": ..., "device": ...}
  POST /propose -> {rgb_b64, width, height, depth_f32_b64, intrinsics, u, v, T_base_cam}
                -> {ok, sam_ms, cgn_ms, mask_area_px, mask_b64, raw_count, candidates: [...]}
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from data_gen.cgn_6dof_teacher import estimate_grasp_width_from_points, panda_pose_to_cobot2_matrix


def _backproject_mask_points(
    depth_m: np.ndarray,
    mask_u8: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    z_min: float = 0.12,
    z_max: float = 2.0,
) -> np.ndarray:
    valid = (mask_u8 > 127) & np.isfinite(depth_m) & (depth_m > z_min) & (depth_m < z_max)
    vs, us = np.nonzero(valid)
    if len(us) == 0:
        return np.empty((0, 3), dtype=np.float32)
    z = depth_m[vs, us].astype(np.float32)
    x = ((us.astype(np.float32) - float(cx)) * z / float(fx))
    y = ((vs.astype(np.float32) - float(cy)) * z / float(fy))
    return np.stack([x, y, z], axis=1)


class _SamMixin:
    def _init_sam(self, sam_model_path: str, device: str) -> None:
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.sam_model_path = sam_model_path
        from ultralytics import SAM
        self.sam = SAM(sam_model_path)

    def segment_point(self, rgb_u8: np.ndarray, u: int, v: int) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        h, w = rgb_u8.shape[:2]
        u_c = max(0, min(w - 1, int(u)))
        v_c = max(0, min(h - 1, int(v)))
        rgb_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        results = self.sam.predict(rgb_bgr, points=[[u_c, v_c]], labels=[1], device=self.device, verbose=False)
        mask_out = np.zeros((h, w), dtype=np.uint8)
        if results and results[0].masks is not None and len(results[0].masks.data) > 0:
            masks_np = results[0].masks.data.detach().cpu().numpy()
            best_m = None
            best_rank = float("inf")
            for m_raw in masks_np:
                m = (m_raw > 0.5).astype(np.uint8)
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                area = int(m.sum())
                if area < 16:
                    continue
                contains = m[v_c, u_c] > 0
                ys, xs = np.nonzero(m)
                dist = float(np.hypot(xs.mean() - u_c, ys.mean() - v_c))
                rank = dist if contains else (1e5 + dist)
                if rank < best_rank:
                    best_rank = rank
                    best_m = (m * 255).astype(np.uint8)
            if best_m is not None:
                mask_out = best_m
        return mask_out, (time.perf_counter() - t0) * 1000.0


class SamCgnEngine(_SamMixin):
    backend = "cgn"

    def __init__(self, sam_model_path: str, cgn_ckpt_dir: str, device: str = "cuda:0") -> None:
        self._init_sam(sam_model_path, device)
        self.cgn_ckpt_dir = cgn_ckpt_dir

        from contact_graspnet_pytorch import config_utils
        from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator

        global_cfg = config_utils.load_config(cgn_ckpt_dir, batch_size=1)
        estimator = GraspEstimator(global_cfg)
        ckpt_root = Path(cgn_ckpt_dir)
        ckpt_file = ckpt_root / "checkpoints" / "model.pt"
        if not ckpt_file.is_file():
            ckpt_file = ckpt_root / "model.pt"
        target_dev = torch.device(self.device)
        estimator.device = target_dev
        estimator.model.to(target_dev)
        sd = torch.load(str(ckpt_file), map_location=target_dev, weights_only=False)
        state_dict = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        estimator.model.load_state_dict(state_dict)
        estimator.model.eval()
        self.estimator = estimator
        print(f"[PROPOSAL_SERVER] Ready | backend=cgn device={self.device} sam={sam_model_path} cgn={ckpt_file}", flush=True)

    def propose(self, payload: dict[str, Any]) -> dict[str, Any]:
        w = int(payload["width"])
        h = int(payload["height"])
        rgb = np.frombuffer(base64.b64decode(payload["rgb_b64"]), dtype=np.uint8).reshape(h, w, 3)
        depth_m = np.frombuffer(base64.b64decode(payload["depth_f32_b64"]), dtype=np.float32).reshape(h, w).copy()
        fx, fy, cx, cy = [float(x) for x in payload["intrinsics"]]
        u, v = int(payload["u"]), int(payload["v"])
        T_bc = np.asarray(payload["T_base_cam"], dtype=np.float64).reshape(4, 4)

        mask_u8, sam_ms = self.segment_point(rgb, u, v)
        mask_area = int(np.count_nonzero(mask_u8 > 127))
        mask_b64 = base64.b64encode(mask_u8.tobytes()).decode("ascii")
        if mask_area < 16:
            return {
                "ok": False,
                "reason": "SAM_EMPTY_MASK",
                "sam_ms": round(sam_ms, 1),
                "cgn_ms": 0.0,
                "mask_area_px": mask_area,
                "mask_b64": mask_b64,
                "raw_count": 0,
                "candidates": [],
            }

        t1 = time.perf_counter()
        cam_K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        segmap = np.where(mask_u8 > 127, 1, 0).astype(np.int32)
        depth_clean = np.where(np.isfinite(depth_m) & (depth_m > 0.08) & (depth_m < 2.5), depth_m, 0.0).astype(np.float32)
        pc_full, pc_segments, _ = self.estimator.extract_point_clouds(
            depth_clean, cam_K, segmap=segmap, rgb=None, skip_border_objects=False, z_range=(0.15, 2.0)
        )
        if 1 not in pc_segments or pc_segments[1].shape[0] < 8:
            return {
                "ok": False,
                "reason": "CGN_SPARSE_SEGMENT",
                "sam_ms": round(sam_ms, 1),
                "cgn_ms": round((time.perf_counter() - t1) * 1000.0, 1),
                "mask_area_px": mask_area,
                "mask_b64": mask_b64,
                "raw_count": 0,
                "candidates": [],
            }

        with torch.no_grad():
            pred_grasps_cam, pred_scores, contact_pts, gripper_openings = self.estimator.predict_scene_grasps(
                pc_full, pc_segments=pc_segments, local_regions=True, filter_grasps=True, forward_passes=1
            )
        cgn_ms = (time.perf_counter() - t1) * 1000.0
        grasps_cam = np.asarray(pred_grasps_cam.get(1, np.empty((0, 4, 4))), dtype=np.float64).reshape(-1, 4, 4)
        scores = np.asarray(pred_scores.get(1, np.empty((0,))), dtype=np.float64).reshape(-1)
        openings = (
            np.asarray(gripper_openings.get(1, np.empty((0,))), dtype=np.float64).reshape(-1)
            if isinstance(gripper_openings, dict) and 1 in gripper_openings
            else None
        )

        cands: list[dict[str, Any]] = []
        n = min(len(grasps_cam), len(scores))
        for i in range(n):
            T_cam_c2 = panda_pose_to_cobot2_matrix(grasps_cam[i], panda_grasp_depth_m=0.1034)
            T_base_c2 = T_bc @ T_cam_c2
            if not np.all(np.isfinite(T_base_c2)):
                continue
            w_m = float(openings[i]) if (openings is not None and i < len(openings)) else 0.055
            cands.append({
                "center_base_m": [round(float(v), 5) for v in T_base_c2[:3, 3]],
                "R_grasp_base": [[round(float(x), 5) for x in row] for row in T_base_c2[:3, :3]],
                "width_m": round(float(w_m), 4),
                "score": round(float(scores[i]), 4),
            })
        cands.sort(key=lambda x: x["score"], reverse=True)
        return {
            "ok": len(cands) > 0,
            "backend": self.backend,
            "reason": "" if cands else "CGN_ZERO_CANDIDATES",
            "sam_ms": round(sam_ms, 1),
            "cgn_ms": round(cgn_ms, 1),
            "mask_area_px": mask_area,
            "mask_b64": mask_b64,
            "raw_count": len(cands),
            "candidates": cands,
        }


class SamGraspGenEngine(_SamMixin):
    backend = "graspgen"

    def __init__(
        self,
        sam_model_path: str,
        graspgen_config: str,
        device: str = "cuda:0",
        num_grasps: int = 200,
        grasp_threshold: float = 0.4,
        topk_num_grasps: int = 60,
        gripper_depth_m: float = 0.10527,
    ) -> None:
        self._init_sam(sam_model_path, device)
        self.cgn_ckpt_dir = graspgen_config
        self.num_grasps = int(num_grasps)
        self.grasp_threshold = float(grasp_threshold)
        self.topk_num_grasps = int(topk_num_grasps)
        self.gripper_depth_m = float(gripper_depth_m)

        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg

        cfg = load_grasp_cfg(graspgen_config)
        self.sampler = GraspGenSampler(cfg)
        self._GraspGenSampler = GraspGenSampler
        # Warmup spconv/CUDA kernels on startup so first live request is ~60 ms instead of 6 s.
        rng = np.random.default_rng(0)
        dummy_pc = rng.uniform(-0.03, 0.03, size=(256, 3)).astype(np.float32)
        dummy_pc[:, 2] += 0.50
        try:
            self._GraspGenSampler.run_inference(
                dummy_pc, self.sampler, grasp_threshold=-1.0, num_grasps=32,
                topk_num_grasps=8, min_grasps=1, max_tries=1, remove_outliers=False,
            )
        except Exception as exc:
            print(f"[PROPOSAL_SERVER] GraspGen warmup warning: {exc}", flush=True)
        print(
            f"[PROPOSAL_SERVER] Ready | backend=graspgen device={self.device} "
            f"sam={sam_model_path} cfg={graspgen_config} depth={self.gripper_depth_m:.5f}m",
            flush=True,
        )

    def propose(self, payload: dict[str, Any]) -> dict[str, Any]:
        w = int(payload["width"])
        h = int(payload["height"])
        rgb = np.frombuffer(base64.b64decode(payload["rgb_b64"]), dtype=np.uint8).reshape(h, w, 3)
        depth_m = np.frombuffer(base64.b64decode(payload["depth_f32_b64"]), dtype=np.float32).reshape(h, w).copy()
        fx, fy, cx, cy = [float(x) for x in payload["intrinsics"]]
        u, v = int(payload["u"]), int(payload["v"])
        T_bc = np.asarray(payload["T_base_cam"], dtype=np.float64).reshape(4, 4)

        mask_u8, sam_ms = self.segment_point(rgb, u, v)
        mask_area = int(np.count_nonzero(mask_u8 > 127))
        mask_b64 = base64.b64encode(mask_u8.tobytes()).decode("ascii")
        if mask_area < 16:
            return {
                "ok": False,
                "backend": self.backend,
                "reason": "SAM_EMPTY_MASK",
                "sam_ms": round(sam_ms, 1),
                "cgn_ms": 0.0,
                "mask_area_px": mask_area,
                "mask_b64": mask_b64,
                "raw_count": 0,
                "candidates": [],
            }

        t1 = time.perf_counter()
        pc_obj_cam = _backproject_mask_points(depth_m, mask_u8, fx, fy, cx, cy)
        if pc_obj_cam.shape[0] < 16:
            return {
                "ok": False,
                "backend": self.backend,
                "reason": "GRASPGEN_SPARSE_SEGMENT",
                "sam_ms": round(sam_ms, 1),
                "cgn_ms": round((time.perf_counter() - t1) * 1000.0, 1),
                "mask_area_px": mask_area,
                "mask_b64": mask_b64,
                "raw_count": 0,
                "candidates": [],
            }

        use_outlier_rm = pc_obj_cam.shape[0] >= 128
        # Subsample dense SAM masks to 2048 pts (GraspGen training budget) so outlier removal + PTv3 stay ~60 ms.
        pc_infer = pc_obj_cam
        if pc_infer.shape[0] > 2048:
            idx = np.random.default_rng(0).choice(pc_infer.shape[0], size=2048, replace=False)
            pc_infer = pc_infer[idx]

        try:
            grasps_t, scores_t = self._GraspGenSampler.run_inference(
                pc_infer,
                self.sampler,
                grasp_threshold=self.grasp_threshold,
                num_grasps=self.num_grasps,
                topk_num_grasps=self.topk_num_grasps,
                min_grasps=16,
                max_tries=2,
                remove_outliers=use_outlier_rm,
            )
        except Exception as exc:
            print(f"[PROPOSAL_SERVER] GraspGen retry without outlier removal after: {exc}", flush=True)
            grasps_t, scores_t = self._GraspGenSampler.run_inference(
                pc_infer,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=self.num_grasps,
                topk_num_grasps=self.topk_num_grasps,
                min_grasps=1,
                max_tries=1,
                remove_outliers=False,
            )
        if len(grasps_t) == 0:
            # Fallback without threshold so downstream physical filter can still inspect top-K.
            grasps_t, scores_t = self._GraspGenSampler.run_inference(
                pc_infer,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=self.num_grasps,
                topk_num_grasps=self.topk_num_grasps,
                min_grasps=1,
                max_tries=1,
                remove_outliers=False,
            )
        cgn_ms = (time.perf_counter() - t1) * 1000.0
        grasps_cam = grasps_t.detach().cpu().numpy().astype(np.float64).reshape(-1, 4, 4) if len(grasps_t) else np.empty((0, 4, 4))
        scores = scores_t.detach().cpu().numpy().astype(np.float64).reshape(-1) if len(scores_t) else np.empty((0,))

        cands: list[dict[str, Any]] = []
        n = min(len(grasps_cam), len(scores))
        for i in range(n):
            T_cam_c2 = panda_pose_to_cobot2_matrix(grasps_cam[i], panda_grasp_depth_m=self.gripper_depth_m)
            T_base_c2 = T_bc @ T_cam_c2
            if not np.all(np.isfinite(T_base_c2)):
                continue
            w_m = estimate_grasp_width_from_points(pc_obj_cam, T_cam_c2)
            cands.append({
                "center_base_m": [round(float(v), 5) for v in T_base_c2[:3, 3]],
                "R_grasp_base": [[round(float(x), 5) for x in row] for row in T_base_c2[:3, :3]],
                "width_m": round(float(w_m), 4),
                "score": round(float(scores[i]), 4),
            })
        cands.sort(key=lambda x: x["score"], reverse=True)
        return {
            "ok": len(cands) > 0,
            "backend": self.backend,
            "reason": "" if cands else "GRASPGEN_ZERO_CANDIDATES",
            "sam_ms": round(sam_ms, 1),
            "cgn_ms": round(cgn_ms, 1),
            "mask_area_px": mask_area,
            "mask_b64": mask_b64,
            "raw_count": len(cands),
            "candidates": cands,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cgn", "graspgen"], default="cgn")
    parser.add_argument("--sam-model", required=True)
    parser.add_argument("--cgn-checkpoint-dir", default="")
    parser.add_argument("--graspgen-config", default="")
    parser.add_argument("--graspgen-num-grasps", type=int, default=200)
    parser.add_argument("--graspgen-threshold", type=float, default=0.4)
    parser.add_argument("--graspgen-topk", type=int, default=120)
    parser.add_argument("--graspgen-depth-m", type=float, default=0.10527)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=18767)
    args = parser.parse_args()

    if args.backend == "graspgen":
        if not args.graspgen_config:
            raise SystemExit("--graspgen-config is required when --backend graspgen")
        engine: Any = SamGraspGenEngine(
            args.sam_model,
            args.graspgen_config,
            device=args.device,
            num_grasps=args.graspgen_num_grasps,
            grasp_threshold=args.graspgen_threshold,
            topk_num_grasps=args.graspgen_topk,
            gripper_depth_m=args.graspgen_depth_m,
        )
    else:
        if not args.cgn_checkpoint_dir:
            raise SystemExit("--cgn-checkpoint-dir is required when --backend cgn")
        engine = SamCgnEngine(args.sam_model, args.cgn_checkpoint_dir, device=args.device)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {
                    "ok": True,
                    "backend": engine.backend,
                    "device": engine.device,
                    "sam_model": engine.sam_model_path,
                    "cgn_ckpt": engine.cgn_ckpt_dir,
                })
            else:
                self._send(404, {"ok": False})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if self.path == "/propose":
                try:
                    self._send(200, engine.propose(payload))
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self._send(500, {"ok": False, "reason": str(exc)})
            else:
                self._send(404, {"ok": False})

    srv = HTTPServer(("127.0.0.1", int(args.port)), Handler)
    print(f"[PROPOSAL_SERVER] Listening on http://127.0.0.1:{args.port} (backend={engine.backend})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
