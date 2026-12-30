#!/usr/bin/env python3
"""Export annotated side-by-side (`wrist | top`) H.264 MP4 videos from raw `.npz` episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np


def _write_mp4(frames_rgb: list[np.ndarray], out_path: Path, fps: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.2f}",
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames_rgb:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc == 0:
            return
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames_rgb:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()


def _annotate(wrist: np.ndarray, top: np.ndarray, header: str, footer: str) -> np.ndarray:
    canvas = np.concatenate([wrist, top], axis=1).copy()
    bar = np.zeros((42, canvas.shape[1], 3), dtype=np.uint8)
    bar[:] = (24, 28, 34)
    cv2.putText(bar, header, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
    cv2.putText(bar, footer, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (180, 210, 240), 1, cv2.LINE_AA)
    return np.concatenate([bar, canvas], axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=2, help="Max episodes exported per task")
    parser.add_argument("--stride", type=int, default=2, help="Frame stride (2 => 5 fps playback if raw is 10 fps -> 2x faster)")
    parser.add_argument("--fps", type=float, default=10.0, help="Output MP4 playback FPS")
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = raw_dir / "attempts.jsonl"
    saved_meta: dict[int, dict[str, Any]] = {}
    if attempts_path.is_file():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok") and int(r.get("episode_saved", -1)) >= 0:
                saved_meta[int(r["episode_saved"])] = r

    exported: list[str] = []
    by_task: dict[str, int] = {}
    for ep_path in sorted(raw_dir.glob("ep_*.npz")):
        ep_idx = int(ep_path.stem.split("_")[1])
        meta = saved_meta.get(ep_idx, {})
        task = str(meta.get("task", "unknown"))
        if by_task.get(task, 0) >= args.per_task:
            continue
        with np.load(ep_path, allow_pickle=False) as d:
            wrist = d["wrist_rgb"]
            top = d["top_rgb"]
            forces = d["ext_force"]
            env = d["env_state"][0]
            instr = str(d["task"].item())
        frames = []
        n = int(wrist.shape[0])
        for i in range(0, n, max(1, args.stride)):
            fn = float(np.linalg.norm(forces[i]))
            hdr = f"TRAIN {ep_path.stem} | {task} | {meta.get('object', '')} ({meta.get('grasp_style', '')} {meta.get('tilt_deg', '')}deg)"
            ftr = f"f={i}/{n} F={fn:.1f}N | {instr[:56]} | g=({env[3]:.2f},{env[4]:.2f},{env[5]:.2f})" if len(env) >= 7 else f"f={i}/{n} F={fn:.1f}N | {instr[:60]}"
            frames.append(_annotate(wrist[i], top[i], hdr, ftr))
        out_name = f"train_{ep_path.stem}_{task}_{meta.get('object', 'obj')}.mp4"
        out_path = out_dir / out_name
        _write_mp4(frames, out_path, args.fps)
        by_task[task] = by_task.get(task, 0) + 1
        exported.append(str(out_path))
        print(f"[VIDEO] {out_path.name} frames={len(frames)}", flush=True)

    print(f"[DONE] exported {len(exported)} videos -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
