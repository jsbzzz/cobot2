"""Pure-Python/OpenCV helpers for lightweight compressed episode MCAP recording.

Zero `rclpy` or `rosbag2_py` dependencies so rate gating, depth conversion, JPEG encoding, and
episode path generation can be unit-tested directly without ROS 2.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

TERMINAL_TASK_EVENTS: frozenset[str] = frozenset({
    "task_succeeded",
    "task_failed",
    "task_aborted",
    "task_canceled",
})


class RateGate:
    """Timestamp-based rate limiter supporting both wall-clock and simulated ROS time."""

    def __init__(self, fps: float) -> None:
        self.fps = float(fps)
        self._period_ns = int(round(1e9 / self.fps)) if self.fps > 0.0 else 0
        self._last_ns: int | None = None

    def reset(self) -> None:
        self._last_ns = None

    def should_emit(self, ts_ns: int) -> bool:
        t = int(ts_ns)
        if self._period_ns <= 0:
            self._last_ns = t
            return True
        if self._last_ns is None or t < self._last_ns:
            # First frame or clock jump backwards (e.g., sim reset): emit immediately.
            self._last_ns = t
            return True
        if (t - self._last_ns) >= self._period_ns:
            self._last_ns = t
            return True
        return False


def is_terminal_event(event_name: str) -> bool:
    return str(event_name).strip().lower() in TERMINAL_TASK_EVENTS


def make_episode_bag_dir(base_dir: Path, task_id: str) -> Path:
    """Create a collision-free `<stamp>_<task_id>` output directory path (does not mkdir)."""
    base = Path(base_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(task_id))[:48] or "ep"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = base / f"{stamp}_{safe_id}"
    idx = 1
    while cand.exists():
        cand = base / f"{stamp}_{safe_id}_{idx}"
        idx += 1
    return cand


def depth_32fc1_to_16uc1_mm(depth_m: np.ndarray, *, max_mm: int = 65535) -> np.ndarray:
    """Convert float32 depth in meters to lossless uint16 millimeters (invalid/<=0 -> 0)."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0)
    out = np.zeros(arr.shape, dtype=np.uint16)
    if np.any(valid):
        mm = np.rint(arr[valid] * 1000.0)
        out[valid] = np.clip(mm, 0.0, float(max_mm)).astype(np.uint16)
    return out


def encode_rgb_to_jpeg(
    rgb_u8: np.ndarray,
    *,
    quality: int = 90,
    size_wh: Tuple[int, int] = (0, 0),
) -> bytes:
    """Optionally resize an RGB uint8 image and encode it to JPEG bytes."""
    img = np.asarray(rgb_u8, dtype=np.uint8)
    tw, th = int(size_wh[0]), int(size_wh[1])
    if tw > 0 and th > 0 and (img.shape[1] != tw or img.shape[0] != th):
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    q = int(np.clip(int(quality), 10, 100))
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return buf.tobytes()
