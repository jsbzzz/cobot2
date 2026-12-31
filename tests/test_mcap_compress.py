"""Unit tests for pure-Python helpers in `data_gen/mcap_compress.py`."""

from __future__ import annotations

import cv2
import numpy as np

from data_gen.mcap_compress import (
    RateGate,
    depth_32fc1_to_16uc1_mm,
    encode_rgb_to_jpeg,
    is_terminal_event,
    make_episode_bag_dir,
)


def test_rate_gate_throttles_and_resets_on_clock_jump():
    g = RateGate(10.0)
    assert g.should_emit(1_000_000_000) is True
    assert g.should_emit(1_050_000_000) is False
    assert g.should_emit(1_099_999_999) is False
    assert g.should_emit(1_100_000_000) is True
    # Clock moved backwards (sim reset) -> emit immediately
    assert g.should_emit(200_000_000) is True


def test_depth_32fc1_to_16uc1_mm_handles_invalid_and_clipping():
    d = np.array([[0.0, -0.5, float("nan")], [float("inf"), 0.3456, 80.0]], dtype=np.float32)
    mm = depth_32fc1_to_16uc1_mm(d)
    assert mm.dtype == np.uint16
    assert mm.tolist() == [[0, 0, 0], [0, 346, 65535]]


def test_encode_rgb_to_jpeg_preserves_color_order_and_resizes():
    # Solid orange-red RGB patch (R=240, G=80, B=20)
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[..., 0] = 240
    rgb[..., 1] = 80
    rgb[..., 2] = 20
    data = encode_rgb_to_jpeg(rgb, quality=92, size_wh=(80, 60))
    dec = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None
    assert dec.shape == (60, 80, 3)
    dec_rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    assert abs(float(dec_rgb[..., 0].mean()) - 240.0) < 6.0
    assert abs(float(dec_rgb[..., 1].mean()) - 80.0) < 6.0
    assert abs(float(dec_rgb[..., 2].mean()) - 20.0) < 6.0


def test_terminal_events_and_collision_free_dir(tmp_path):
    assert is_terminal_event("task_succeeded") is True
    assert is_terminal_event("TASK_FAILED") is True
    assert is_terminal_event("task_aborted") is True
    assert is_terminal_event("task_canceled") is True
    assert is_terminal_event("task_start") is False

    d1 = make_episode_bag_dir(tmp_path, "isaac e2e/test:1")
    d1.mkdir()
    d2 = make_episode_bag_dir(tmp_path, "isaac e2e/test:1")
    assert d1 != d2
    assert "/" not in d1.name and ":" not in d1.name
