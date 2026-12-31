#!/usr/bin/env python3
"""Lightweight compressed episode MCAP recorder aligned with `cobot2` `BagRecorder` schema.

Subscribes to the persistent `TaskEventPublisher` (`/cobot2/{episode_context,primitive_cmd,task_event}`),
`/rt_topic/*`, `/onrobot/*`, `/camera/color/camera_info`, and wrist camera (raw or compressed).
Unlike `BagRecorder(profile="train")` (which stores raw `1280x720` RGB + `32FC1` depth at full
camera rate, ~169 MB/s), this recorder:
  - throttles image/depth/camera_info recording to `--image-fps` (default 10 Hz),
  - JPEG-compresses RGB to `/camera/color/image_raw/compressed` (passthrough if already compressed),
  - optionally omits depth (`--depth-mode none`, default) or stores `16UC1 [mm]` (`--depth-mode 16uc1`),
  - enables MCAP `zstd_fast` chunk compression via `rosbag2_py.StorageOptions`.

Works identically on real hardware, Gazebo, and Isaac Sim with ZERO changes to `src/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import threading
import time
from typing import Any, Optional

import numpy as np

from data_gen.mcap_compress import (
    RateGate,
    depth_32fc1_to_16uc1_mm,
    encode_rgb_to_jpeg,
    is_terminal_event,
    make_episode_bag_dir,
)

STATE_TOPICS: dict[str, str] = {
    "/rt_topic/actual_tcp_position": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/actual_tcp_velocity": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/actual_joint_position": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/external_tcp_force": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/robot_state": "std_msgs/msg/Float64MultiArray",
    "/onrobot/status": "onrobot_rg_msgs/msg/OnRobotRGInput",
    "/onrobot_joint_states": "sensor_msgs/msg/JointState",
    "/cobot2/telemetry": "cobot2_msgs/msg/ArmTelemetry",
    "/cobot2/primary_target": "cobot2_msgs/msg/GraspTarget",
}

INTERNAL_TOPICS: dict[str, str] = {
    "/cobot2/episode_context": "std_msgs/msg/String",
    "/cobot2/primitive_cmd": "std_msgs/msg/String",
    "/cobot2/task_event": "std_msgs/msg/String",
}

WRIST_COMPRESSED_OUT = "/camera/color/image_raw/compressed"
DEPTH_OUT = "/camera/aligned_depth_to_color/image_raw"
CAM_INFO_TOPIC = "/camera/color/camera_info"


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024.0 * 1024.0)


def _decode_raw_rgb(msg: Any) -> Optional[np.ndarray]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    row_step = int(getattr(msg, "step", 0) or (msg.width * 3))
    if msg.encoding not in ("rgb8", "bgr8") or row_step < msg.width * 3:
        return None
    raw2d = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, row_step)
    img3 = raw2d[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        return img3
    import cv2

    return cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)


def _convert_depth_to_16uc1_msg(msg: Any, image_cls: Any) -> Optional[Any]:
    if not msg.data or msg.width == 0 or msg.height == 0:
        return None
    if msg.encoding == "16UC1":
        return msg
    if msg.encoding == "32FC1":
        row_step = int(getattr(msg, "step", 0) or (msg.width * 4))
        if row_step < msg.width * 4:
            return None
        raw2d = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, row_step)
        depth_m = np.frombuffer(raw2d[:, : msg.width * 4].tobytes(), dtype=np.float32).reshape(msg.height, msg.width)
        mm = depth_32fc1_to_16uc1_mm(depth_m)
        out = image_cls()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = "16UC1"
        out.is_bigendian = 0
        out.step = int(msg.width * 2)
        out.data = mm.tobytes()
        return out
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True, help="Directory where episode MCAP folders are created")
    parser.add_argument("--wrist-topic", default="/camera/color/image_raw", help="Raw Image or CompressedImage topic")
    parser.add_argument("--top-topic", default="", help="Optional overview/top RGB topic (compressed to <topic>/compressed)")
    parser.add_argument("--depth-mode", choices=("none", "16uc1"), default="none", help="Depth recording mode")
    parser.add_argument("--depth-topic", default=DEPTH_OUT)
    parser.add_argument("--image-fps", type=float, default=10.0, help="Max image/depth/camera_info recording rate [Hz]")
    parser.add_argument("--img-width", type=int, default=0, help="Optional RGB resize width (0 keeps native)")
    parser.add_argument("--img-height", type=int, default=0, help="Optional RGB resize height (0 keeps native)")
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--preset", choices=("zstd_fast", "none"), default="zstd_fast", help="MCAP chunk compression preset")
    parser.add_argument("--auto-split", action=argparse.BooleanOptionalAction, default=True, help="Open/close MCAP per task lifecycle")
    parser.add_argument("--max-episodes", type=int, default=0, help="Stop cleanly after N saved episodes (0 = unlimited)")
    args = parser.parse_args()

    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import serialize_message
    import rosbag2_py
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image

    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    size_wh = (int(args.img_width), int(args.img_height))
    wrist_is_compressed = args.wrist_topic.endswith("/compressed")
    top_is_compressed = bool(args.top_topic) and args.top_topic.endswith("/compressed")
    top_out_topic = (args.top_topic if top_is_compressed else f"{args.top_topic}/compressed") if args.top_topic else ""

    stop_flag = threading.Event()

    class EpisodeMcapRecorder(Node):
        def __init__(self) -> None:
            super().__init__("cobot2_compressed_mcap_recorder")
            self._lock = threading.Lock()
            self._writer: Optional[rosbag2_py.SequentialWriter] = None
            self._ep_dir: Optional[Path] = None
            self._ep_task_id = ""
            self._ep_start_ns = 0
            self._ep_last_ns = 0
            self._counts: dict[str, int] = {}
            self._cached_context_msg: Optional[Any] = None
            self._cached_cam_info: Optional[Any] = None
            self.episodes_saved = 0

            self._wrist_gate = RateGate(args.image_fps)
            self._top_gate = RateGate(args.image_fps)
            self._depth_gate = RateGate(args.image_fps)
            self._info_gate = RateGate(args.image_fps)

            self._topics_schema: dict[str, str] = {**STATE_TOPICS, **INTERNAL_TOPICS}
            self._topics_schema[WRIST_COMPRESSED_OUT] = "sensor_msgs/msg/CompressedImage"
            self._topics_schema[CAM_INFO_TOPIC] = "sensor_msgs/msg/CameraInfo"
            if top_out_topic:
                self._topics_schema[top_out_topic] = "sensor_msgs/msg/CompressedImage"
            if args.depth_mode == "16uc1":
                self._topics_schema[DEPTH_OUT] = "sensor_msgs/msg/Image"

            reliable = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
            for topic, type_str in {**STATE_TOPICS, **INTERNAL_TOPICS}.items():
                try:
                    cls = get_message(type_str)
                except Exception as exc:
                    self.get_logger().warning(f"Skipping unavailable msg type {topic} ({type_str}): {exc}")
                    self._topics_schema.pop(topic, None)
                    continue
                qos = qos_profile_sensor_data if topic == "/onrobot_joint_states" else reliable
                self.create_subscription(cls, topic, lambda m, t=topic: self._on_msg(t, m), qos)

            self.create_subscription(CameraInfo, CAM_INFO_TOPIC, self._on_cam_info, qos_profile_sensor_data)
            self.create_subscription(
                CompressedImage if wrist_is_compressed else Image,
                args.wrist_topic,
                self._on_wrist,
                qos_profile_sensor_data,
            )
            if args.top_topic:
                self.create_subscription(
                    CompressedImage if top_is_compressed else Image,
                    args.top_topic,
                    self._on_top,
                    qos_profile_sensor_data,
                )
            if args.depth_mode == "16uc1":
                self.create_subscription(Image, args.depth_topic, self._on_depth, qos_profile_sensor_data)

            if not args.auto_split:
                self._open_bag_locked("continuous")

            self.get_logger().info(
                f"ready | out={out_root} wrist={args.wrist_topic} image_fps={args.image_fps} "
                f"size={size_wh} jpeg_q={args.jpeg_quality} depth={args.depth_mode} preset={args.preset} "
                f"auto_split={args.auto_split}"
            )

        def _now_ns(self) -> int:
            ns = int(self.get_clock().now().nanoseconds)
            return ns if ns > 0 else time.time_ns()

        def _open_bag_locked(self, task_id: str) -> None:
            if self._writer is not None:
                return
            ep_dir = make_episode_bag_dir(out_root, task_id)
            writer = rosbag2_py.SequentialWriter()
            storage_opts = rosbag2_py.StorageOptions(
                uri=str(ep_dir),
                storage_id="mcap",
                storage_preset_profile="" if args.preset == "none" else args.preset,
            )
            conv_opts = rosbag2_py.ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            )
            writer.open(storage_opts, conv_opts)
            for idx, (tname, ttype) in enumerate(self._topics_schema.items()):
                writer.create_topic(
                    rosbag2_py.TopicMetadata(
                        id=idx, name=tname, type=ttype, serialization_format="cdr"
                    )
                )
            self._writer = writer
            self._ep_dir = ep_dir
            self._ep_task_id = task_id
            now_ns = self._now_ns()
            self._ep_start_ns = now_ns
            self._ep_last_ns = now_ns
            self._counts = {k: 0 for k in self._topics_schema}
            self._wrist_gate.reset()
            self._top_gate.reset()
            self._depth_gate.reset()
            self._info_gate.reset()
            if self._cached_context_msg is not None and "/cobot2/episode_context" in self._topics_schema:
                self._write_locked("/cobot2/episode_context", self._cached_context_msg, now_ns)
            if self._cached_cam_info is not None:
                self._write_locked(CAM_INFO_TOPIC, self._cached_cam_info, now_ns)
            self.get_logger().info(f"[OPEN] {ep_dir.name} (task_id={task_id})")

        def _write_locked(self, topic: str, msg: Any, ts_ns: int) -> None:
            if self._writer is None or topic not in self._topics_schema:
                return
            self._writer.write(topic, serialize_message(msg), int(ts_ns))
            self._counts[topic] = self._counts.get(topic, 0) + 1
            self._ep_last_ns = max(self._ep_last_ns, int(ts_ns))

        def _close_bag_locked(self, reason: str) -> None:
            if self._writer is None or self._ep_dir is None:
                return
            writer = self._writer
            ep_dir = self._ep_dir
            counts = dict(self._counts)
            dur_s = max(0.0, (self._ep_last_ns - self._ep_start_ns) * 1e-9)
            self._writer = None
            self._ep_dir = None
            self._counts = {}
            self._cached_context_msg = None
            if hasattr(writer, "close"):
                writer.close()
            size_mb = _dir_size_mb(ep_dir)
            self.episodes_saved += 1
            print(
                f"[CLOSED] {ep_dir.name} | reason={reason} dur={dur_s:.1f}s "
                f"total={sum(counts.values())} wrist={counts.get(WRIST_COMPRESSED_OUT, 0)} "
                f"depth={counts.get(DEPTH_OUT, 0)} size={size_mb:.2f}MB",
                flush=True,
            )
            if args.max_episodes > 0 and self.episodes_saved >= int(args.max_episodes):
                stop_flag.set()

        def _on_msg(self, topic: str, msg: Any) -> None:
            ts_ns = self._now_ns()
            with self._lock:
                if topic == "/cobot2/episode_context":
                    self._cached_context_msg = msg
                    if args.auto_split and self._writer is None:
                        try:
                            ctx = json.loads(msg.data)
                            tid = str(ctx.get("task_id", "ep"))
                        except Exception:
                            tid = "ep"
                        self._open_bag_locked(tid)
                        return  # already written from cache inside _open_bag_locked
                elif topic == "/cobot2/task_event":
                    ev_name = ""
                    tid = "ep"
                    try:
                        ev = json.loads(msg.data)
                        ev_name = str(ev.get("event", "")).strip().lower()
                        tid = str(ev.get("task_id", "ep"))
                    except Exception:
                        pass
                    if args.auto_split and ev_name == "task_start" and self._writer is None:
                        self._open_bag_locked(tid)
                    self._write_locked(topic, msg, ts_ns)
                    if args.auto_split and is_terminal_event(ev_name):
                        self._close_bag_locked(ev_name)
                    return
                self._write_locked(topic, msg, ts_ns)

        def _on_cam_info(self, msg: CameraInfo) -> None:
            ts_ns = self._now_ns()
            with self._lock:
                self._cached_cam_info = msg
                if self._writer is not None and self._info_gate.should_emit(ts_ns):
                    self._write_locked(CAM_INFO_TOPIC, msg, ts_ns)

        def _encode_to_compressed(self, msg: Any, already_compressed: bool) -> Optional[CompressedImage]:
            if already_compressed:
                return msg
            rgb = _decode_raw_rgb(msg)
            if rgb is None:
                return None
            jpeg = encode_rgb_to_jpeg(rgb, quality=args.jpeg_quality, size_wh=size_wh)
            out = CompressedImage()
            out.header = msg.header
            out.format = "jpeg"
            out.data = jpeg
            return out

        def _on_wrist(self, msg: Any) -> None:
            ts_ns = self._now_ns()
            with self._lock:
                if self._writer is None or not self._wrist_gate.should_emit(ts_ns):
                    return
            cmsg = self._encode_to_compressed(msg, wrist_is_compressed)
            if cmsg is None:
                return
            with self._lock:
                self._write_locked(WRIST_COMPRESSED_OUT, cmsg, ts_ns)

        def _on_top(self, msg: Any) -> None:
            ts_ns = self._now_ns()
            with self._lock:
                if self._writer is None or not self._top_gate.should_emit(ts_ns):
                    return
            cmsg = self._encode_to_compressed(msg, top_is_compressed)
            if cmsg is None:
                return
            with self._lock:
                self._write_locked(top_out_topic, cmsg, ts_ns)

        def _on_depth(self, msg: Image) -> None:
            ts_ns = self._now_ns()
            with self._lock:
                if self._writer is None or not self._depth_gate.should_emit(ts_ns):
                    return
            dmsg = _convert_depth_to_16uc1_msg(msg, Image)
            if dmsg is None:
                return
            with self._lock:
                self._write_locked(DEPTH_OUT, dmsg, ts_ns)

        def close_active(self, reason: str = "shutdown") -> None:
            with self._lock:
                self._close_bag_locked(reason)

    def _on_sig(_sig, _frame) -> None:
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    rclpy.init()
    node = EpisodeMcapRecorder()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_th = threading.Thread(target=executor.spin, daemon=True)
    spin_th.start()
    try:
        while not stop_flag.is_set():
            time.sleep(0.1)
    finally:
        node.close_active("shutdown")
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
