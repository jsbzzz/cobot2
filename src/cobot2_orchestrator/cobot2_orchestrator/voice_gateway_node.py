"""Headless ROS 2 voice gateway node.

Parsing lives *inside* this node (`voice_parser.py`). Both live/topic text inputs
and the optional CLI injection service (`/voice/submit_utterance`) feed the exact
same internal parse-and-publish path, emitting ordered `cobot2_msgs/VoiceEvent`
messages on `/voice/events`.
"""

from __future__ import annotations

import threading
from typing import List

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from cobot2_msgs.msg import VoiceEvent
from cobot2_msgs.srv import SubmitUtterance

from .boundary_adapters import parse_legacy_voice_keyword_json
from .voice_parser import ParsedVoiceEvent, parse_utterance


class VoiceGatewayNode(Node):
    """Decoupled headless voice event publisher + CLI input port."""

    def __init__(self) -> None:
        super().__init__("voice_gateway_node")

        self.declare_parameter("events_topic", "/voice/events")
        self.declare_parameter("text_input_topic", "/voice/text_input")
        self.declare_parameter("submit_service", "/voice/submit_utterance")
        self.declare_parameter("bridge_legacy_keyword_topic", True)
        self.declare_parameter("legacy_keyword_topic", "/voice/keyword")

        events_topic = str(self.get_parameter("events_topic").value)
        text_topic = str(self.get_parameter("text_input_topic").value)
        submit_srv_name = str(self.get_parameter("submit_service").value)
        bridge_legacy = bool(self.get_parameter("bridge_legacy_keyword_topic").value)
        legacy_kw_topic = str(self.get_parameter("legacy_keyword_topic").value)

        self._lock = threading.Lock()
        self._utterance_seq: int = 0

        self._cb_in = MutuallyExclusiveCallbackGroup()
        self._cb_srv = MutuallyExclusiveCallbackGroup()

        self._pub_events = self.create_publisher(VoiceEvent, events_topic, 30)
        self.create_subscription(String, text_topic, self._on_text_input, 10, callback_group=self._cb_in)
        self.create_service(
            SubmitUtterance, submit_srv_name, self._srv_submit_utterance, callback_group=self._cb_srv
        )
        if bridge_legacy:
            self.create_subscription(
                String, legacy_kw_topic, self._on_legacy_keyword, 10, callback_group=self._cb_in
            )

        self.get_logger().info(
            f"VoiceGatewayNode ready | out={events_topic} | cli_srv={submit_srv_name} "
            f"| text_in={text_topic} | legacy_kw={legacy_kw_topic if bridge_legacy else 'OFF'}"
        )

    def _next_utterance_id(self) -> int:
        with self._lock:
            self._utterance_seq += 1
            return self._utterance_seq

    def _emit_events(self, events: List[ParsedVoiceEvent]) -> None:
        stamp = self.get_clock().now().to_msg()
        for ev in events:
            msg = VoiceEvent()
            msg.header.stamp = stamp
            msg.header.frame_id = ""
            msg.utterance_id = int(ev.utterance_id)
            msg.seq = int(ev.seq)
            msg.kind = int(ev.kind)
            msg.is_deictic = bool(ev.is_deictic)
            msg.role = str(ev.role)
            msg.canonical = str(ev.canonical)
            msg.raw_text = str(ev.raw_text)
            msg.source = str(ev.source)
            self._pub_events.publish(msg)

    def _process_text(self, text: str, source: str) -> tuple[int, List[ParsedVoiceEvent]]:
        uid = self._next_utterance_id()
        events = parse_utterance(text, utterance_id=uid, source=source)
        if events:
            self._emit_events(events)
            summary = " -> ".join(ev.short_label() for ev in events)
            self.get_logger().info(f"[utt#{uid} src={source}] '{text}' => {summary}")
        return uid, events

    def _on_text_input(self, msg: String) -> None:
        text = str(msg.data or "").strip()
        if not text:
            return
        self._process_text(text, source="text_topic")

    def _on_legacy_keyword(self, msg: String) -> None:
        uid = self._next_utterance_id()
        events, err = parse_legacy_voice_keyword_json(msg.data, utterance_id=uid)
        if err:
            self.get_logger().warning(f"Ignored invalid legacy /voice/keyword payload: {err}")
            return
        if events:
            self._emit_events(events)
            self.get_logger().info(
                f"[utt#{uid} src=legacy_voice] => {' -> '.join(ev.short_label() for ev in events)}"
            )

    def _srv_submit_utterance(
        self, req: SubmitUtterance.Request, res: SubmitUtterance.Response
    ) -> SubmitUtterance.Response:
        text = str(req.text or "").strip()
        if not text:
            res.accepted = False
            res.utterance_id = 0
            res.event_count = 0
            res.summary = ""
            res.message = "Empty utterance text."
            return res

        source = str(req.source or "").strip() or "cli_service"
        uid, events = self._process_text(text, source=source)
        res.accepted = bool(events)
        res.utterance_id = int(uid)
        res.event_count = len(events)
        res.summary = " -> ".join(ev.short_label() for ev in events)
        res.message = "Parsed and published on /voice/events." if events else "No events parsed."
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VoiceGatewayNode()
    ex = MultiThreadedExecutor(num_threads=2)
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
