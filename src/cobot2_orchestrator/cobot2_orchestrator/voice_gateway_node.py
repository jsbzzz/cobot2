"""Headless ROS 2 voice gateway node.

Parsing lives *inside* this node (`voice_parser.py`). Both live/topic text inputs
and the optional CLI injection service (`/voice/submit_utterance`) feed the exact
same internal parse-and-publish path, emitting ordered `cobot2_msgs/VoiceEvent`
messages on `/voice/events`.
"""

from __future__ import annotations

import threading
from typing import List, Optional

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from cobot2_msgs.msg import VoiceEvent
from cobot2_msgs.srv import SubmitUtterance

from .boundary_adapters import parse_legacy_voice_keyword_json
from .voice_audio import (
    LlmNormalizer,
    MicCaptureWorker,
    OpenAILlmNormalizer,
    UtteranceSegment,
    VoiceAudioConfig,
    create_default_transcriber,
)
from .voice_parser import KIND_COMMAND, ParsedVoiceEvent, parse_utterance


class VoiceGatewayNode(Node):
    """Decoupled headless voice event publisher + CLI input port."""

    def __init__(self) -> None:
        super().__init__("voice_gateway_node")

        self.declare_parameter("events_topic", "/voice/events")
        self.declare_parameter("text_input_topic", "/voice/text_input")
        self.declare_parameter("submit_service", "/voice/submit_utterance")
        self.declare_parameter("bridge_legacy_keyword_topic", True)
        self.declare_parameter("legacy_keyword_topic", "/voice/keyword")

        # 선택적 마이크 캡처·STT 설정 (기본 비활성: 마이크·API 키 없이 CLI/토픽 경로 100% 유지)
        self.declare_parameter("enable_mic", False)
        self.declare_parameter("mic_sample_rate_hz", 16000)
        self.declare_parameter("mic_rms_threshold", 0.015)
        self.declare_parameter("mic_end_silence_s", 0.70)
        self.declare_parameter("mic_min_speech_s", 0.35)
        self.declare_parameter("mic_max_utterance_s", 8.0)
        self.declare_parameter("mic_device", "")
        self.declare_parameter("stt_backend", "openai_whisper")
        self.declare_parameter("stt_model", "whisper-1")
        self.declare_parameter("stt_language", "ko")
        self.declare_parameter("stt_api_key_env", "OPENAI_API_KEY")
        self.declare_parameter("enable_llm_fallback", False)
        self.declare_parameter("llm_model", "gpt-4o-mini")

        events_topic = str(self.get_parameter("events_topic").value)
        text_topic = str(self.get_parameter("text_input_topic").value)
        submit_srv_name = str(self.get_parameter("submit_service").value)
        bridge_legacy = bool(self.get_parameter("bridge_legacy_keyword_topic").value)
        legacy_kw_topic = str(self.get_parameter("legacy_keyword_topic").value)

        self._lock = threading.Lock()
        self._utterance_seq: int = 0
        self._mic_worker: Optional[MicCaptureWorker] = None
        self._llm_normalizer: Optional[LlmNormalizer] = None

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

        self._init_optional_llm_fallback()
        self._init_optional_mic()

        self.get_logger().info(
            f"VoiceGatewayNode ready | out={events_topic} | cli_srv={submit_srv_name} "
            f"| text_in={text_topic} | legacy_kw={legacy_kw_topic if bridge_legacy else 'OFF'} "
            f"| mic={'ON' if self._mic_worker is not None else 'OFF'} "
            f"| llm_fallback={'ON' if self._llm_normalizer is not None else 'OFF'}"
        )

    def _init_optional_llm_fallback(self) -> None:
        if not bool(self.get_parameter("enable_llm_fallback").value):
            return
        llm_model = str(self.get_parameter("llm_model").value)
        api_key_env = str(self.get_parameter("stt_api_key_env").value)
        try:
            self._llm_normalizer = OpenAILlmNormalizer(model=llm_model, api_key_env=api_key_env)
        except Exception as exc:
            self.get_logger().warning(f"LLM 보조 정규화 비활성화(사유: {exc})")
            self._llm_normalizer = None

    def _init_optional_mic(self) -> None:
        if not bool(self.get_parameter("enable_mic").value):
            return
        cfg = VoiceAudioConfig(
            sample_rate_hz=int(self.get_parameter("mic_sample_rate_hz").value),
            rms_speech_threshold=float(self.get_parameter("mic_rms_threshold").value),
            end_silence_s=float(self.get_parameter("mic_end_silence_s").value),
            min_speech_s=float(self.get_parameter("mic_min_speech_s").value),
            max_utterance_s=float(self.get_parameter("mic_max_utterance_s").value),
            stt_model=str(self.get_parameter("stt_model").value),
            stt_language=str(self.get_parameter("stt_language").value),
            api_key_env=str(self.get_parameter("stt_api_key_env").value),
            device=str(self.get_parameter("mic_device").value).strip() or None,
        )
        backend = str(self.get_parameter("stt_backend").value)
        try:
            transcriber = create_default_transcriber(backend, cfg)
            worker = MicCaptureWorker(
                cfg,
                transcriber,
                on_transcript=self._on_mic_transcript,
                on_error=lambda msg: self.get_logger().warning(f"[mic] {msg}"),
            )
            worker.start(open_mic_device=True)
            self._mic_worker = worker
        except Exception as exc:
            self.get_logger().warning(
                f"마이크 STT 비활성화(CLI /voice/submit_utterance 경로는 정상 유지). 사유: {exc}"
            )
            self._mic_worker = None

    def _on_mic_transcript(self, text: str, seg: UtteranceSegment) -> None:
        self.get_logger().info(
            f"[mic] 전사 수신 ({seg.duration_s:.2f}s, peak_rms={seg.peak_rms:.3f}): '{text}'"
        )
        self._handle_transcript(text, source="mic_whisper")

    def _handle_transcript(self, text: str, source: str) -> tuple[int, List[ParsedVoiceEvent]]:
        """전사된 문장을 규칙 파서로 우선 처리하고, 명령 미매칭·옵션 활성 시에만 LLM 정규화를 거칩니다."""
        raw = str(text or "").strip()
        if not raw:
            return 0, []
        uid = self._next_utterance_id()
        events = parse_utterance(raw, utterance_id=uid, source=source)
        has_cmd = any(ev.kind == KIND_COMMAND for ev in events)
        if (not has_cmd) and self._llm_normalizer is not None:
            try:
                normalized = str(self._llm_normalizer.normalize(raw) or "").strip()
            except Exception as exc:
                self.get_logger().warning(f"LLM 보조 정규화 호출 실패: {type(exc).__name__}: {exc}")
                normalized = ""
            if normalized:
                norm_events = parse_utterance(normalized, utterance_id=uid, source=f"{source}_llm")
                if any(ev.kind == KIND_COMMAND for ev in norm_events):
                    self.get_logger().info(f"[utt#{uid}] LLM 보조 정규화 적용: '{raw}' -> '{normalized}'")
                    events = norm_events
        if events:
            self._emit_events(events)
            summary = " -> ".join(ev.short_label() for ev in events)
            self.get_logger().info(f"[utt#{uid} src={source}] '{raw}' => {summary}")
        return uid, events

    def destroy_node(self) -> bool:
        if self._mic_worker is not None:
            self._mic_worker.stop()
            self._mic_worker = None
        return super().destroy_node()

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
