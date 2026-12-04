"""Small Pipecat processors used by the voice runtime pipeline."""

from dataclasses import replace
import json
import re
import time
from pathlib import Path

import numpy as np
from pipecat.audio.utils import calculate_audio_volume
from pipecat.audio.volume import VOLUME_WINDOW_SECS
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from loguru import logger

from runtime.recorder import SessionRecorder
from runtime.text_utils import _clean_transcript_text, _normalize_transcript_text
from runtime.sentry import capture_browser_error
from runtime.voice_stage import VoiceStage


RUNTIME_DEBUG_DIR = Path("/tmp/voice-runtime-audio")


class AgentTurnCoordinator:
    """Keeps browser transcript turn IDs stable from TTS preview through final."""

    def __init__(self):
        self._current_turn_id = 0
        self._preview_turn_id: int | None = None

    def start_preview_turn(self) -> int:
        self._current_turn_id += 1
        self._preview_turn_id = self._current_turn_id
        return self._current_turn_id

    def start_audio_turn(self) -> int:
        if self._preview_turn_id is not None:
            turn_id = self._preview_turn_id
            self._preview_turn_id = None
            return turn_id
        self._current_turn_id += 1
        return self._current_turn_id

    def clear_preview_turn(self) -> None:
        self._preview_turn_id = None


class AudioInputDebugProcessor(FrameProcessor):
    """Logs inbound mic-audio levels so dead-mic sessions are diagnosable.

    "Voice not picked up" sessions have two very different causes the logs
    could not previously distinguish: the browser delivering a silent audio
    track (mic/permission/unmute problem on the client) versus real speech
    arriving below the Silero VAD volume gate (``min_volume`` tuning problem
    in the runtime). This taps the raw audio straight off the input transport
    and periodically logs peak/RMS plus the same EBU-R128 volume measure the
    VAD gate compares against ``min_volume``. Levels only — no speech content
    is captured. Reading a session's lines:

      no "inbound audio" lines at all  -> no mic frames reached the runtime
      peak~0.000, vad_volume max ~0    -> track connected but digitally silent
      vad_volume max < min_volume      -> speech present but gated by VAD
      vad_volume max >= min_volume     -> input healthy; look downstream (STT)
    """

    SUMMARY_INTERVAL_SECS = 5.0
    # VAD-comparable volume is computed over sub-chunks the length of the VAD's
    # own loudness window, so a short utterance inside an otherwise quiet
    # window still shows its true loudness instead of being averaged away.
    VOLUME_CHUNK_SECS = VOLUME_WINDOW_SECS

    def __init__(self, session_id: str, *, min_volume: float, confidence: float):
        super().__init__()
        self._session_id = session_id
        self._min_volume = min_volume
        self._confidence = confidence
        self._started_at = time.monotonic()
        self._first_frame_logged = False
        self._window_frames = 0
        self._window_audio = bytearray()
        self._sample_rate = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            try:
                self._observe(frame)
            except Exception as exc:  # noqa: BLE001 - telemetry must not break the call
                logger.exception(
                    "Pipecat session {} inbound audio debug failed: {}",
                    self._session_id,
                    exc,
                )
        await self.push_frame(frame, direction)

    def _observe(self, frame: InputAudioRawFrame) -> None:
        self._sample_rate = frame.sample_rate or self._sample_rate
        if not self._first_frame_logged:
            self._first_frame_logged = True
            logger.info(
                "Pipecat session {} inbound mic audio flowing: first frame {:.2f}s "
                "after pipeline start (sample_rate={} channels={})",
                self._session_id,
                time.monotonic() - self._started_at,
                frame.sample_rate,
                frame.num_channels,
            )
        self._window_frames += 1
        self._window_audio.extend(frame.audio)
        # Windows are measured in audio time, not wall-clock: every summary
        # line covers the same amount of actual microphone signal.
        window_secs = len(self._window_audio) / 2 / self._sample_rate
        if window_secs >= self.SUMMARY_INTERVAL_SECS:
            self._log_window(window_secs)
            self._window_frames = 0
            self._window_audio = bytearray()

    def _log_window(self, elapsed: float) -> None:
        samples = np.frombuffer(bytes(self._window_audio), dtype=np.int16)
        if samples.size == 0 or not self._sample_rate:
            return
        peak = float(np.abs(samples.astype(np.int32)).max()) / 32768.0
        rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64))))) / 32768.0
        chunk_bytes = max(2, int(self._sample_rate * self.VOLUME_CHUNK_SECS) * 2)
        volumes = [
            calculate_audio_volume(chunk, self._sample_rate)
            for offset in range(0, len(self._window_audio), chunk_bytes)
            if len(chunk := bytes(self._window_audio[offset : offset + chunk_bytes]))
            >= chunk_bytes
        ]
        vol_max = max(volumes, default=0.0)
        above_gate = sum(1 for volume in volumes if volume >= self._min_volume)
        logger.info(
            "Pipecat session {} inbound audio last {:.1f}s: frames={} peak={:.3f} "
            "rms={:.4f} vad_volume max={:.2f} chunks_above_gate={}/{} "
            "(gate: min_volume={} confidence={})",
            self._session_id,
            elapsed,
            self._window_frames,
            peak,
            rms,
            vol_max,
            above_gate,
            len(volumes),
            self._min_volume,
            self._confidence,
        )


class BrowserEventProcessor(FrameProcessor):
    """Repackages pipeline events into browser messages.

    Pipecat's output transport only hands audio, ``InterruptionFrame`` and
    ``OutputTransportMessage`` frames to the serializer. Speaking/listening
    state and transcripts are plain frames that would otherwise never reach
    the browser, so this processor (placed right before ``transport.output()``)
    mirrors them as ``OutputTransportMessageUrgentFrame`` and records the
    transcript for the Django callback. Every original frame is forwarded
    untouched.
    """

    def __init__(
        self,
        recorder: SessionRecorder,
        turn_coordinator: AgentTurnCoordinator,
    ):
        super().__init__()
        self._recorder = recorder
        self._turn_coordinator = turn_coordinator
        self._agent_parts: list[str] = []
        self._agent_preview_parts: list[str] = []
        self._agent_preview_context_id: str | None = None
        self._agent_context_id: str | None = None
        self._agent_turn_id = 0
        # Context ids alone cannot mark a new reply: Gemini Live sends none.
        self._agent_turn_open = False
        self._agent_audio_started = False
        self._agent_expects_llm_end = False

    async def _emit(self, message: dict) -> None:
        await self.push_frame(
            OutputTransportMessageUrgentFrame(message=message),
            FrameDirection.DOWNSTREAM,
        )

    async def _emit_agent_preview(self, parts: list[str]) -> None:
        agent_text = _normalize_transcript_text(parts)
        if not agent_text:
            return
        logger.info(
            "[transcript] PREVIEW turn={} ctx={} text={!r}",
            self._agent_turn_id,
            self._agent_preview_context_id,
            agent_text[:90],
        )
        await self._emit(
            {
                "type": "transcript_update",
                "role": "agent",
                "message": agent_text,
                "content": agent_text,
                "turnId": self._agent_turn_id,
                "timeInCallSecs": self._recorder.duration_seconds(),
                "isFinal": False,
            }
        )

    async def _finalize_agent_turn(self) -> None:
        agent_text = _normalize_transcript_text(self._agent_parts)
        if agent_text:
            logger.info(
                "Pipecat session {} agent transcript FINAL turn={} chars={} text={!r}",
                self._recorder.session_id,
                self._agent_turn_id,
                len(agent_text),
                agent_text[:90],
            )
            entry = self._recorder.add_transcript("agent", agent_text)
            await self._emit(
                {
                    "type": "transcript_update",
                    "role": "agent",
                    "message": entry["message"],
                    "content": entry["message"],
                    "timeInCallSecs": entry["timeInCallSecs"],
                    "turnId": self._agent_turn_id,
                    "isFinal": True,
                }
            )
        # Text generation ending is not audio playback ending. The output
        # transport reports BotStoppedSpeakingFrame after its audio drains.
        self._agent_parts = []
        self._agent_preview_parts = []
        self._agent_preview_context_id = None
        self._agent_context_id = None
        self._agent_turn_open = False
        self._agent_audio_started = False
        self._agent_expects_llm_end = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._agent_expects_llm_end = True

        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._emit({"type": "speaking", "isSpeaking": True})

        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._emit({"type": "speaking", "isSpeaking": False})
            self._recorder.health_event("agent_output_stopped")

        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._finalize_agent_turn()

        elif isinstance(frame, InterruptionFrame):
            # The browser needs an explicit data-channel interrupt signal on
            # barge-in: it clears the pending-reply UI state, and on the HTTP
            # WAV fallback transport it also stops queued/playing utterances
            # (the WebRTC audio track is cut by the transport itself).
            await self._emit({"type": "interrupt"})
            await self._emit({"type": "speaking", "isSpeaking": False})
            await self._emit({"type": "processing", "isProcessing": False})
            self._agent_audio_started = False
            self._agent_parts.clear()
            self._agent_preview_parts.clear()
            self._agent_preview_context_id = None
            self._agent_context_id = None
            self._agent_turn_open = False
            self._agent_expects_llm_end = False
            self._turn_coordinator.clear_preview_turn()

        elif isinstance(frame, UserStartedSpeakingFrame):
            logger.info(
                "Pipecat session {} VAD user_started_speaking",
                self._recorder.session_id,
            )
            await self._emit({"type": "interrupt"})
            await self._emit({"type": "listening", "isListening": True})

        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.info(
                "Pipecat session {} VAD user_stopped_speaking",
                self._recorder.session_id,
            )
            await self._emit({"type": "listening", "isListening": False})

        elif isinstance(frame, TTSStartedFrame):
            is_new_context = not self._agent_turn_open or frame.context_id != self._agent_context_id
            if is_new_context:
                self._agent_turn_open = True
                self._agent_context_id = frame.context_id
                self._agent_turn_id = self._turn_coordinator.start_audio_turn()
                self._agent_parts = []
                self._agent_audio_started = False
                self._agent_preview_parts = []
                self._agent_preview_context_id = frame.context_id
            logger.info(
                "Pipecat session {} TTS_STARTED turn={} ctx={} new_context={}",
                self._recorder.session_id,
                self._agent_turn_id,
                frame.context_id,
                is_new_context,
            )

        elif isinstance(frame, OutputAudioRawFrame) and not self._agent_audio_started:
            self._agent_audio_started = True
            self._recorder.mark_agent_audio_queued()
            logger.info(
                "Pipecat session {} AGENT_AUDIO_STARTED turn={}",
                self._recorder.session_id,
                self._agent_turn_id,
            )
            await self._emit_agent_preview(
                self._agent_parts if self._agent_parts else self._agent_preview_parts
            )
            self._recorder.mark_runtime_started()
            await self._emit({"type": "processing", "isProcessing": False})
            await self._emit({"type": "speaking", "isSpeaking": True})
            await self._emit({"type": "agent_audio_started", "turnId": self._agent_turn_id})

        elif isinstance(frame, TTSTextFrame):
            if self._agent_turn_id == 0:
                self._agent_turn_id = self._turn_coordinator.start_audio_turn()
            self._agent_parts.append(frame.text)
            if self._agent_audio_started:
                await self._emit_agent_preview(self._agent_parts)

        elif isinstance(frame, AggregatedTextFrame):
            if frame.context_id != self._agent_preview_context_id:
                self._agent_preview_parts = []
                self._agent_preview_context_id = frame.context_id
                self._turn_coordinator.start_preview_turn()
            self._agent_preview_parts.append(frame.text)

        elif isinstance(frame, TTSStoppedFrame):
            if not self._agent_expects_llm_end:
                await self._finalize_agent_turn()

        elif isinstance(frame, ErrorFrame):
            capture_browser_error(frame.error, fatal=frame.fatal)
            await self._emit(
                {
                    "type": "error",
                    "error": frame.error,
                    "isFatal": frame.fatal,
                }
            )

        # Note: user TranscriptionFrame is handled by UserTranscriptProcessor
        # (placed right after STT) because the user-context aggregator
        # consumes it before it could ever reach this processor.

        await self.push_frame(frame, direction)


class UserTranscriptProcessor(FrameProcessor):
    """Mirrors the student's final transcription to the browser.

    Placed immediately after STT and before the user-context aggregator,
    because that aggregator consumes ``TranscriptionFrame`` to build LLM
    context and does not forward it downstream - so it would otherwise
    never reach ``BrowserEventProcessor`` and the student's words would be
    missing from the live transcript. The emitted message frame travels
    downstream to the output transport and is serialized there.
    """

    def __init__(self, recorder: SessionRecorder, liveness_watchdog=None, push_to_talk=None):
        super().__init__()
        self._recorder = recorder
        self._push_to_talk = push_to_talk
        # SttLivenessWatchdog sits upstream of STT so it never sees the
        # interim/final frames itself; this processor reports them to it.
        self._liveness_watchdog = liveness_watchdog
        self._user_turn_id = 0
        self._active_user_turn_id: int | None = None
        self._interim_logged_turn_id: int | None = None
        # One answer is one user turn. STT finals mark pauses inside it: Gemini
        # finalizes at its own pauses mid-answer, Voxtral once after the turn.
        self._turn_open = False
        self._segments: list[str] = []
        self._entry: dict | None = None
        # Gemini Live delivers the student's words after the agent starts its
        # reply; they are stamped when the student spoke, not when they arrived.
        self._turn_started_secs: float | None = None
        self._agent_replied = False

    def _ensure_user_turn_id(self) -> int:
        if self._active_user_turn_id is None:
            self._user_turn_id += 1
            self._active_user_turn_id = self._user_turn_id
        return self._active_user_turn_id

    def _start_answer(self) -> None:
        self._segments = []
        self._entry = None
        self._active_user_turn_id = None

    async def _emit_update(self, message: str, *, is_final: bool, time_in_call: float) -> None:
        await self.push_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript_update",
                    "role": "user",
                    "message": message,
                    "content": message,
                    "timeInCallSecs": time_in_call,
                    "turnId": self._active_user_turn_id,
                    "isFinal": is_final,
                }
            ),
            FrameDirection.DOWNSTREAM,
        )

    async def _emit_processing(self) -> None:
        await self.push_frame(
            OutputTransportMessageUrgentFrame(message={"type": "processing", "isProcessing": True}),
            FrameDirection.DOWNSTREAM,
        )

    async def _interim(self, text: str) -> None:
        # Words landing after the turn ended must not reopen the answer.
        if not self._turn_open:
            return
        message = _normalize_transcript_text([*self._segments, text])
        if not message:
            return
        turn_id = self._ensure_user_turn_id()
        if turn_id != self._interim_logged_turn_id:
            # First interim of the turn proves STT is hearing the student even
            # when the turn later fails to finalize into a transcript.
            self._interim_logged_turn_id = turn_id
            logger.info(
                "Pipecat session {} user transcript first interim turn={} text={!r}",
                self._recorder.session_id,
                turn_id,
                message[:60],
            )
        if self._entry:
            time_in_call = self._entry["timeInCallSecs"]
        elif self._turn_started_secs is not None:
            time_in_call = self._turn_started_secs
        else:
            time_in_call = self._recorder.duration_seconds()
        await self._emit_update(message, is_final=False, time_in_call=time_in_call)

    async def _final(self, text: str) -> None:
        normalized = _normalize_transcript_text([text])
        if not normalized:
            return
        # Push-to-talk: only the student's press ends the answer, so a late
        # final still belongs to it. Auto turns have no press to anchor a late
        # final to the right answer, so it stands alone.
        if not self._turn_open and self._push_to_talk is None:
            self._start_answer()
        self._segments.append(normalized)
        message = _normalize_transcript_text(self._segments)
        first_segment = self._entry is None
        if first_segment:
            self._entry = self._recorder.add_transcript(
                "user", message, time_in_call=self._turn_started_secs
            )
        else:
            # Kept current per segment so ending the session mid-answer still saves every word.
            self._entry["message"] = message
        self._ensure_user_turn_id()
        await self._emit_update(message, is_final=not self._turn_open, time_in_call=self._entry["timeInCallSecs"])
        if first_segment and not self._turn_open:
            self._log_final(len(self._segments))
            if not self._agent_replied:
                await self._emit_processing()

    async def _close_turn(self) -> None:
        self._turn_open = False
        if self._entry is None:
            return
        self._log_final(len(self._segments))
        await self._emit_update(self._entry["message"], is_final=True, time_in_call=self._entry["timeInCallSecs"])
        if not self._agent_replied:
            await self._emit_processing()

    def _log_final(self, segments: int) -> None:
        logger.info(
            "Pipecat session {} user transcript FINAL turn={} chars={} segments={} text={!r}",
            self._recorder.session_id,
            self._active_user_turn_id,
            len(self._entry["message"]),
            segments,
            self._entry["message"][:90],
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._turn_open = True
            self._turn_started_secs = self._recorder.duration_seconds()
            self._agent_replied = False
            self._start_answer()
            self._ensure_user_turn_id()

        elif isinstance(frame, BotStartedSpeakingFrame):
            self._agent_replied = True

        elif isinstance(frame, UserStoppedSpeakingFrame):
            await self._close_turn()

        elif isinstance(frame, InterimTranscriptionFrame):
            # Report recognition progress; the watchdog ignores empty or
            # repeated interim text rather than mistaking it for recovery.
            if self._liveness_watchdog is not None:
                self._liveness_watchdog.notify_transcript(is_final=False, text=frame.text or "")
            text = _clean_transcript_text(frame.text or "")
            if text:
                frame = replace(frame, text=text)
                await self._interim(text)

        elif isinstance(frame, TranscriptionFrame):
            if self._liveness_watchdog is not None:
                self._liveness_watchdog.notify_transcript(is_final=True, text=frame.text or "")
            text = _clean_transcript_text(frame.text or "")
            if text:
                if self._push_to_talk is not None:
                    self._push_to_talk.notify_final_transcript()
                language = getattr(frame, "language", None)
                if language:
                    logger.info(
                        "Pipecat session {} STT detected_language={} final_text_preview={!r}",
                        self._recorder.session_id,
                        language,
                        text[:90],
                    )
                frame = replace(frame, text=text)
                await self._final(text)

        await self.push_frame(frame, direction)


class ClientControlProcessor(FrameProcessor):
    """Handles control messages sent over WebRTC data channels."""

    def __init__(self, recorder: SessionRecorder):
        super().__init__()
        self._recorder = recorder
        self._client_ended = False
        self._last_stage_sequence = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # Once the client has ended the session, stop forwarding mic audio:
        # the transport keeps delivering frames until the peer connection
        # actually closes, and downstream services (STT) would treat that
        # dead-air as a live session.
        if self._client_ended and isinstance(frame, InputAudioRawFrame):
            return

        if isinstance(frame, InputAudioRawFrame):
            self._recorder.record_input_audio(len(frame.audio))

        if isinstance(frame, InputTransportMessageFrame):
            message = frame.message if isinstance(frame.message, dict) else {}
            message_type = message.get("type")
            if message_type == "voice_stage_seen":
                sequence = message.get("sequence")
                if (isinstance(message.get("voiceStage"), str)
                    and message["voiceStage"] in {stage.value for stage in VoiceStage}
                    and type(sequence) is int and sequence > self._last_stage_sequence):
                    self._last_stage_sequence = sequence
                    self._recorder.health_event("stage_seen_" + message["voiceStage"])
                return
            if message_type == "client_exit":
                self._recorder.record_exit(message.get("reason", "client_cancelled"))
                return
            if message_type == "end":
                self._client_ended = True
                self._recorder.record_exit(message.get("reason", "client_ended"), completed=True)
                await self.push_frame(OutputTransportMessageUrgentFrame(message={
                    "type": "session_end_ack", "requestId": message.get("requestId"),
                }), FrameDirection.DOWNSTREAM)
                await self.push_frame(
                    EndFrame(reason=message.get("reason", "client_ended")),
                    direction,
                )
                return
            if message_type == "cancel":
                self._client_ended = True
                self._recorder.record_exit(message.get("reason", "client_cancelled"))
                await self.push_frame(OutputTransportMessageUrgentFrame(message={
                    "type": "session_end_ack", "requestId": message.get("requestId"),
                }), FrameDirection.DOWNSTREAM)
                await self.push_frame(
                    CancelFrame(reason=message.get("reason", "client_cancelled")),
                    direction,
                )
                return

        await self.push_frame(frame, direction)


class LLMInputDebugProcessor(FrameProcessor):
    """Writes the exact LLM chat context sent to the examiner model.

    Debug aid only — dumps every request's messages (including student
    answers) as JSON under ``/tmp/voice-runtime-audio/<session>/``. Only wired
    into the pipeline when ``VOICE_RUNTIME_LLM_INPUT_DEBUG`` is enabled; keep
    it off in production.
    """

    def __init__(self, session_id: str):
        super().__init__()
        self._session_id = session_id
        self._request_index = 0
        self._debug_dir = RUNTIME_DEBUG_DIR / session_id
        try:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.exception("Could not create LLM debug dir for {}: {}", session_id, exc)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            self._request_index += 1
            messages = frame.context.get_messages()
            path = self._debug_dir / f"llm-input-{self._request_index:03d}.json"
            try:
                payload = {
                    "sessionId": self._session_id,
                    "requestIndex": self._request_index,
                    "messageCount": len(messages),
                    "messages": messages,
                }
                path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
                tail = [
                    {
                        "role": message.get("role"),
                        "content": _preview_message_content(message.get("content")),
                    }
                    for message in messages[-5:]
                ]
                logger.info(
                    "Pipecat session {} LLM input #{} wrote {} messages to {}; tail={}",
                    self._session_id,
                    self._request_index,
                    len(messages),
                    path,
                    tail,
                )
            except Exception as exc:  # noqa: BLE001 - debug logging must not break the call
                logger.exception(
                    "Could not write LLM input debug for session {} request #{}: {}",
                    self._session_id,
                    self._request_index,
                    exc,
                )

        await self.push_frame(frame, direction)


def _preview_message_content(content) -> str:
    if isinstance(content, str):
        text = content
    else:
        text = json.dumps(content, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    if len(text) <= 180:
        return text
    return f"{text[:177]}..."


ELAPSED_STAMP_RE = re.compile(r"^\[\d+:\d{2}\] \((?:user|agent)\) ")


def format_elapsed(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


class ElapsedTimestampProcessor(FrameProcessor):
    """Attach a separate timing note without modifying any dialogue text."""

    def __init__(self, recorder: SessionRecorder):
        super().__init__()
        self._recorder = recorder

    def _stamp(self, messages: list[dict]) -> list[dict]:
        now = self._recorder.duration_seconds()
        marker = "Runtime timing metadata (not dialogue): "
        # Keep dialogue unmodified. Timing belongs to a separate system note,
        # never an assistant-message example that the model may imitate.
        result = [message for message in messages if not (
            message.get("role") == "system" and isinstance(message.get("content"), str)
            and message["content"].startswith(marker))]
        timeline = [{"role": entry["role"], "elapsedSeconds": entry["timeInCallSecs"]}
                    for entry in self._recorder.transcript]
        result.insert(0, {"role": "system", "content": marker + json.dumps({
            "currentElapsedSeconds": now, "recordedTranscriptTimeline": timeline,
        }) + ". Use only for pacing. Do not speak or reproduce timing metadata."})
        return result

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            frame.context.transform_messages(self._stamp)
        await self.push_frame(frame, direction)
