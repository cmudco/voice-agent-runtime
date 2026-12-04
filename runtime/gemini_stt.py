"""Gemini Live transcription as an alternative to Voxtral realtime STT."""

import time

from google.genai.types import Blob
from loguru import logger
from pipecat.frames.frames import BotStartedSpeakingFrame, Frame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.transcriptions.language import Language

from runtime.audio_constants import BROWSER_INPUT_SAMPLE_RATE
from runtime.settings import RuntimeSettings
from runtime.stt_resilience import ResilientSTTMixin


class ResilientGeminiSTTService(ResilientSTTMixin, GeminiSTTService):
    """GeminiSTTService that the liveness watchdog can replay and back up."""

    PROVIDER = "gemini"
    REPLAY_CHUNK_BYTES = 32_000
    # Google ends a transcription session after about ten minutes, cutting off
    # whatever the student is saying. Renew it once the agent starts a reply,
    # when the student's turn is over; their audio waits on the lock meanwhile.
    SESSION_REFRESH_SECS = 8 * 60

    def _billable(self, audio: bytes) -> bool:
        # After long runs of digital silence Gemini splits later answers and
        # drops words at the splits. Only a gated mic is all zeros (push-to-talk
        # between presses, a muted track), so it is withheld the way a paused
        # stream would be; the turn's end still flushes with audio_stream_end.
        return any(audio)

    async def _send_audio(self, audio: bytes):
        if not self._billable(audio):
            return
        # The Whisper backup closed the session; a revert reopens it here, the
        # way Mistral's service reconnects lazily on the next chunk.
        if self._receive_task is None:
            await self._connect()
        await super()._send_audio(audio)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        started = self._connection_start_time
        if (isinstance(frame, BotStartedSpeakingFrame) and started is not None
                and time.time() - started >= self.SESSION_REFRESH_SECS):
            self._connection_start_time = None
            self.create_task(self._refresh_session())

    async def _refresh_session(self):
        async with self._replay_lock:
            if self._session_over or self.fallback_active:
                return
            logger.info("{}: renewing the Gemini session before its time limit", self)
            await self._disconnect()
            await self._connect()

    async def replay(self, audio: bytes) -> bool:
        if self._session_over:
            return False
        async with self._replay_lock:
            await self._disconnect()
            await self._connect()
            mime_type = f"audio/pcm;rate={self.sample_rate}"
            for offset in range(0, len(audio), self.REPLAY_CHUNK_BYTES):
                if self._session is None:
                    logger.info("{}: replay aborted — session lost after {}/{} bytes",
                                self, offset, len(audio))
                    return False
                await self._session.send_realtime_input(
                    audio=Blob(data=audio[offset : offset + self.REPLAY_CHUNK_BYTES], mime_type=mime_type)
                )
            if self._session is None:
                logger.info("{}: replay aborted — reconnect failed", self)
                return False
            await self._session.send_realtime_input(audio_stream_end=True)
            return True


def build_gemini_stt(settings: RuntimeSettings, *, english: bool) -> ResilientGeminiSTTService:
    # Unlike Voxtral realtime, Gemini accepts language hints, so English
    # sessions stop drifting into other languages mid-answer.
    return ResilientGeminiSTTService(
        api_key=settings.gemini_api_key,
        sample_rate=BROWSER_INPUT_SAMPLE_RATE,
        settings=GeminiSTTService.Settings(
            model=settings.gemini_stt_model,
            languages=[Language.EN] if english else [],
        ),
    )
