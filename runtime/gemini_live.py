"""Gemini Live: one Google model listens, thinks and speaks (speech-to-speech)."""

from pipecat.services.google.gemini_live.llm import (
    ContextWindowCompressionParams,
    GeminiLiveLLMService,
    GeminiVADParams,
)
from pipecat.transcriptions.language import Language

from runtime.settings import RuntimeSettings

PTT_PREROLL_SECS = 1.0


class GeminiLiveService(GeminiLiveLLMService):
    """Treats Gemini 4.x like 3.x when opening the conversation.

    Pipecat 1.17 only knows Live models up to 3.8 and opens anything newer the
    2.5 way, which never nudges the model into its first turn, so the greeting
    is never spoken.
    """

    @property
    def _is_gemini_3(self) -> bool:
        version = self._gemini_version
        return version is not None and version[0] >= 3


def build_gemini_live(
    settings: RuntimeSettings,
    *,
    system_instruction: str,
    temperature: float,
    english: bool,
    push_to_talk: bool,
) -> GeminiLiveService:
    return GeminiLiveService(
        api_key=settings.gemini_api_key,
        # Push-to-talk opens Gemini's turn when VAD hears the student after the
        # press, later than the VAD start window Pipecat sizes its pre-roll to;
        # the default clipped the first word. Audio before the press is silence.
        user_audio_preroll_secs=PTT_PREROLL_SECS if push_to_talk else None,
        settings=GeminiLiveService.Settings(
            model=f"models/{settings.gemini_live_model}",
            voice=settings.gemini_live_voice,
            system_instruction=system_instruction,
            temperature=temperature,
            language=Language.EN_US if english else None,
            # Push-to-talk: the student's press, not Google's detector, ends the turn.
            vad=GeminiVADParams(disabled=True) if push_to_talk else None,
            # Without compression Google ends a session after 15 minutes of audio.
            context_window_compression=ContextWindowCompressionParams(enabled=True),
        ),
    )
