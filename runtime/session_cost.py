"""What a voice session cost: speech-to-text minutes plus model tokens, in USD.

Prices are list prices checked 2026-12-04. Update them here when providers
change them; anything missing is reported as unpriced, never guessed.
  Mistral: https://docs.mistral.ai/inference/pricing
  Gemini: https://ai.google.dev/gemini-api/docs/pricing (transcribe-live and
    Live 4 are not on it yet; their rates come from Vercel's gateway listing and
    Google's 3.8 Live rates)
  Brain models: DARE's own model table (input/output per 1M tokens)
Kokoro speech and the self-hosted Whisper backup run on our servers: no
per-use fee.
"""

from collections import defaultdict
from dataclasses import dataclass

from loguru import logger
from pipecat.frames.frames import Frame, MetricsFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


@dataclass(frozen=True)
class TokenPrice:
    """USD per 1M tokens. Audio rates apply to the audio share of the tokens."""

    input: float
    output: float
    audio_input: float | None = None
    audio_output: float | None = None


STT_USD_PER_MINUTE = {
    "voxtral-mini-transcribe-realtime-2602": 0.008,
    "gemini-3.5-transcribe-live": 0.009,
}

TOKEN_PRICES = {
    "gemini-3.1-flash-lite": TokenPrice(0.25, 1.50),
    "gpt-5.6-luna": TokenPrice(0.20, 1.20),
    "claude-haiku-4-5-20251001": TokenPrice(1.00, 5.00),
    "mistral-small-latest": TokenPrice(0.15, 0.60),
    "mistral-large-latest": TokenPrice(0.70, 2.10),
    "gemini-4-live": TokenPrice(0.75, 4.50, audio_input=3.00, audio_output=12.00),
}


def _model_id(model: str | None) -> str:
    return (model or "").removeprefix("models/")


class SessionCost:
    """Accumulates usage for one session and prices it at the end."""

    def __init__(self):
        self._stt_seconds: dict[str, float] = defaultdict(float)
        self._tokens: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def add_stt_audio(self, model: str, seconds: float) -> None:
        if seconds > 0:
            self._stt_seconds[model] += seconds

    def add_llm_usage(self, model: str | None, usage: LLMTokenUsage) -> None:
        tokens = self._tokens[_model_id(model)]
        audio_in = usage.input_audio_tokens or 0
        audio_out = usage.output_audio_tokens or 0
        tokens["textInput"] += max(usage.prompt_tokens - audio_in, 0)
        tokens["textOutput"] += max(usage.completion_tokens - audio_out, 0)
        tokens["audioInput"] += audio_in
        tokens["audioOutput"] += audio_out

    def summary(self) -> dict:
        items = []
        for model, seconds in self._stt_seconds.items():
            rate = STT_USD_PER_MINUTE.get(model)
            items.append({
                "kind": "speech_to_text",
                "model": model,
                "minutes": round(seconds / 60, 3),
                "usd": None if rate is None else round(seconds / 60 * rate, 6),
            })
        for model, tokens in self._tokens.items():
            price = TOKEN_PRICES.get(model)
            items.append({
                "kind": "model_tokens",
                "model": model,
                **tokens,
                "usd": None if price is None else round(_token_usd(tokens, price), 6),
            })
        unpriced = sorted(item["model"] for item in items if item["usd"] is None)
        if unpriced:
            logger.warning("Voice session usage has no price for {}; add it to runtime/session_cost.py", unpriced)
        return {
            "currency": "USD",
            "totalUsd": round(sum(item["usd"] or 0 for item in items), 6),
            "unpricedModels": unpriced,
            "items": items,
        }


def _token_usd(tokens: dict[str, int], price: TokenPrice) -> float:
    audio_in = price.audio_input if price.audio_input is not None else price.input
    audio_out = price.audio_output if price.audio_output is not None else price.output
    return (
        tokens["textInput"] * price.input
        + tokens["textOutput"] * price.output
        + tokens["audioInput"] * audio_in
        + tokens["audioOutput"] * audio_out
    ) / 1_000_000


class CostMeter(FrameProcessor):
    """Collects the model's token usage reports as they pass downstream."""

    def __init__(self, cost: SessionCost):
        super().__init__()
        self._cost = cost

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, MetricsFrame):
            for data in frame.data:
                if isinstance(data, LLMUsageMetricsData):
                    self._cost.add_llm_usage(data.model, data.value)
        await self.push_frame(frame, direction)
