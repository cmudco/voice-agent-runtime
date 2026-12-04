"""Pipecat full-duplex pipeline for the Socratic voice exam."""

import asyncio
from runtime.speech_text import SpeechTextGuard

from loguru import logger

from pipecat.frames.frames import LLMRunFrame, OutputTransportMessageUrgentFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.observers.startup_timing_observer import StartupTimingObserver
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.mistral.stt import MistralSTTService
from pipecat.services.mistral.tts import MistralTTSService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

import sentry_sdk

from runtime.llm_providers import build_candidates
from runtime.llm_resilience import ResilientLLMService
from runtime.sentry import tag_session
from runtime.session_cost import CostMeter, SessionCost
from runtime.audio_constants import (
    AGENT_OUTPUT_SAMPLE_RATE,
    BROWSER_INPUT_SAMPLE_RATE,
    KOKORO_TTS_SAMPLE_RATE,
    MISTRAL_TTS_SAMPLE_RATE,
)
from runtime.processors import (
    AgentTurnCoordinator,
    AudioInputDebugProcessor,
    BrowserEventProcessor,
    ClientControlProcessor,
    ElapsedTimestampProcessor,
    LLMInputDebugProcessor,
    UserTranscriptProcessor,
)
from runtime.recorder import SessionRecorder
from runtime.health import monitor_session
from runtime.turn_recovery import TurnRecovery, RecoveryInputProcessor, RecoveryContextProcessor
from runtime.session_context import SessionContext
from runtime.session_tokens import SessionClaims
from runtime.settings import get_settings
from runtime.gemini_live import build_gemini_live
from runtime.gemini_stt import build_gemini_stt
from runtime.stt_resilience import ResilientMistralSTTService, SttLivenessWatchdog
from runtime.whisper_client import WhisperClient
from runtime.speech_policy import SpeechRecoveryPolicy
from runtime.voice_stage import VoiceStageTracker, VoiceStageTap
from runtime.text_utils import (
    _build_system_prompt,
    _is_english_session,
    _normalize_tts_text,
    _resolve_first_message,
)
from runtime.push_to_talk import PTT_VAD_STOP_SECS, PushToTalkProcessor
from runtime.kokoro_voices import KOKORO_VOICE_IDS, kokoro_language, resolve_kokoro_voice
from runtime.tts_buffer import BufferedKokoroTTSService, BufferedMistralTTSService
from runtime.vad import _build_vad_analyzer


settings = get_settings()

PTT_STOP_TIMEOUT_MARGIN_SECS = 10.0


def _build_stt(english: bool, gemini_stt: bool):
    if gemini_stt:
        return build_gemini_stt(settings, english=english)
    else:
        # Native streaming STT. Pipecat's MistralSTTService uses the official
        # Mistral realtime SDK path (`/v1/audio/transcriptions/realtime`) and
        # emits interim + final transcription frames. The Mistral realtime SDK
        # accepts no language parameter, so treat it as multilingual
        # auto-detect rather than hard-locked to English.
        # ResilientMistralSTTService adds socket-rebuild + replay on top;
        # Mistral's realtime gateway sometimes issues "dud" sessions that
        # accept audio but never transcribe (mute-but-open socket, eventually a
        # 1011 upstream error), which the base service cannot detect. See
        # runtime/stt_resilience.
        return ResilientMistralSTTService(
            api_key=settings.mistral_api_key,
            sample_rate=BROWSER_INPUT_SAMPLE_RATE,
            target_streaming_delay_ms=settings.mistral_stt_target_delay_ms,
            settings=MistralSTTService.Settings(
                model=settings.mistral_stt_model,
                language=Language.EN if english else None,
            ),
        )


def _build_tts(claims: SessionClaims, context: SessionContext, kokoro_voice: str):
    # TTS engine (VOICE_RUNTIME_TTS_PROVIDER) and transport
    # (VOICE_RUNTIME_TTS_TRANSPORT) select one of three paths:
    #   kokoro + webrtc — streaming over the WebRTC track (tested production
    #     configuration; in-sync with transcript events, no buffering pause)
    #   kokoro + http   — buffered WAVs over HTTP (fallback)
    #   mistral + http  — buffered Voxtral TTS WAVs over HTTP (fallback; Mistral's
    #     irregular streaming cadence rules out sending it over WebRTC directly)
    # The browser learns the active transport from the runtime_ready message.
    if settings.tts_provider == "kokoro" and settings.tts_transport == "webrtc":
        # Streaming path: plain KokoroTTSService emits audio frames straight to
        # transport.output() (WebRTC), interleaved in-order with the transcript
        # events from BrowserEventProcessor — so audio and text stay in sync and
        # there is no per-utterance buffering pause. No WAVs are written, so the
        # frontend must play the WebRTC track (it's told to via runtime_ready).
        # It resamples Kokoro's native 24k straight to the 48k transport rate.
        return KokoroTTSService(
            sample_rate=AGENT_OUTPUT_SAMPLE_RATE,
            text_transforms=[("*", _normalize_tts_text)],
            settings=KokoroTTSService.Settings(
                voice=kokoro_voice,
                language=kokoro_language(kokoro_voice),
            ),
            model_path=settings.kokoro_model_path or None,
            voices_path=settings.kokoro_voices_path or None,
        )
    elif settings.tts_provider == "kokoro":
        return BufferedKokoroTTSService(
            sample_rate=KOKORO_TTS_SAMPLE_RATE,
            text_transforms=[("*", _normalize_tts_text)],
            settings=KokoroTTSService.Settings(
                voice=kokoro_voice,
                language=kokoro_language(kokoro_voice),
            ),
            # Point at pre-fetched model files if configured; else auto-download.
            model_path=settings.kokoro_model_path or None,
            voices_path=settings.kokoro_voices_path or None,
            output_sample_rate=AGENT_OUTPUT_SAMPLE_RATE,
            session_id=claims.session_id,
        )
    else:
        return BufferedMistralTTSService(
            api_key=settings.mistral_api_key,
            sample_rate=MISTRAL_TTS_SAMPLE_RATE,
            text_transforms=[("*", _normalize_tts_text)],
            settings=MistralTTSService.Settings(
                model=settings.mistral_tts_model,
                # Per-agent voice if set; otherwise the env default.
                voice=(
                    context.voice_id
                    if context.voice_id and context.voice_id not in KOKORO_VOICE_IDS
                    else settings.mistral_tts_voice
                ),
            ),
            output_sample_rate=AGENT_OUTPUT_SAMPLE_RATE,
            # Enables stable HTTP playback of pre-rendered agent utterances.
            session_id=claims.session_id,
        )


def _build_brain(claims: SessionClaims, context: SessionContext, recorder: SessionRecorder):
    candidates, keyless = build_candidates(
        context.llm_model or settings.mistral_llm_model,
        settings.llm_fallback_models,
        settings,
    )
    if keyless:
        logger.info(
            "Pipecat session {} brain models skipped (no API key): {}",
            claims.session_id,
            ", ".join(keyless),
        )
    if not candidates:
        raise RuntimeError("No brain model has an API key configured")
    logger.info(
        "Pipecat session {} brain order: {} (ttfb deadline {}s)",
        claims.session_id,
        " -> ".join(c.label for c in candidates),
        settings.llm_ttfb_deadline_secs,
    )
    sentry_sdk.set_tag("llm_model", candidates[0].model)

    async def _on_brain_fallback(failed, nxt, reason):
        recorder.add_brain_fallback(failed.label, nxt.label, reason)
        sentry_sdk.capture_message(
            f"Voice brain fallback: {failed.label} -> {nxt.label} ({reason})",
            level="warning",
        )

    return ResilientLLMService(
        candidates=candidates,
        ttfb_deadline_secs=settings.llm_ttfb_deadline_secs,
        response_timeout_secs=settings.llm_response_timeout_secs,
        session_id=claims.session_id,
        on_fallback=_on_brain_fallback,
        settings=ResilientLLMService.Settings(
            model=candidates[0].model,
            temperature=context.temperature,
            max_tokens=settings.mistral_llm_max_tokens,
        ),
    )


async def _run_transport_session(
    transport: SmallWebRTCTransport,
    claims: SessionClaims,
    context: "SessionContext",
    recorder: SessionRecorder,
) -> None:
    """Build and run the Pipecat WebRTC pipeline for one browser session."""
    tag_session(claims, context.backend_url)
    kokoro_voice = resolve_kokoro_voice(context.voice_id, settings.kokoro_voice)
    recorder.metrics["kokoroVoice"] = kokoro_voice
    english = _is_english_session(context.language)
    live = context.runtime == "gemini_live"
    if live and not settings.gemini_api_key:
        logger.warning("Pipecat session {} agent chose Gemini Live but GEMINI_API_KEY is not set "
                       "on this runtime; using the standard pipeline", claims.session_id)
        live = False
    recorder.metrics["voiceRuntime"] = "gemini_live" if live else "pipeline"
    stt_provider = context.stt_provider or settings.stt_provider
    if stt_provider == "gemini" and not settings.gemini_api_key:
        logger.warning("Pipecat session {} agent chose Gemini speech-to-text but GEMINI_API_KEY "
                       "is not set on this runtime; using Voxtral", claims.session_id)
        stt_provider = "mistral"
    gemini_stt = stt_provider == "gemini"
    if live:
        stt_model = settings.gemini_live_model
    else:
        stt_model = settings.gemini_stt_model if gemini_stt else settings.mistral_stt_model
    recorder.metrics["sttModel"] = stt_model
    logger.info(
        (
            "Pipecat WebRTC session {} starting with voice_runtime={}, stt_provider={}, stt_model={}, "
            "stt_target_delay_ms={}, vad_stop_secs={}, vad_start_secs={}, vad_confidence={}, "
            "vad_min_volume={}, user_turn_stop_timeout={}, llm_model={}, tts_provider={}, "
            "tts_transport={}, kokoro_voice={}"
        ),
        claims.session_id,
        "gemini_live" if live else "pipeline",
        stt_provider,
        stt_model,
        settings.mistral_stt_target_delay_ms,
        settings.vad_stop_secs,
        settings.vad_start_secs,
        settings.vad_confidence,
        settings.vad_min_volume,
        settings.user_turn_stop_timeout,
        settings.mistral_llm_model,
        settings.tts_provider,
        settings.tts_transport,
        kokoro_voice,
    )

    if live:
        llm = build_gemini_live(
            settings,
            system_instruction=_build_system_prompt(context),
            temperature=context.temperature,
            english=english,
            push_to_talk=context.turn_mode == "push_to_talk",
        )
        stt = tts = None
    else:
        stt = _build_stt(english, gemini_stt)
        tts = _build_tts(claims, context, kokoro_voice)
        llm = _build_brain(claims, context, recorder)
    # Browser events leave from the first stage that is always downstream of input.
    events_out = llm if live else stt
    session_cost = SessionCost()

    def _price_session() -> dict:
        if stt is not None:
            session_cost.add_stt_audio(stt_model, stt.billed_audio_seconds)
        return session_cost.summary()

    recorder.price_session = _price_session

    async def stage_event(event):
        recorder.health_event("stage_" + event["voiceStage"])
        await events_out.push_frame(OutputTransportMessageUrgentFrame(message=event))

    stage_tracker = VoiceStageTracker(stage_event)

    async def stt_event(event):
        await stage_tracker.recognition_event(event["event"])
        recorder.health_event("stt_" + event["event"])
        await events_out.push_frame(OutputTransportMessageUrgentFrame(message={
            "type": "stt_status", **event,
        }))

    stt_watchdog = (
        SttLivenessWatchdog(
            claims.session_id,
            stt,
            sample_rate=BROWSER_INPUT_SAMPLE_RATE,
            deadline_secs=settings.stt_liveness_deadline_secs,
            event_sink=stt_event,
            policy=SpeechRecoveryPolicy(progress_timeout=settings.stt_progress_timeout_secs,
                                        reconnect_timeout=settings.stt_reconnect_timeout_secs,
                                        reconnect_cap=settings.stt_reconnect_cap_secs),
            fallback=WhisperClient(settings.whisper_url, settings.whisper_token,
                                   language="en" if english else None)
            if settings.whisper_url and settings.whisper_token else None,
        )
        if not live and settings.stt_liveness_deadline_secs > 0
        else None
    )

    def stt_provider_name() -> str:
        if live:
            return "gemini"
        return "whisper" if stt.fallback_active else stt.PROVIDER

    first_message = _resolve_first_message(context)
    # Bound to a distinct name so it doesn't shadow the SessionContext
    # parameter that later setup code still reads (eagerness/turn_timeout).
    if live:
        # The system prompt travels in the Live session setup; Gemini voices the
        # greeting itself, so it is asked for rather than pre-filled.
        llm_context = LLMContext(
            messages=[{"role": "user", "content": f"Greet the student by saying exactly: {first_message}"}]
        )
    else:
        llm_context = LLMContext(
            messages=[
                {"role": "system", "content": _build_system_prompt(context)},
                {"role": "assistant", "content": first_message},
            ]
        )
    push_to_talk = (
        PushToTalkProcessor(
            max_hold_secs=settings.ptt_max_hold_secs,
            empty_turn_secs=settings.ptt_empty_turn_secs,
        )
        if context.turn_mode == "push_to_talk"
        else None
    )
    if push_to_talk:
        user_params = LLMUserAggregatorParams(
            vad_analyzer=_build_vad_analyzer(stop_secs=PTT_VAD_STOP_SECS),
            user_turn_strategies=ExternalUserTurnStrategies(),
            # Only a late transcript ends the turn here, so this must outlast STT
            # recovery; the default would drop the answer of a slow replay.
            user_turn_stop_timeout=settings.ptt_empty_turn_secs + PTT_STOP_TIMEOUT_MARGIN_SECS,
            user_idle_timeout=float(context.turn_timeout_secs),
        )
    else:
        user_params = LLMUserAggregatorParams(
            vad_analyzer=_build_vad_analyzer(context.eagerness),
            # Fallback cap for semantic-turn misses. Without this, Pipecat's
            # default 5s wait can leave the browser in a misleading "listening"
            # state after the student has clearly stopped talking.
            user_turn_stop_timeout=settings.user_turn_stop_timeout,
            # "Turn Timeout" — how long of silence before the agent prompts.
            user_idle_timeout=float(context.turn_timeout_secs),
        )
    aggregators = LLMContextAggregatorPair(llm_context, user_params=user_params)

    if tts is not None:

        @tts.event_handler("on_tts_request")
        async def _on_tts_request(_tts, _context_id, text):
            cleaned = " ".join(str(text or "").split())
            preview = cleaned if len(cleaned) <= 140 else f"{cleaned[:137]}..."
            logger.info(
                "Pipecat session {} TTS request ctx={} chars={} transport={} text={!r}",
                claims.session_id,
                _context_id,
                len(cleaned),
                settings.tts_transport,
                preview,
            )

    user_transcript = UserTranscriptProcessor(
        recorder, liveness_watchdog=stt_watchdog, push_to_talk=push_to_talk
    )
    recovery = TurnRecovery(recorder)
    client_control = ClientControlProcessor(recorder)
    agent_turns = AgentTurnCoordinator()
    browser_events = BrowserEventProcessor(recorder, agent_turns)

    if live:
        stages = [
            transport.input(),
            client_control,
            *([push_to_talk] if push_to_talk else []),
            VoiceStageTap(stage_tracker, input_side=True),
            aggregators.user(),
            # Gemini Live pushes the student's transcript upstream; catch it before
            # the user aggregator consumes it.
            user_transcript,
            VoiceStageTap(stage_tracker),
            llm,
            CostMeter(session_cost),
            # Sees the reply's text and its end, so playback ending returns to listening.
            VoiceStageTap(stage_tracker),
            browser_events,
            transport.output(),
            aggregators.assistant(),
        ]
    else:
        stages = [
            transport.input(),
            client_control,
            *([push_to_talk] if push_to_talk else []),
            *([stt_watchdog] if stt_watchdog else []),
            VoiceStageTap(stage_tracker, input_side=True),
            stt,
            user_transcript,
            RecoveryInputProcessor(recovery),
            aggregators.user(),
            ElapsedTimestampProcessor(recorder),
            RecoveryContextProcessor(recovery),
            VoiceStageTap(stage_tracker),
            llm,
            CostMeter(session_cost),
            SpeechTextGuard(),
            VoiceStageTap(stage_tracker),
            tts,
            browser_events,
            transport.output(),
            aggregators.assistant(),
        ]
    if settings.llm_input_debug:
        # Debug-only tap that dumps every LLM request context to /tmp; gated
        # because the dumps contain student answers.
        stages.insert(stages.index(llm), LLMInputDebugProcessor(claims.session_id))
    if settings.audio_input_debug:
        # Inbound mic-level telemetry, placed right after the transport so it
        # sees the audio exactly as the VAD/STT will.
        stages.insert(
            stages.index(client_control),
            AudioInputDebugProcessor(
                claims.session_id,
                min_volume=settings.vad_min_volume,
                confidence=settings.vad_confidence,
            ),
        )

    pipeline = Pipeline(stages)

    startup_observer = StartupTimingObserver()
    latency_observer = UserBotLatencyObserver()

    @latency_observer.event_handler("on_latency_measured")
    async def _on_latency_measured(_observer, latency_seconds):
        recorder.set_latency_metric("lastUserToBotSecs", latency_seconds)
        logger.info(
            "Pipecat session {} user-to-bot latency {:.3f}s",
            claims.session_id,
            latency_seconds,
        )

    @latency_observer.event_handler("on_first_bot_speech_latency")
    async def _on_first_bot_speech_latency(_observer, latency_seconds):
        recorder.set_latency_metric("firstBotSpeechSecs", latency_seconds)
        logger.info(
            "Pipecat session {} first bot speech latency {:.3f}s",
            claims.session_id,
            latency_seconds,
        )

    @latency_observer.event_handler("on_latency_breakdown")
    async def _on_latency_breakdown(_observer, breakdown):
        events = breakdown.chronological_events()
        recorder.add_latency_breakdown(events)
        for event in events:
            logger.info("Pipecat session {} latency breakdown: {}", claims.session_id, event)

    @startup_observer.event_handler("on_startup_timing_report")
    async def _on_startup_timing_report(_observer, report):
        recorder.set_startup_metric("totalSecs", report.total_duration_secs)

    @startup_observer.event_handler("on_transport_timing_report")
    async def _on_transport_timing_report(_observer, report):
        if report.client_connected_secs is not None:
            recorder.set_startup_metric("clientConnectedSecs", report.client_connected_secs)

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=BROWSER_INPUT_SAMPLE_RATE,
            audio_out_sample_rate=AGENT_OUTPUT_SAMPLE_RATE,
            enable_metrics=True,
            enable_usage_metrics=True,
            send_initial_empty_metrics=False,
        ),
        conversation_id=claims.session_id,
        # Pipecat prepends an RTVIProcessor by default, which forwards every
        # upstream ErrorFrame (e.g. a recoverable Mistral STT timeout the
        # watchdog is already handling) to the browser as {type: "error",
        # data: {...}} — a shape the SB frontend does not read, so it rendered
        # a generic fatal banner mid-session. The browser only understands the
        # messages BrowserEventProcessor emits.
        enable_rtvi=False,
        observers=[startup_observer, latency_observer],
    )

    def _runtime_ready_frame() -> OutputTransportMessageUrgentFrame:
        return OutputTransportMessageUrgentFrame(
            message={
                "type": "runtime_ready",
                "sessionId": claims.session_id,
                # Tells the browser how to play agent audio: "webrtc" (play the
                # live WebRTC track) or "http" (fetch pre-rendered WAVs).
                "ttsTransport": settings.tts_transport,
                "sttFallbackAvailable": bool(stt_watchdog and stt_watchdog.fallback_available),
                "sttProvider": stt_provider_name(),
                "voiceRuntime": "gemini_live" if live else "pipeline",
                "turnMode": context.turn_mode,
            }
        )

    # The greeting is held until the browser's data channel is confirmed open
    # (client_ready). Speaking it at ICE-connect races the channel on real
    # networks: pipecat 1.2.1 queues-and-drops data-channel messages sent
    # before the channel arrives, so the greeting's speaking/transcript/
    # agent_audio_started events were lost — the audio played, but the UI
    # stayed stuck on "Connecting" (it only goes live on agent_audio_started)
    # and the greeting was missing from the live transcript.
    greeting_started = False
    greeting_fallback_task: asyncio.Task | None = None
    # Older frontends never announce client_ready; don't hold the greeting
    # hostage to the handshake.
    greeting_client_ready_timeout_secs = 3.0

    async def _speak_greeting(trigger: str) -> None:
        nonlocal greeting_started
        if greeting_started:
            return
        greeting_started = True
        # Do not play audio from a cancelled/expired startup. Activation is
        # authoritative and serialized with retry/cleanup in the backend.
        if not await recorder.notify_backend_started():
            recorder.record_exit('startup_failed')
            recorder.health_event('activation_failed')
            await task.cancel()
            return
        # Voice the opening line. It is already seeded into the LLM context
        # above so the model stays consistent with what was spoken. The
        # transcript + browser event are emitted by BrowserEventProcessor
        # when this speech flows through (avoids a double-recorded line).
        agent_turns.start_preview_turn()
        logger.info(
            "Pipecat session {} greeting released ({})", claims.session_id, trigger
        )
        await task.queue_frames([LLMRunFrame() if live else TTSSpeakFrame(first_message)])

    async def _greeting_fallback() -> None:
        await asyncio.sleep(greeting_client_ready_timeout_secs)
        await _speak_greeting(
            f"no client_ready within {greeting_client_ready_timeout_secs}s"
        )

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        nonlocal greeting_fallback_task
        logger.info("Pipecat client connected: {}", claims.session_id)
        recorder.connected = True
        recorder.health_event("connected")
        logger.info(
            "Pipecat session {} runtime_ready sent with ttsTransport={}",
            claims.session_id,
            settings.tts_transport,
        )
        await task.queue_frames([_runtime_ready_frame()])
        if not greeting_started and greeting_fallback_task is None:
            greeting_fallback_task = asyncio.create_task(_greeting_fallback())

    @transport.event_handler("on_app_message")
    async def _on_app_message(_transport, message, _sender):
        # The browser announces client_ready once its data channel opens.
        # Answer with a fresh runtime_ready: the copy queued at
        # on_client_connected is lost whenever ICE connects before the
        # browser's channel arrives (see the greeting comment above) —
        # which leaves the remote audio track muted on real-network links
        # (localhost never loses that race). A reply here cannot be lost:
        # the request itself just arrived over the open channel.
        if isinstance(message, dict) and message.get("type") == "client_ready":
            await task.queue_frames([_runtime_ready_frame()])
            logger.info(
                "Pipecat session {} runtime_ready re-sent after client_ready",
                claims.session_id,
            )
            if greeting_fallback_task is not None:
                greeting_fallback_task.cancel()
            await _speak_greeting("client_ready")

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info("Pipecat client disconnected: {}", claims.session_id)
        recorder.health_event('transport_disconnected')
        if greeting_fallback_task is not None:
            greeting_fallback_task.cancel()
        await task.cancel()

    runner = PipelineRunner(handle_sigint=False)
    health_task = asyncio.create_task(monitor_session(recorder))
    status = "completed"
    ended_reason = "client_ended"
    try:
        await runner.run(task)
    except Exception as exc:  # noqa: BLE001 - always report something to Django
        logger.exception("Pipecat session {} failed", claims.session_id)
        status, ended_reason = "failed", str(exc)
    finally:
        health_task.cancel()
        await asyncio.gather(health_task, return_exceptions=True)
        recovery.close()
        if status == "completed" and not recorder.was_client_ended():
            status = "cancelled"
            ended_reason = recorder.client_end_reason or (
                "unknown_disconnect" if recorder.connected else "connection_not_established"
            )
        elif status == "completed":
            ended_reason = recorder.client_end_reason or "client_ended"
        if status == "completed":
            await recorder.ensure_backend_started()
        await recorder.notify_backend(status=status, ended_reason=ended_reason)


async def run_pipecat_webrtc_session(
    webrtc_connection,
    claims: SessionClaims,
    context: "SessionContext",
) -> None:
    """Build and run the WebRTC Pipecat pipeline for one browser session."""
    tag_session(claims, context.backend_url)
    recorder = SessionRecorder(claims.session_id, context.backend_url)
    try:
        transport = SmallWebRTCTransport(
            webrtc_connection=webrtc_connection,
            params=TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=BROWSER_INPUT_SAMPLE_RATE,
                audio_out_sample_rate=AGENT_OUTPUT_SAMPLE_RATE,
                audio_out_10ms_chunks=2,
                video_in_enabled=False,
                video_out_enabled=False,
            ),
        )
        await _run_transport_session(transport, claims, context, recorder)
    except Exception:
        # Initialization can fail before the runner's finally block exists.
        logger.exception("Pipecat session {} setup/teardown failed", claims.session_id)
        recorder.health_event('pipeline_failure')
        await recorder.notify_backend(status='failed', ended_reason='runtime_failure')
        try:
            await webrtc_connection.disconnect()
        except Exception:
            logger.exception("Pipecat session {} transport cleanup failed", claims.session_id)
