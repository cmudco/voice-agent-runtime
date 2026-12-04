import os
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.services.google.gemini_live.stt import GeminiSTTService

from runtime.gemini_stt import ResilientGeminiSTTService
from runtime.settings import get_settings


def _service(*, fallback_active=False):
    service = ResilientGeminiSTTService(api_key="test", sample_rate=16000)
    service.fallback_active = fallback_active
    service._sample_rate = 16000
    return service


class SettingsTests(unittest.TestCase):
    def test_gemini_needs_its_key(self):
        env = {"VOICE_RUNTIME_STT_PROVIDER": "gemini", "GEMINI_API_KEY": ""}
        with patch.dict(os.environ, env), self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            get_settings()

    def test_unknown_provider_is_rejected(self):
        with patch.dict(os.environ, {"VOICE_RUNTIME_STT_PROVIDER": "deepgram"}), self.assertRaises(ValueError):
            get_settings()


class ResilientGeminiTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_reconnect_once_in_fallback(self):
        service = _service(fallback_active=True)
        with patch.object(GeminiSTTService, "_connect", new_callable=AsyncMock) as connect:
            self.assertEqual([f async for f in service.run_stt(b"x")], [None])
            await service._connect()
        connect.assert_not_awaited()

    async def test_reverting_from_backup_reopens_the_session(self):
        service = _service()
        with patch.object(GeminiSTTService, "_connect", new_callable=AsyncMock) as connect, \
                patch.object(GeminiSTTService, "_send_audio", new_callable=AsyncMock) as send:
            self.assertEqual([f async for f in service.run_stt(b"x")], [None])
        connect.assert_awaited_once()
        send.assert_awaited_once_with(b"x")

    async def test_gated_mic_silence_is_withheld(self):
        service = _service()
        with patch.object(GeminiSTTService, "_connect", new_callable=AsyncMock) as connect, \
                patch.object(GeminiSTTService, "_send_audio", new_callable=AsyncMock) as send:
            self.assertEqual([f async for f in service.run_stt(bytes(640))], [None])
        connect.assert_not_awaited()
        send.assert_not_awaited()

    async def test_replay_resends_audio_on_a_fresh_session_and_flushes(self):
        service = _service()
        session = AsyncMock()

        async def connect():
            service._session = session

        with patch.object(GeminiSTTService, "_disconnect", new_callable=AsyncMock), \
                patch.object(GeminiSTTService, "_connect", side_effect=connect):
            self.assertTrue(await service.replay(b"\x01" * 70_000))
        calls = session.send_realtime_input.await_args_list
        self.assertEqual([len(c.kwargs["audio"].data) for c in calls[:-1]], [32_000, 32_000, 6_000])
        self.assertEqual(calls[-1].kwargs, {"audio_stream_end": True})

    async def test_replay_reports_failure_when_reconnect_fails(self):
        service = _service()
        with patch.object(GeminiSTTService, "_disconnect", new_callable=AsyncMock), \
                patch.object(GeminiSTTService, "_connect", new_callable=AsyncMock):
            self.assertFalse(await service.replay(b"\x01" * 100))


if __name__ == "__main__":
    unittest.main()
