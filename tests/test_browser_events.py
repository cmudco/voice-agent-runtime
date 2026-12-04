import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, TTSStartedFrame, TTSTextFrame
from pipecat.processors.frame_processor import FrameDirection

from runtime.processors import AgentTurnCoordinator, BrowserEventProcessor
from runtime.recorder import SessionRecorder


class AgentTurnTests(unittest.IsolatedAsyncioTestCase):
    async def test_replies_without_context_ids_get_their_own_turns(self):
        recorder = SessionRecorder.__new__(SessionRecorder)
        recorder.session_id = "s"
        recorder.transcript = []
        recorder.health_event = lambda *a, **k: None
        recorder.duration_seconds = lambda: 1.0
        recorder._last_user_final_at = None
        events = BrowserEventProcessor(recorder, AgentTurnCoordinator())
        events.push_frame = AsyncMock()

        for text in ("Hello.", "Next question."):
            for frame in (LLMFullResponseStartFrame(), TTSStartedFrame(context_id=None),
                          TTSTextFrame(text, aggregated_by="sentence"), LLMFullResponseEndFrame()):
                await events.process_frame(frame, FrameDirection.DOWNSTREAM)

        finals = [c.args[0].message for c in events.push_frame.call_args_list
                  if getattr(c.args[0], "message", {}).get("isFinal")]
        self.assertEqual([m["message"] for m in finals], ["Hello.", "Next question."])
        self.assertEqual(len({m["turnId"] for m in finals}), 2)


if __name__ == "__main__":
    unittest.main()
