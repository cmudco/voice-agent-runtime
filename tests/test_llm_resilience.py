import unittest
from unittest.mock import AsyncMock

from pipecat.processors.aggregators.llm_context import LLMContext

from runtime.llm_providers import LLMCandidate
from runtime.llm_resilience import ResilientLLMService


class ChatCompletionTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_carries_the_conversation(self):
        candidate = LLMCandidate(provider="mistral", model="mistral-large-latest", api_key="test", base_url=None)
        llm = ResilientLLMService(candidates=[candidate], ttfb_deadline_secs=5, response_timeout_secs=5,
                                  session_id="test",
                                  settings=ResilientLLMService.Settings(model=candidate.model))
        create = AsyncMock(return_value=AsyncMock())
        llm._client.chat.completions.create = create

        await llm.get_chat_completions(LLMContext(messages=[{"role": "user", "content": "Hi"}]))

        self.assertEqual(create.await_args.kwargs["messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(create.await_args.kwargs["model"], "mistral-large-latest")


if __name__ == "__main__":
    unittest.main()
