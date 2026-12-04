import unittest

from pipecat.metrics.metrics import LLMTokenUsage

from runtime.session_cost import SessionCost


class SessionCostTests(unittest.TestCase):
    def test_minutes_and_tokens_are_priced(self):
        cost = SessionCost()
        cost.add_stt_audio("gemini-3.5-transcribe-live", 600)
        cost.add_llm_usage("gemini-3.1-flash-lite", LLMTokenUsage(prompt_tokens=1_000_000, completion_tokens=100_000, total_tokens=1_100_000))
        summary = cost.summary()
        self.assertAlmostEqual(summary["totalUsd"], 10 * 0.009 + 0.25 + 0.15)
        self.assertEqual(summary["unpricedModels"], [])

    def test_live_audio_tokens_use_audio_rates(self):
        cost = SessionCost()
        usage = LLMTokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000,
                              input_audio_tokens=1_000_000, output_audio_tokens=1_000_000)
        cost.add_llm_usage("models/gemini-4-live", usage)
        self.assertAlmostEqual(cost.summary()["totalUsd"], 3.00 + 12.00)

    def test_unknown_model_is_reported_not_guessed(self):
        cost = SessionCost()
        cost.add_llm_usage("brand-new-model", LLMTokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20))
        summary = cost.summary()
        self.assertEqual(summary["totalUsd"], 0)
        self.assertEqual(summary["unpricedModels"], ["brand-new-model"])


if __name__ == "__main__":
    unittest.main()
