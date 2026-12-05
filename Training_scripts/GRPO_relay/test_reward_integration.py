"""Training-pipeline integration tests for continuous correctness rewards."""

from __future__ import annotations

import unittest
from pathlib import Path

from data import MapQuestion, evaluate_answer


class RewardIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.item = MapQuestion(
            sample_id="count_partial",
            image_path=Path("unused.png"),
            question="How many states?",
            answer="5",
            answer_type="Count",
            metadata={
                "dataset": "mapwise", "country": "usa", "template_no": 1,
                "c_or_d": "d", "qa_id": "count_partial",
            },
        )

    def test_continuous_float_survives_reward_aggregation(self):
        result = evaluate_answer(
            "Final answer: 3", self.item, correctness_reward_mode="continuous"
        )
        self.assertEqual(result["correctness_reward"], 0.6)
        self.assertEqual(result["reward"], 0.6)
        self.assertEqual(result["total_reward"], 0.6)
        self.assertEqual(result["strict_exact_match"], 0)
        self.assertEqual(result["format_reward"], 0.0)
        self.assertEqual(result["loop_penalty"], 0.0)

    def test_binary_ablation_remains_zero_one(self):
        partial = evaluate_answer(
            "Final answer: 3", self.item, correctness_reward_mode="binary"
        )
        exact = evaluate_answer(
            "Final answer: 5", self.item, correctness_reward_mode="binary"
        )
        self.assertEqual(partial["reward"], 0.0)
        self.assertEqual(exact["reward"], 1.0)

    def test_default_path_remains_historical_benchmark_evaluator(self):
        result = evaluate_answer("Final answer: 3", self.item)
        self.assertEqual(result["reward"], 0.0)
        self.assertEqual(result["reward_mode"], "benchmark_exact")
        self.assertEqual(result["evaluator"], "unified_evaluation_exact")


if __name__ == "__main__":
    unittest.main()
