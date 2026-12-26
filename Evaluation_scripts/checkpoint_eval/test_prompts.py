"""Checks for model-specific original-baseline response protocols."""

import unittest

from checkpoint_eval.prompts import build_prompt


class PromptStyleTests(unittest.TestCase):
    def test_direct_frieda_does_not_request_steps(self):
        prompt = build_prompt("frieda", "Where?", response_style="direct")
        self.assertIn("Answer directly without steps or explanation.", prompt)
        self.assertNotIn("Use no more than 15 reasoning steps", prompt)
        self.assertIn("Final answer: <answer>", prompt)

    def test_reasoning_mapwise_requests_visible_reasoning(self):
        prompt = build_prompt("mapwise", "Where?", response_style="reasoning")
        self.assertIn("Show your reasoning before the final answer", prompt)
        self.assertIn("Final answer: <answer>", prompt)

    def test_legacy_frieda_stays_unchanged(self):
        self.assertIn("Use no more than 15 reasoning steps",
                      build_prompt("frieda", "Where?"))


if __name__ == "__main__":
    unittest.main()
