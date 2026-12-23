"""Small configuration checks that do not load a VLM."""
from __future__ import annotations

import unittest

from train import prepare_argv


class EntrypointTests(unittest.TestCase):
    def test_default_uses_eight_relays(self):
        args = prepare_argv([])
        self.assertEqual(args[args.index("--num-relay-tokens") + 1], "8")

    def test_joint_run_fixes_dynamic_continuous_mode_and_keeps_controls(self):
        args = prepare_argv([
            "--num-relay-tokens", "4", "--learning-rate", "0.002",
            "--adapter-learning-rate", "0.000005",
        ])
        self.assertEqual(args[args.index("--policy-kind") + 1], "image_question_cot_shared")
        self.assertEqual(args[args.index("--placement") + 1], "dynamic_cot_relay")
        self.assertEqual(args[args.index("--correctness-reward-mode") + 1], "continuous")
        self.assertIn("--train-adapter", args)
        self.assertEqual(args[args.index("--num-relay-tokens") + 1], "4")
        self.assertEqual(args[args.index("--adapter-learning-rate") + 1], "0.000005")

    def test_relay_only_does_not_train_adapter(self):
        args = prepare_argv(["--relay-only", "--num-relay-tokens", "2"])
        self.assertNotIn("--relay-only", args)
        self.assertNotIn("--train-adapter", args)

    def test_fixed_reward_cannot_be_overridden(self):
        with self.assertRaises(ValueError):
            prepare_argv(["--correctness-reward-mode=binary"])


if __name__ == "__main__":
    unittest.main()
