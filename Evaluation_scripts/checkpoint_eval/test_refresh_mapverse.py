"""Safety checks for reusing predictions after a gold-file replacement."""

from __future__ import annotations

import unittest

from refresh_mapverse_test import prepare_reuse, run_settings


def record(sample_id: str, **changes) -> dict:
    result = {
        "sample_id": sample_id,
        "dataset": "mapverse",
        "model": "Qwen/Qwen3-VL-8B-Thinking",
        "checkpoint": None,
        "backend_module": "checkpoint_eval.loaders.adapter_only",
        "load_in_4bit": True,
        "max_new_tokens": 10000,
        "thinking_mode": "auto",
        "max_pixels": 1000000,
        "exclude_reasoning": False,
        "response_style": "reasoning",
        "error": None,
    }
    result.update(changes)
    return result


class RefreshMapVerseTest(unittest.TestCase):
    def test_keeps_new_gold_order_and_omits_removed_id(self):
        old = [record("1"), record("2"), record("3")]
        gold = [{"sample_id": "3"}, {"sample_id": "1"}, {"sample_id": "4"}]
        self.assertEqual(
            [row["sample_id"] for row in prepare_reuse(old, gold, expected_reused=2)],
            ["3", "1"],
        )

    def test_requires_expected_overlap(self):
        with self.assertRaisesRegex(ValueError, "Expected 2 unchanged"):
            prepare_reuse([record("1")], [{"sample_id": "1"}], expected_reused=2)

    def test_rejects_mixed_settings_and_error_rows(self):
        with self.assertRaisesRegex(ValueError, "mix inference settings"):
            run_settings([record("1"), record("2", max_new_tokens=500)])
        with self.assertRaisesRegex(ValueError, "mix inference settings"):
            run_settings([record("1"), record("2", checkpoint_components="relay_only")])
        with self.assertRaisesRegex(ValueError, "inference error"):
            run_settings([record("1", error="OOM")])


if __name__ == "__main__":
    unittest.main()
