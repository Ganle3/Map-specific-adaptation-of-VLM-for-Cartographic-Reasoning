"""CPU-only checks for relay-bank ablation settings and report grouping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EVALUATION_ROOT = Path(__file__).resolve().parents[1]
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))

from checkpoint_eval.loaders.relay import selected_relay_rows
from checkpoint_eval.report import summarize
from checkpoint_eval.compare_ablations import MODES, compare


class RelayAblationTests(unittest.TestCase):
    def test_first_and_last_four_are_disjoint_and_cover_eight(self):
        bank = list(range(8))
        self.assertEqual(bank[selected_relay_rows("adapter_relay_first4", 8)], [0, 1, 2, 3])
        self.assertEqual(bank[selected_relay_rows("adapter_relay_last4", 8)], [4, 5, 6, 7])
        self.assertIsNone(selected_relay_rows("full", 8))
        with self.assertRaisesRegex(ValueError, "eight"):
            selected_relay_rows("adapter_relay_first4", 4)

    def test_ability_by_answer_type_intersection(self):
        rows = [
            {"ability_level": "L0", "answer_type": "Count", "correct": 1,
             "efficiency_exclusion_reason": "missing_final_answer"},
            {"ability_level": "L0", "answer_type": "Count", "correct": 0,
             "efficiency_exclusion_reason": "missing_final_answer"},
            {"ability_level": "L1", "answer_type": "Rank", "correct": 1,
             "efficiency_exclusion_reason": "missing_final_answer"},
        ]
        result = summarize(rows, {})
        self.assertEqual(result["by_ability_level_and_answer_type"]["L0"]["Count"]["accuracy"], 0.5)
        self.assertEqual(result["by_ability_level_and_answer_type"]["L1"]["Rank"]["total"], 1)

    def test_comparison_requires_same_gold_and_settings(self):
        reports = {}
        for mode in MODES:
            rows = [{"sample_id": "a", "ability_level": "L0", "answer_type": "Count",
                     "correct": int(mode == "full"),
                     "efficiency_exclusion_reason": "missing_final_answer"}]
            reports[mode] = {
                "metadata": {"dataset": "mapwise", "gold_sha256": "gold", "start_index": 0,
                             "limit": None, "judge_model": None, "judge_enabled": False,
                             "prediction_count": 1,
                             "run": {"model": "base", "checkpoint": "ckpt.pt",
                                     "checkpoint_components": mode}},
                "summary": summarize(rows, {}), "details": rows,
            }
        compared = compare(reports)
        self.assertEqual(len(compared), 16)
        overall_adapter = next(row for row in compared if row["group"] == "overall"
                               and row["mode"] == "adapter_only")
        self.assertEqual(overall_adapter["delta_accuracy_vs_full"], -1)
        reports["adapter_only"]["metadata"]["gold_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "gold"):
            compare(reports)


if __name__ == "__main__":
    unittest.main()
