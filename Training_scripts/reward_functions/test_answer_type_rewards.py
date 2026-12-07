"""Unit tests for answer-type-specific GRPO correctness rewards."""

from __future__ import annotations

import math
import unittest

from answer_type_rewards import (
    RewardMetadataError,
    score_mapwise_record,
    score_training_record,
    validate_mapwise_training_record,
)


def record(answer_type, gold, pred, **metadata):
    value = {
        "dataset": "mapwise", "country": "usa", "template_no": 1,
        "ground_truth_type": answer_type, "ground_truth": gold,
        "raw_response": f"Final answer: {pred}", "c_or_d": "d",
    }
    value.update(metadata)
    return value


class AnswerTypeRewardTests(unittest.TestCase):
    def score(self, answer_type, gold, pred, **metadata):
        return score_mapwise_record(record(answer_type, gold, pred, **metadata))

    def test_binary_exact_and_invalid(self):
        self.assertEqual(self.score("Binary", "Yes", "yes")["correctness_reward"], 1.0)
        self.assertEqual(self.score("Binary", "Yes", "maybe")["correctness_reward"], 0.0)

    def test_single_keeps_country_alias_exact_match(self):
        result = self.score("Single", "California", "CA")
        self.assertEqual(result["correctness_reward"], 1.0)
        self.assertEqual(result["strict_exact_match"], 1)
        self.assertEqual(
            self.score("Single", "Maharashtra", "MH", country="india")
            ["correctness_reward"], 1.0,
        )
        self.assertEqual(
            self.score("Single", "Inner Mongolia", "Nei Mongol", country="china")
            ["correctness_reward"], 1.0,
        )

    def test_count_ratio_boundaries_and_invalid(self):
        self.assertEqual(self.score("Count", "5", "3")["correctness_reward"], 0.6)
        self.assertEqual(self.score("Count", "0", "zero")["correctness_reward"], 1.0)
        self.assertEqual(self.score("Count", "5", "unknown")["correctness_reward"], 0.0)
        self.assertEqual(self.score("Count", "5", "-2")["correctness_reward"], 0.0)

    def test_discrete_range_remains_exact(self):
        exact = self.score("Range", "1,000 - 2,000", "1000 to 2000", c_or_d="d")
        partial = self.score("Range", "0 - 10", "5 - 10", c_or_d="d")
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertEqual(partial["correctness_reward"], 0.0)

    def test_continuous_range_iou_units_negative_and_disjoint(self):
        overlap = self.score("Range", "1,000 - 2k", "1.5k - 2,500", c_or_d="c")
        negative = self.score("Range", "-10 - 10", "0 - 20", c_or_d="c")
        disjoint = self.score("Range", "0 - 1", "2 - 3", c_or_d="c")
        self.assertTrue(math.isclose(overlap["correctness_reward"], 500 / 1500))
        self.assertTrue(math.isclose(negative["correctness_reward"], 10 / 30))
        self.assertEqual(disjoint["correctness_reward"], 0.0)

    def test_continuous_degenerate_intervals(self):
        same = self.score("Range", "5 - 5", "5 - 5", c_or_d="c")
        different = self.score("Range", "5 - 5", "6 - 6", c_or_d="c")
        self.assertEqual(same["correctness_reward"], 1.0)
        self.assertEqual(different["correctness_reward"], 0.0)

    def test_continuous_one_sided_terminal_bin_requires_exact_match(self):
        exact = self.score("Range", "> 10M", ">10m", c_or_d="c")
        wrong = self.score("Range", "> 10M", ">9m", c_or_d="c")
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertEqual(wrong["correctness_reward"], 0.0)

    def test_range_requires_metadata(self):
        with self.assertRaises(RewardMetadataError):
            self.score("Range", "0 - 10", "0 - 10", c_or_d="")

    def test_listing_unordered_partial_overprediction_and_empty(self):
        exact = self.score("List", "California, Oregon", "OR and CA", template_no=15)
        partial = self.score("List", "California, Oregon", "California", template_no=15)
        over = self.score(
            "List", "California, Oregon", "California, Oregon, Atlantis", template_no=15
        )
        empty = self.score("List", "None", "[]", template_no=15)
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertTrue(math.isclose(partial["correctness_reward"], 2 / 3))
        self.assertEqual(over["correctness_reward"], 0.8)
        self.assertEqual(empty["correctness_reward"], 1.0)
        self.assertIn("atlantis", over["normalized_prediction"])

    def test_listing_parse_failure_is_not_empty(self):
        row = record("List", "None", "ignored", template_no=15)
        row["raw_response"] = "Final answer:"
        self.assertEqual(score_mapwise_record(row)["correctness_reward"], 0.0)

    def test_ranking_direction_ties_and_partial_reward(self):
        exact = self.score(
            "List", "California < Oregon = Washington", "Washington = Oregon > California",
            template_no=43,
        )
        partial = self.score(
            "List", "California < Oregon < Washington", "California < Oregon",
            template_no=43,
        )
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertTrue(math.isclose(partial["rankwise_precision"], 2 / 3))
        self.assertTrue(math.isclose(partial["entity_f1"], 0.8))
        self.assertTrue(math.isclose(partial["correctness_reward"], (2 / 3) * 0.8))

    def test_ranking_extra_entity_is_penalized(self):
        result = self.score(
            "List", "California < Oregon", "California < Oregon < Atlantis",
            template_no=43,
        )
        self.assertEqual(result["rankwise_precision"], 1.0)
        self.assertEqual(result["entity_f1"], 0.8)
        self.assertEqual(result["correctness_reward"], 0.8)

    def test_ranking_duplicate_and_illegal_relation_fail(self):
        duplicate = self.score(
            "List", "California < Oregon", "California < Oregon = California",
            template_no=43,
        )
        illegal = self.score(
            "List", "California < Oregon", "California <= Oregon",
            template_no=43,
        )
        self.assertEqual(duplicate["correctness_reward"], 0.0)
        self.assertEqual(illegal["correctness_reward"], 0.0)

    def test_explicit_source_type_correction_does_not_change_raw_template(self):
        result = self.score(
            "List", "No", "no", template_no=43,
            reward_answer_type_override="Binary",
        )
        self.assertEqual(result["effective_answer_type"], "binary")
        self.assertEqual(result["correctness_reward"], 1.0)

    def test_binary_ablation_uses_strict_exact(self):
        row = record("Count", "5", "3")
        continuous = score_mapwise_record(row, mode="continuous")
        binary = score_mapwise_record(row, mode="binary")
        self.assertEqual(continuous["correctness_reward"], 0.6)
        self.assertEqual(binary["correctness_reward"], 0.0)
        self.assertEqual(binary["continuous_correctness_reward"], 0.6)

    def test_template_40_uses_unpaired_listing_entity_f1(self):
        exact = self.score(
            "List", "Tibet and Qinghai; Beijing and Tianjin",
            "Tianjin, Tibet, Beijing, Qinghai", template_no=40, country="china",
        )
        partial = self.score(
            "List", "Tibet and Qinghai; Beijing and Tianjin",
            "Tibet and Qinghai", template_no=40, country="china",
        )
        row = record(
            "List", "Tibet and Qinghai; Beijing and Tianjin",
            "Tibet and Qinghai", template_no=40, country="china",
        )
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertTrue(math.isclose(partial["correctness_reward"], 2 / 3))
        self.assertEqual(exact["effective_answer_type"], "list")
        self.assertIsNone(validate_mapwise_training_record(row))

    def test_listing_separators_preserve_place_names_with_conjunctions(self):
        oxford = self.score(
            "List", "California, Oregon, Washington",
            "California, Oregon, and Washington", template_no=40,
        )
        internal_and = self.score(
            "List", "Jammu & Kashmir, Himachal Pradesh",
            "Jammu and Kashmir and Himachal Pradesh",
            template_no=40, country="india",
        )
        long_internal_and = self.score(
            "List", "Dadra and Nagar Haveli and Daman and Diu; Goa",
            "Goa, Dadra & Nagar Haveli & Daman & Diu",
            template_no=40, country="india",
        )
        self.assertEqual(oxford["correctness_reward"], 1.0)
        self.assertEqual(internal_and["correctness_reward"], 1.0)
        self.assertEqual(long_internal_and["correctness_reward"], 1.0)


class MapVerseAnswerTypeRewardTests(unittest.TestCase):
    def score(self, answer_type, gold, pred, mode="continuous"):
        row = {
            "dataset": "mapverse",
            "ground_truth_type": answer_type,
            "ground_truth": gold,
            "raw_response": f"Final answer: {pred}",
        }
        return score_training_record(row, mode=mode)

    def test_boolean_remains_categorical_exact(self):
        self.assertEqual(self.score("Boolean", "Yes", "yes because it does")["correctness_reward"], 1.0)
        self.assertEqual(self.score("Boolean", "East", "West")["correctness_reward"], 0.0)

    def test_counting_uses_one_minus_normalized_euclidean_distance(self):
        result = self.score("Counting", "5", "3")
        self.assertTrue(math.isclose(result["correctness_reward"], 0.75))
        self.assertEqual(result["strict_exact_match"], 0)
        self.assertEqual(self.score("Counting", "zero", "0")["correctness_reward"], 1.0)

    def test_single_entity_uses_token_f1_but_preserves_strict_exact(self):
        partial = self.score("Single Entity", "New York City", "New York")
        self.assertTrue(math.isclose(partial["correctness_reward"], 0.8))
        self.assertEqual(partial["strict_exact_match"], 0)
        self.assertEqual(self.score("Single Entity", "California", "CA")["correctness_reward"], 1.0)

    def test_listing_uses_unordered_set_f1(self):
        exact = self.score("Listing", "Paris, London", "London and Paris")
        partial = self.score("Listing", "Paris, London", "Paris")
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertTrue(math.isclose(partial["correctness_reward"], 2 / 3))

    def test_ranking_uses_mapverse_prefix_precision(self):
        exact = self.score(
            "Ranking", "Albany, Boston, Chicago", "Albany, Boston, Chicago"
        )
        swapped = self.score(
            "Ranking", "Albany, Boston, Chicago", "Albany, Chicago, Boston"
        )
        self.assertEqual(exact["correctness_reward"], 1.0)
        self.assertTrue(math.isclose(swapped["correctness_reward"], (1 + 0.5 + 1) / 3))
        self.assertEqual(swapped["strict_exact_match"], 0)

    def test_reasoning_is_deterministic_token_f1(self):
        result = self.score("Reasoning", "north of Texas", "Texas is north")
        self.assertTrue(math.isclose(result["correctness_reward"], 2 / 3))
        self.assertIn("Gemini", result["evaluation_note"])

    def test_binary_mode_uses_strict_exact_for_mapverse(self):
        result = self.score("Single Entity", "New York City", "New York", mode="binary")
        self.assertEqual(result["correctness_reward"], 0.0)
        self.assertTrue(math.isclose(result["continuous_correctness_reward"], 0.8))


if __name__ == "__main__":
    unittest.main()
