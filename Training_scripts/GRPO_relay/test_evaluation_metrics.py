"""Unit tests for checkpoint evaluation's answer-type summaries."""

import unittest

from evaluation_metrics import summarize_answer_types, summarize_groups


def row(answer_type, reward, strict, *, gold="", pred="", range_kind="",
        details=None, dataset="mapwise", **metadata):
    return {
        "dataset": dataset,
        "answer_type": answer_type,
        "range_kind": range_kind,
        **metadata,
        "evaluation": {
            "effective_answer_type": answer_type,
            "correctness_reward": reward,
            "strict_exact_match": strict,
            "canonical_target": gold,
            "canonical_prediction": pred,
            "reward_details": details or {},
        },
    }


class EvaluationMetricsTests(unittest.TestCase):
    def test_count_accuracy_is_strict_not_ratio(self):
        metrics = summarize_answer_types([
            row("count", 1.0, 1), row("count", 0.5, 0),
        ])["count"]
        self.assertEqual(metrics["strict_exact_match_accuracy"], 0.5)
        self.assertEqual(metrics["mean_count_ratio"], 0.75)

    def test_range_listing_ranking_have_named_continuous_metrics(self):
        metrics = summarize_answer_types([
            row("range", 0.5, 0, range_kind="c"),
            row("range", 1.0, 1, range_kind="d"),
            row("list", 0.8, 0),
            row("rank", 0.4, 0,
                details={"rankwise_precision": 0.5, "entity_f1": 0.8}),
        ])
        self.assertEqual(metrics["range_continuous"]["mean_interval_iou"], 0.5)
        self.assertEqual(metrics["range_discrete"]["strict_exact_match_accuracy"], 1.0)
        self.assertEqual(metrics["listing"]["mean_entity_f1"], 0.8)
        self.assertEqual(metrics["ranking"]["mean_rwp_times_entity_f1"], 0.4)
        self.assertEqual(metrics["ranking"]["mean_rwp"], 0.5)
        self.assertEqual(metrics["ranking"]["mean_entity_f1"], 0.8)

    def test_binary_yes_no_precision_recall_f1_and_invalid(self):
        metrics = summarize_answer_types([
            row("binary", 1.0, 1, gold="yes", pred="yes"),
            row("binary", 0.0, 0, gold="yes", pred="no"),
            row("binary", 1.0, 1, gold="no", pred="no"),
            row("binary", 0.0, 0, gold="no", pred=""),
        ])["binary"]
        self.assertEqual(metrics["strict_exact_match_accuracy"], 0.5)
        self.assertEqual(metrics["invalid_predictions"], 1)
        self.assertEqual(metrics["per_class"]["yes"]["precision"], 1.0)
        self.assertEqual(metrics["per_class"]["yes"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["yes"]["f1"], 2 / 3)
        self.assertEqual(metrics["per_class"]["no"]["precision"], 0.5)
        self.assertEqual(metrics["per_class"]["no"]["recall"], 0.5)
        self.assertEqual(metrics["per_class"]["no"]["f1"], 0.5)

    def test_unextractable_binary_prediction_still_counts_as_false_negative(self):
        sample = row("binary", 0.0, 0)
        sample["ground_truth"] = "Yes"
        metrics = summarize_answer_types([sample])["binary"]
        binary = metrics["yes_no_classification"]
        self.assertEqual(binary["per_class"]["yes"]["support"], 1)
        self.assertEqual(binary["per_class"]["yes"]["recall"], 0.0)
        self.assertEqual(binary["invalid_predictions"], 1)

    def test_mapverse_ranking_uses_rwp_without_mapwise_entity_multiplier(self):
        metrics = summarize_answer_types([
            row("rank", 0.75, 0, dataset="mapverse",
                details={"rankwise_precision": 0.75}),
        ])["ranking"]
        self.assertEqual(metrics["mean_rwp"], 0.75)
        self.assertNotIn("mean_rwp_times_entity_f1", metrics)
        self.assertNotIn("mean_entity_f1", metrics)

    def test_mapverse_boolean_allows_categorical_labels(self):
        metrics = summarize_answer_types([
            row("binary", 1.0, 1, gold="yes", pred="yes", dataset="mapverse"),
            row("binary", 1.0, 1, gold="blue", pred="blue", dataset="mapverse"),
        ])["binary"]
        self.assertEqual(metrics["yes_no_classification"]["total"], 1)
        self.assertEqual(metrics["categorical_boolean"]["total"], 1)
        self.assertEqual(metrics["categorical_boolean"]["accuracy"], 1.0)

    def test_metadata_group_accuracy(self):
        metrics = summarize_groups([
            row("single", 1.0, 1, ability_level="L0"),
            row("single", 0.5, 0, ability_level="L0"),
            row("single", 1.0, 1, ability_level="L1"),
        ], "ability_level")
        self.assertEqual(metrics["L0"]["accuracy"], 0.5)
        self.assertEqual(metrics["L0"]["mean_correctness_reward"], 0.75)


if __name__ == "__main__":
    unittest.main()
