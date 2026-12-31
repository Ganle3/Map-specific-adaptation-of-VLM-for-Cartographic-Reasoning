"""Dependency-free regression checks for the unified offline contract."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

EVALUATION_ROOT = Path(__file__).resolve().parents[1]
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))
from checkpoint_eval.evaluate import evaluate


class CheckpointEvaluationTests(unittest.TestCase):
    def run_case(self, dataset: str, gold: object, predictions: object, **kwargs):
        gold_path = Path("gold.json")
        prediction_path = Path("predictions.json")
        def read_text(path: Path, **_: object) -> str:
            return json.dumps(gold if path == gold_path else predictions)
        def read_bytes(path: Path) -> bytes:
            return read_text(path).encode("utf-8")
        with patch.object(Path, "read_text", read_text), patch.object(Path, "read_bytes", read_bytes):
            return evaluate(dataset, gold_path, prediction_path, no_judge=True, **kwargs)

    def test_slice_scores_only_requested_samples(self):
        gold = [
            {"source_index": 1, "question": "How many?", "ground_truth": "3",
             "ground_truth_type": "Count", "country": "usa", "template_no": 1},
            {"source_index": 2, "question": "How many?", "ground_truth": "2",
             "ground_truth_type": "Count", "country": "usa", "template_no": 1},
        ]
        predictions = [{"sample_id": "2", "raw_response": "Final answer: 2"}]
        result = self.run_case("mapwise", gold, predictions, start_index=1, limit=1)
        self.assertEqual(result["summary"]["overall"]["total"], 1)
        self.assertEqual(result["summary"]["overall"]["accuracy"], 1)
        self.assertEqual(result["metadata"]["start_index"], 1)

    def test_mapwise_accuracy_and_efficiency_denominator(self):
        gold = [
            {"source_index": 1, "question": "How many?", "ground_truth": "3",
             "ground_truth_type": "Count", "country": "usa", "template_no": 1},
            {"source_index": 2, "question": "How many?", "ground_truth": "2",
             "ground_truth_type": "Count", "country": "usa", "template_no": 1},
        ]
        predictions = [
            {"sample_id": "1", "raw_response": "reasoning\nFinal answer: 3",
             "final_answer": "3", "generated_tokens": 12, "inference_seconds": 2.0},
            {"sample_id": "2", "raw_response": "No final response", "final_answer": "",
             "generated_tokens": 500, "inference_seconds": 60.0},
        ]
        summary = self.run_case("mapwise", gold, predictions)["summary"]
        self.assertEqual(summary["overall"]["accuracy"], 0.5)
        self.assertEqual(summary["by_answer_type"]["Count"]["total"], 2)
        self.assertEqual(summary["overall"]["efficiency"]["included"], 1)
        self.assertEqual(summary["overall"]["efficiency"]["mean_generated_tokens"], 12)
        self.assertEqual(summary["overall"]["efficiency"]["mean_inference_seconds"], 2)

    def test_mapverse_reasoning_is_rejected(self):
        gold = [{"source_row": 1, "question": "Why?", "correct_answer": "Because",
                 "answer_type": "Reasoning"}]
        with self.assertRaisesRegex(ValueError, "Reasoning"):
            self.run_case("mapverse", gold, [])

    def test_mapverse_reasoning_can_be_explicitly_excluded(self):
        gold = [
            {"source_row": 1, "question": "Why?", "correct_answer": "Because",
             "answer_type": "Reasoning"},
            {"source_row": 2, "question": "How many?", "correct_answer": "2",
             "answer_type": "Counting"},
        ]
        predictions = [{"sample_id": "2", "raw_response": "Final answer: 2"}]
        result = self.run_case("mapverse", gold, predictions, exclude_reasoning=True)
        self.assertEqual(result["summary"]["overall"]["total"], 1)
        self.assertEqual(result["summary"]["skipped_gold"]["reasoning_excluded"], 1)

    def test_mapwise_rank_and_mislabeled_yes_no(self):
        gold = [
            {"source_index": 1, "question": "Rank the states", "ground_truth": "A < B < C",
             "ground_truth_type": "List", "template_no": 43, "country": "usa"},
            {"source_index": 2, "question": "Yes or no: the map depicts absolute values.",
             "ground_truth": "Yes", "ground_truth_type": "List", "template_no": 43,
             "country": "usa"},
        ]
        predictions = [
            {"sample_id": "1", "raw_response": "Final answer: A < B < C", "final_answer": "A < B < C"},
            {"sample_id": "2", "raw_response": "Final answer: Yes", "final_answer": "Yes"},
        ]
        result = self.run_case("mapwise", gold, predictions)
        self.assertEqual(result["summary"]["overall"]["accuracy"], 1)
        self.assertEqual(result["summary"]["by_answer_type"]["Rank"]["rwp"]["mean"], 1)
        self.assertEqual(result["summary"]["by_answer_type"]["Binary"]["total"], 1)

    def test_mapverse_boolean_not_assumed_yes_no(self):
        gold = [{"source_row": 1, "question": "Which color?", "correct_answer": "Pink",
                 "answer_type": "Boolean"}]
        predictions = [{"sample_id": "1", "raw_response": "Final answer: Pink",
                        "final_answer": "Pink"}]
        result = self.run_case("mapverse", gold, predictions)
        self.assertEqual(result["summary"]["overall"]["accuracy"], 1)

    def test_historical_relay_dataset_index_requires_question_match(self):
        gold = [{"source_row": 4, "question": "Which color?", "correct_answer": "Pink",
                 "answer_type": "Boolean"}]
        predictions = [{"dataset_index": 1, "question": "Which color?",
                        "response": "Final answer: Pink"}]
        self.assertEqual(self.run_case("mapverse", gold, predictions)["summary"]["overall"]["accuracy"], 1)
        predictions[0]["question"] = "Another question"
        with self.assertRaisesRegex(ValueError, "question does not match"):
            self.run_case("mapverse", gold, predictions)

    def test_mapverse_list_precision_recall_include_missing_final(self):
        gold = [
            {"source_row": 1, "question": "List them", "correct_answer": "Alpha, Beta",
             "answer_type": "Listing", "ability_level": "L2"},
            {"source_row": 2, "question": "List more", "correct_answer": "Gamma, Delta",
             "answer_type": "Listing", "ability_level": "L2"},
        ]
        predictions = [
            {"sample_id": "1", "raw_response": "Final answer: Alpha", "final_answer": "Alpha"},
            {"sample_id": "2", "raw_response": "No final answer"},
        ]
        summary = self.run_case("mapverse", gold, predictions)["summary"]
        listing = summary["by_answer_type"]["Listing"]
        self.assertEqual(listing["entity_precision"]["count"], 2)
        self.assertEqual(listing["entity_precision"]["mean"], 0.5)
        self.assertEqual(listing["entity_recall"]["mean"], 0.25)
        self.assertEqual(summary["by_ability_level_and_answer_type"]["L2"]["Listing"]["total"], 2)

    def test_frieda_cardinal_tolerance(self):
        gold = [{"question_ref": "q_1", "question_text": "Direction?",
                 "expected_answer": "North", "answer_type": "cardinal"}]
        predictions = [{"sample_id": "q_1", "raw_response": "Final answer: North East",
                        "final_answer": "North East"}]
        self.assertEqual(self.run_case("frieda", gold, predictions)["summary"]["overall"]["accuracy"], 1)

    def test_frieda_distance_tolerance_and_metric(self):
        gold = [{"question_ref": "q_2", "question_text": "Distance?",
                 "expected_answer": "10 km", "answer_type": "distance"}]
        predictions = [{"sample_id": "q_2", "raw_response": "Final answer: 11 km",
                        "final_answer": "11 km"}]
        summary = self.run_case("frieda", gold, predictions)["summary"]
        self.assertEqual(summary["overall"]["accuracy"], 1)
        self.assertAlmostEqual(summary["by_answer_type"]["distance"]["absolute_percentage_error"]["mean"], 0.1)

    def test_visqam_verify_rule(self):
        gold = {"images": [{"id": 1, "file_name": "./images/map.png", "qa_annotations": [
            {"question": "Is it there?", "answer": "Yes, it is.",
             "structural": "verify", "semantic": "object"}]}]}
        predictions = [{"sample_id": "1:0", "raw_response": "Final answer: Yes",
                        "final_answer": "Yes"}]
        summary = self.run_case("visqam", gold, predictions)["summary"]
        self.assertEqual(summary["overall"]["accuracy"], 1)
        self.assertEqual(summary["by_semantic"]["object"]["total"], 1)


if __name__ == "__main__":
    unittest.main()
