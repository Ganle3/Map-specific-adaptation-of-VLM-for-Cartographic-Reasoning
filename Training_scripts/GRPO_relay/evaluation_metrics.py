"""Answer-type breakdowns for GRPO checkpoint evaluation output.

This summarizes already-scored responses; it does not change reward rules or
the historical benchmark evaluator.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Mapping


CONTINUOUS_METRIC_FIELDS = {
    "count": "mean_count_ratio",
    "range_continuous": "mean_interval_iou",
    "listing": "mean_entity_f1",
    "ranking": "mean_rwp_times_entity_f1",
}


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _effective_type(row: Mapping[str, Any]) -> str:
    evaluation = row["evaluation"]
    answer_type = str(
        evaluation.get("effective_answer_type")
        or evaluation.get("reward_details", {}).get("effective_answer_type")
        or row.get("effective_answer_type")
        or row.get("answer_type", "")
    ).casefold().strip()
    answer_type = {"list": "listing", "rank": "ranking"}.get(
        answer_type, answer_type)
    if answer_type != "range":
        return answer_type
    range_kind = str(row.get("range_kind", "")).casefold().strip()
    if range_kind == "c":
        return "range_continuous"
    if range_kind == "d":
        return "range_discrete"
    metric = str(evaluation.get("metric", ""))
    if metric == "continuous_range_iou":
        return "range_continuous"
    if metric == "discrete_range_exact_match":
        return "range_discrete"
    return "range_unknown"


def _binary_classification(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    labels = ("yes", "no")
    confusion = {gold: {pred: 0 for pred in (*labels, "invalid")}
                 for gold in labels}
    for row in rows:
        evaluation = row["evaluation"]
        gold = str(evaluation.get("canonical_target") or "").casefold().strip()
        if gold not in labels:
            # An unextractable prediction leaves canonical_target empty in the
            # reward record, but its ground truth still counts toward recall.
            raw_gold = str(row.get("ground_truth", "")).casefold().strip()
            match = re.match(r"^(yes|no)\b", raw_gold)
            gold = match.group(1) if match else gold
        pred = str(evaluation.get("canonical_prediction") or "").casefold().strip()
        if gold not in labels:
            raise ValueError(f"Invalid binary ground truth in evaluation: {gold!r}")
        confusion[gold][pred if pred in labels else "invalid"] += 1
    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[gold][label] for gold in labels)
        precision = _safe_ratio(tp, predicted)
        recall = _safe_ratio(tp, support)
        per_class[label] = {
            "support": support,
            "predicted": predicted,
            "precision": precision,
            "recall": recall,
            "f1": _safe_ratio(2 * precision * recall, precision + recall),
        }
    return {"per_class": per_class, "confusion_matrix": confusion,
            "invalid_predictions": sum(confusion[gold]["invalid"] for gold in labels)}


def summarize_answer_types(
    rows: list[Mapping[str, Any]], *, reward_mode: str = "continuous",
) -> dict[str, dict[str, Any]]:
    """Return strict accuracy and partial-credit metrics by effective QA type."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_effective_type(row)].append(row)
    result = {}
    for answer_type, group in sorted(grouped.items()):
        count = len(group)
        strict = sum(int(row["evaluation"]["strict_exact_match"]) for row in group)
        reward = sum(float(row["evaluation"]["correctness_reward"]) for row in group)
        metrics: dict[str, Any] = {
            "total": count,
            "strict_correct": strict,
            "strict_exact_match_accuracy": strict / count,
            "mean_correctness_reward": reward / count,
        }
        named_metric = (CONTINUOUS_METRIC_FIELDS.get(answer_type)
                        if reward_mode == "continuous" else None)
        if named_metric:
            metrics[named_metric] = reward / count
        if answer_type == "ranking" and reward_mode == "continuous":
            metrics["mean_rwp"] = sum(float(row["evaluation"].get(
                "reward_details", {}).get("rankwise_precision", 0.0)) for row in group) / count
            metrics["mean_entity_f1"] = sum(float(row["evaluation"].get(
                "reward_details", {}).get("entity_f1", 0.0)) for row in group) / count
        if answer_type == "binary":
            metrics.update(_binary_classification(group))
        result[answer_type] = metrics
    return result
