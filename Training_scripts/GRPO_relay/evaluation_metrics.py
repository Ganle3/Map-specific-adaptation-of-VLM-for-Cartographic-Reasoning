"""Answer-type breakdowns for GRPO checkpoint evaluation output.

This summarizes already-scored responses; it does not change reward rules or
the historical benchmark evaluator.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Mapping


MAPWISE_CONTINUOUS_METRIC_FIELDS = {
    "count": "mean_count_ratio",
    "range_continuous": "mean_interval_iou",
    "listing": "mean_entity_f1",
    "ranking": "mean_rwp_times_entity_f1",
}

MAPVERSE_CONTINUOUS_METRIC_FIELDS = {
    "count": "mean_one_minus_normalized_euclidean",
    "listing": "mean_entity_f1",
    "ranking": "mean_rwp",
    "reasoning": "mean_token_f1",
    "others": "mean_token_f1",
    "single": "mean_token_f1",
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


def _binary_gold(row: Mapping[str, Any]) -> str:
    evaluation = row["evaluation"]
    gold = str(evaluation.get("canonical_target") or "").casefold().strip()
    if gold not in {"yes", "no"}:
        match = re.match(r"^(yes|no)\b", str(row.get("ground_truth", "")).casefold().strip())
        gold = match.group(1) if match else gold
    return gold


def _binary_classification(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    labels = ("yes", "no")
    confusion = {gold: {pred: 0 for pred in (*labels, "invalid")}
                 for gold in labels}
    for row in rows:
        evaluation = row["evaluation"]
        # An unextractable prediction leaves canonical_target empty in the
        # reward record, but its ground truth still counts toward recall.
        gold = _binary_gold(row)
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


def _dataset(group: list[Mapping[str, Any]]) -> str:
    datasets = {str(row.get("dataset", "mapverse")).casefold().strip() for row in group}
    return datasets.pop() if len(datasets) == 1 else "mixed"


def _mean_detail(group: list[Mapping[str, Any]], field: str) -> float:
    return sum(float(row["evaluation"].get("reward_details", {}).get(field, 0.0))
               for row in group) / len(group)


def summarize_groups(
    rows: list[Mapping[str, Any]], field: str,
) -> dict[str, dict[str, Any]]:
    """Strict and continuous scores for a metadata dimension."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        key = "Unknown" if value is None or not str(value).strip() else str(value)
        grouped[key].append(row)
    result = {}
    for key, group in sorted(grouped.items()):
        total = len(group)
        strict = sum(int(row["evaluation"]["strict_exact_match"]) for row in group)
        result[key] = {
            "total": total,
            "strict_correct": strict,
            "accuracy": strict / total,
            "strict_exact_match_accuracy": strict / total,
            "mean_correctness_reward": sum(
                float(row["evaluation"]["correctness_reward"]) for row in group
            ) / total,
        }
    return result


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
            "dataset": _dataset(group),
            "total": count,
            "strict_correct": strict,
            "accuracy": strict / count,
            "strict_exact_match_accuracy": strict / count,
            "mean_correctness_reward": reward / count,
        }
        dataset = metrics["dataset"]
        metric_fields = (MAPVERSE_CONTINUOUS_METRIC_FIELDS
                         if dataset == "mapverse" else MAPWISE_CONTINUOUS_METRIC_FIELDS)
        named_metric = metric_fields.get(answer_type) if reward_mode == "continuous" else None
        if named_metric:
            metrics[named_metric] = reward / count
        if answer_type == "ranking" and reward_mode == "continuous":
            metrics["mean_rwp"] = _mean_detail(group, "rankwise_precision")
            if dataset != "mapverse":
                metrics["mean_entity_f1"] = _mean_detail(group, "entity_f1")
                metrics["mean_rwp_times_entity_f1"] = reward / count
        if answer_type == "listing" and reward_mode == "continuous" and dataset == "mapverse":
            metrics.update({
                "mean_entity_precision": _mean_detail(group, "entity_precision"),
                "mean_entity_recall": _mean_detail(group, "entity_recall"),
                "mean_entity_jaccard": _mean_detail(group, "entity_jaccard"),
                "mean_entity_f1": _mean_detail(group, "entity_f1"),
            })
        if answer_type == "single" and dataset == "mapverse":
            metrics["entity_match_accuracy"] = strict / count
        if answer_type == "binary":
            yes_no_rows = [row for row in group if _binary_gold(row) in {"yes", "no"}]
            categorical_rows = [row for row in group if row not in yes_no_rows]
            if yes_no_rows:
                classification = _binary_classification(yes_no_rows)
                metrics["yes_no_classification"] = {
                    "total": len(yes_no_rows),
                    **classification,
                }
                # Preserve the established MapWise all-binary schema.
                if not categorical_rows:
                    metrics.update(classification)
            if categorical_rows:
                categorical_correct = sum(int(
                    row["evaluation"]["strict_exact_match"]
                ) for row in categorical_rows)
                metrics["categorical_boolean"] = {
                    "total": len(categorical_rows),
                    "correct": categorical_correct,
                    "accuracy": categorical_correct / len(categorical_rows),
                }
        result[answer_type] = metrics
    return result
