"""One denominator and one efficiency inclusion rule across datasets."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean
from typing import Any, Mapping


EXTRA_METRICS = (
    "entity_f1", "entity_precision", "entity_recall", "rwp", "absolute_percentage_error",
)


def _finite_nonnegative(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def efficiency_reason(row: Mapping[str, Any]) -> str | None:
    """Match the prior FRIEDA exclusion of incomplete final answers."""
    raw = str(row.get("raw_response", "") or "").strip()
    final = str(row.get("final_answer", "") or "").strip()
    if not raw:
        return "empty_raw_response"
    if not final:
        return "missing_final_answer"
    if final == raw:
        return "final_answer_equals_raw_response"
    if _finite_nonnegative(row.get("inference_seconds")) is None:
        return "missing_or_invalid_time"
    if _finite_nonnegative(row.get("generated_tokens")) is None:
        return "missing_or_invalid_tokens"
    return None


def summarize_group(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    included = [row for row in rows if row.get("efficiency_exclusion_reason") is None]
    result: dict[str, Any] = {
        "total": len(rows),
        "correct": sum(int(row["correct"]) for row in rows),
        "accuracy": sum(int(row["correct"]) for row in rows) / len(rows) if rows else None,
        "efficiency": {
            "included": len(included),
            "excluded": len(rows) - len(included),
            "mean_inference_seconds": mean(float(row["inference_seconds"]) for row in included) if included else None,
            "mean_generated_tokens": mean(float(row["generated_tokens"]) for row in included) if included else None,
        },
    }
    judged = [float(row["judge_seconds"]) for row in rows if _finite_nonnegative(row.get("judge_seconds")) is not None]
    result["judge"] = {
        "judged": len(judged),
        "errors": sum(row.get("evaluator") == "llm_judge_error" for row in rows),
        "mean_judge_seconds": mean(judged) if judged else None,
        "total_judge_seconds": sum(judged),
    }
    for metric in EXTRA_METRICS:
        values = [float(row[metric]) for row in rows if _finite_nonnegative(row.get(metric)) is not None]
        if values:
            result[metric] = {"count": len(values), "mean": mean(values)}
    return result


def summarize(rows: list[Mapping[str, Any]], skipped_gold: Mapping[str, int]) -> dict[str, Any]:
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    exclusions: dict[str, int] = defaultdict(int)
    for row in rows:
        by_type[str(row.get("answer_type", "unknown"))].append(row)
        reason = row.get("efficiency_exclusion_reason")
        if reason:
            exclusions[str(reason)] += 1
    result = {
        "overall": summarize_group(rows),
        "by_answer_type": {name: summarize_group(group) for name, group in sorted(by_type.items())},
        "efficiency_exclusions": dict(sorted(exclusions.items())),
        "skipped_gold": dict(skipped_gold),
        "missing_predictions": sum(row.get("prediction_missing", False) for row in rows),
    }
    for field in ("structural", "semantic", "ability_level"):
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get(field) not in (None, ""):
                groups[str(row[field])].append(row)
        if groups:
            result[f"by_{field}"] = {
                name: summarize_group(group) for name, group in sorted(groups.items())
            }
    intersections: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        level = row.get("ability_level")
        if level not in (None, ""):
            intersections[str(level)][str(row.get("answer_type", "unknown"))].append(row)
    if intersections:
        result["by_ability_level_and_answer_type"] = {
            level: {kind: summarize_group(group) for kind, group in sorted(kinds.items())}
            for level, kinds in sorted(intersections.items())
        }
    return result
