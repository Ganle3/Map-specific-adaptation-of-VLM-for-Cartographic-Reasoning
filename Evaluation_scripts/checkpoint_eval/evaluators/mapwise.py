"""Offline MapWise: strict accuracy plus separate list/rank diagnostics."""

from __future__ import annotations

from typing import Any, Mapping

from scoring.mapwise import score_mapwise_record


def evaluate(sample: Mapping[str, Any], raw: str, final: str, judge: Any = None) -> dict[str, Any]:
    record = dict(sample)
    record["raw_response"] = raw
    record["final_answer"] = final
    scored = score_mapwise_record(record, mode="continuous")
    result = {
        "correct": int(scored["strict_exact_match"]),
        "evaluator": scored["metric"],
        "evaluated_answer": scored["evaluated_answer"],
        "evaluation_note": scored.get("evaluation_note", ""),
    }
    if scored["effective_answer_type"] == "list":
        for metric in ("entity_f1", "entity_precision", "entity_recall"):
            result[metric] = scored.get(metric, 0.0)
    elif scored["effective_answer_type"] == "rank":
        result["rwp"] = scored.get("rankwise_precision", 0.0)
        result["entity_f1"] = scored.get("entity_f1", 0.0)
    return result
