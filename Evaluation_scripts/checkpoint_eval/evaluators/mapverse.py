"""Offline MapVerse: strict accuracy with optional list/rank diagnostics."""

from __future__ import annotations

from typing import Any, Mapping

from scoring.mapverse import score_mapverse_record


def evaluate(sample: Mapping[str, Any], raw: str, final: str, judge: Any = None) -> dict[str, Any]:
    record = dict(sample)
    record["raw_response"] = raw
    record["final_answer"] = final
    record["ground_truth"] = sample["gold_answer"]
    record["ground_truth_type"] = sample["answer_type"]
    scored = score_mapverse_record(record, mode="continuous")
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
        result["rwp"] = scored.get("rwp", 0.0)
    return result
