"""FRIEDA's text judge, distance tolerance, and adjacent-cardinal rule."""

from __future__ import annotations

import time
from typing import Any, Mapping

from checkpoint_eval.evaluators.frieda_rules import evaluate_sample, load_orientation_map


def evaluate(sample: Mapping[str, Any], raw: str, final: str, judge: Any = None) -> dict[str, Any]:
    start = time.perf_counter()
    scored = evaluate_sample(sample, raw, judge=judge,
                             orientation_map=load_orientation_map())
    result = {
        "correct": int(scored["correct"]),
        "evaluator": scored["evaluator"],
        "evaluated_answer": scored["extracted_answer"],
        "evaluation_note": scored.get("evaluation_note", ""),
    }
    if scored.get("absolute_percentage_error") is not None:
        result["absolute_percentage_error"] = scored["absolute_percentage_error"]
    if scored["evaluator"] in {"llm_judge", "llm_judge_error"}:
        result["judge_seconds"] = (
            judge.last_seconds if hasattr(judge, "last_seconds")
            else time.perf_counter() - start
        )
    return result
