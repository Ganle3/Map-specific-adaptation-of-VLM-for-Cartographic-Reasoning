"""Dataset-specific MapVerse GRPO reward routing."""

from typing import Any, Mapping

from . import answer_type_rewards as core


def score_mapverse_record(record: Mapping[str, Any], *, mode: str = "continuous") -> dict[str, Any]:
    if mode not in core.REWARD_MODES:
        raise ValueError(f"mode must be one of {core.REWARD_MODES}, got {mode!r}")
    response = record.get("final_answer") or record.get("raw_response") or ""
    pred = core.mapverse_exact.extract_final_answer(response)
    extraction_method = "mapverse_final_answer" if pred else "not_extractable"
    gold = str(record.get("ground_truth", "") or "").strip()
    effective_type = core._answer_type(record)
    declared_type = str(record.get("ground_truth_type", record.get("answer_type", ""))).strip()

    if not pred:
        result = core._base_result(
            score=0.0, strict=False, metric="not_extractable",
            gold="", pred="", note="No extractable final answer.",
        )
    elif effective_type == "binary":
        exact = core.mapverse_exact.evaluate_exact(pred, gold, "Boolean")
        result = core._base_result(
            score=float(exact["correct"]), strict=bool(exact["correct"]),
            metric="mapverse_boolean_exact",
            gold=exact["ground_truth_canonical"],
            pred=exact["prediction_canonical"],
        )
    elif effective_type == "count":
        result = core._mapverse_count_score(gold, pred)
    elif effective_type == "single":
        exact = core.mapverse_exact.evaluate_exact(pred, gold, "Single Entity")
        result = core._mapverse_text_score(gold, pred, answer_type="single_entity")
        if exact["correct"]:
            result["correctness_reward"] = 1.0
            result["strict_exact_match"] = 1
    elif effective_type == "list":
        result = core._mapverse_listing_score(gold, pred)
    elif effective_type == "rank":
        result = core._mapverse_ranking_score(gold, pred)
    elif effective_type in {"reasoning", "others"}:
        result = core._mapverse_text_score(gold, pred, answer_type=declared_type)
        result["evaluation_note"] = (
            "Deterministic token F1 replaces the original notebook's external "
            "Gemini equivalence judge for online GRPO reward."
        )
    else:
        raise core.RewardMetadataError(f"Unsupported MapVerse answer type {effective_type!r}")

    continuous_score = float(result["correctness_reward"])
    if mode == "binary":
        result["correctness_reward"] = float(result["strict_exact_match"])
        result["metric"] = f"{result['metric']}_binary_ablation"
    result.update({
        "reward_mode": mode,
        "continuous_correctness_reward": continuous_score,
        "effective_answer_type": effective_type,
        "declared_answer_type": declared_type,
        "evaluated_answer": pred,
        "answer_extraction_method": extraction_method,
    })
    return result


__all__ = ["score_mapverse_record"]
