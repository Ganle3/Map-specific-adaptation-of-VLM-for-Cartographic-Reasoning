"""Dataset-specific MapWise GRPO reward routing."""

from __future__ import annotations

from typing import Any, Mapping

from . import answer_type_rewards as core


validate_mapwise_training_record = core.validate_mapwise_training_record


def score_mapwise_record(record: Mapping[str, Any], *, mode: str = "continuous") -> dict[str, Any]:
    if mode not in core.REWARD_MODES:
        raise ValueError(f"mode must be one of {core.REWARD_MODES}, got {mode!r}")
    template_no = int(record.get("template_no", -1))
    pred, extraction_method = core.mapwise_exact.resolve_prediction_answer(record)
    gold = str(record.get("ground_truth", "") or "").strip()
    country = core.mapwise_exact.normalize_country(record.get("country", ""))
    answer_type = core._answer_type(record)
    override = record.get("reward_answer_type_override")
    effective_type = (
        core._answer_type({"ground_truth_type": override}) if override
        else "rank" if template_no == 43 else answer_type
    )
    if not pred:
        result = core._base_result(
            score=0.0, strict=False, metric="not_extractable",
            gold="", pred="", note="No extractable final answer.",
        )
    elif effective_type == "binary":
        result = core._score_binary(gold, pred)
    elif effective_type == "single":
        result = core._score_single(gold, pred, country)
    elif effective_type == "count":
        result = core._score_count(gold, pred)
    elif effective_type == "range":
        range_kind = str(record.get("c_or_d", "")).casefold().strip()
        if range_kind not in {"c", "d"}:
            raise core.RewardMetadataError(
                "Range reward requires metadata c_or_d='c' or 'd'; refusing to infer it"
            )
        result = (
            core._score_continuous_range(gold, pred)
            if range_kind == "c" else core._score_discrete_range(gold, pred)
        )
    elif effective_type == "list":
        result = core._score_listing(gold, pred, country)
    elif effective_type == "rank":
        result = core._score_ranking(gold, pred, country)
    else:
        raise core.RewardMetadataError(f"Unsupported effective answer type {effective_type!r}")
    continuous_score = float(result["correctness_reward"])
    if mode == "binary":
        result["correctness_reward"] = float(result["strict_exact_match"])
        result["metric"] = f"{result['metric']}_binary_ablation"
    result.update({
        "reward_mode": mode,
        "continuous_correctness_reward": continuous_score,
        "effective_answer_type": effective_type,
        "evaluated_answer": pred,
        "answer_extraction_method": extraction_method,
    })
    return result


__all__ = ["score_mapwise_record", "validate_mapwise_training_record"]
