"""Answer-type-specific correctness rewards for GRPO training.

This module deliberately reuses parsing and normalization from the established
benchmark evaluators without modifying their historical scoring behavior.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping


VLM_ROOT = Path(__file__).resolve().parents[2]
EXACT_ROOT = VLM_ROOT / "Evaluation_scripts" / "GRPO_ablation"
if str(EXACT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXACT_ROOT))

import mapverse_evaluation_exact as mapverse_exact  # noqa: E402
import mapwise_evaluation_exact as mapwise_exact  # noqa: E402


def _load_benchmark_mapwise_module():
    path = VLM_ROOT / "Evaluation_scripts" / "mapwise_evaluation.py"
    name = "_training_reward_mapwise_benchmark_parser"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MAPWise parser from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mapwise_parser = _load_benchmark_mapwise_module()

REWARD_MODES = ("binary", "continuous")
EMPTY_LIST_MARKERS = {
    "none", "no state", "no states", "no entity", "no entities",
    "empty", "empty set", "nil", "n a", "na",
}


class RewardMetadataError(ValueError):
    """Raised when a reward cannot be selected safely from record metadata."""


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _base_result(
    *, score: float, strict: bool, metric: str, gold: Any, pred: Any,
    note: str = "", **extra: Any,
) -> dict[str, Any]:
    result = {
        "correctness_reward": _clamp01(score),
        "strict_exact_match": int(bool(strict)),
        "metric": metric,
        "normalized_ground_truth": gold,
        "normalized_prediction": pred,
        "evaluation_note": note,
    }
    result.update(extra)
    return result


def _explicit_empty(value: Any) -> bool:
    raw = str(value or "").strip()
    if raw in {"[]", "{}", "()", "-"}:
        return True
    return mapwise_exact.normalize_text(raw) in EMPTY_LIST_MARKERS


def _parse_listing(value: Any, country: Any) -> tuple[set[str] | None, str]:
    raw = str(value or "").strip()
    if not raw:
        return None, "missing"
    if _explicit_empty(raw):
        return set(), "explicit_empty"
    # A ranking expression must not be silently reinterpreted as a listing.
    if re.search(r"(?:<=|>=|<|>|=)", raw):
        return None, "ranking_expression_in_listing"
    # The reused evaluator already protects official place names containing
    # conjunctions (for example, "Jammu & Kashmir") before it treats ``and``
    # as a list separator.  Normalize Oxford-list separators here so an answer
    # such as "California, Oregon, and Washington" does not leave a spurious
    # entity named "and washington".
    raw = re.sub(r"([,;])\s*(?:and|&)\s+", r"\1 ", raw, flags=re.I)
    items = mapwise_exact.split_answer_items(raw, country)
    if not items:
        return None, "parse_failure"
    # Unknown entities are intentionally retained by canonicalize_item, so
    # overprediction remains visible in the F1 denominator.
    return set(items), "parsed"


def _entity_f1(gold: set[str], pred: set[str]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    return 2.0 * len(gold & pred) / (len(gold) + len(pred))


def _strict_ranking_parse(
    value: Any, country: Any,
) -> tuple[list[set[str]] | None, str]:
    text, _ = mapwise_parser.normalize_ranking_expression(value)
    if not text:
        return None, "missing"
    parts = mapwise_parser.RANK_OPERATOR_PATTERN.split(text)
    if len(parts) < 3 or len(parts) % 2 == 0:
        return None, "missing_or_invalid_relation"
    operators = parts[1::2]
    # The training contract supports strict rank and tie relations only.
    if any(operator not in {"<", ">", "="} for operator in operators):
        return None, "unsupported_relation"
    items = [
        mapwise_parser.canonicalize_item(parts[index], country)
        for index in range(0, len(parts), 2)
    ]
    if any(not item for item in items):
        return None, "invalid_entity"
    if len(items) != len(set(items)):
        return None, "duplicate_entity"
    groups, _ = mapwise_parser.parse_ranking_with_metadata(value, country)
    if groups is None:
        return None, "inconsistent_direction"
    return groups, "parsed"


def _score_binary(gold: str, pred: str) -> dict[str, Any]:
    result = mapwise_exact.evaluate_binary_exact(gold, pred)
    return _base_result(
        score=float(result["strict_exact_match"]),
        strict=bool(result["strict_exact_match"]),
        metric=result["metric"],
        gold=result["normalized_ground_truth"],
        pred=result["normalized_prediction"],
        note=result.get("evaluation_note", ""),
    )


def _score_single(gold: str, pred: str, country: Any) -> dict[str, Any]:
    result = mapwise_exact.evaluate_single_exact(gold, pred, country)
    return _base_result(
        score=float(result["strict_exact_match"]),
        strict=bool(result["strict_exact_match"]),
        metric=result["metric"],
        gold=result["normalized_ground_truth"],
        pred=result["normalized_prediction"],
        note=result.get("evaluation_note", ""),
    )


def _score_count(gold: str, pred: str) -> dict[str, Any]:
    g = mapwise_exact.parse_count(gold)
    p = mapwise_exact.parse_count(pred)
    valid = g is not None and p is not None and g >= 0 and p >= 0
    strict = valid and g == p
    if not valid:
        score = 0.0
    elif g == 0 and p == 0:
        score = 1.0
    elif max(g, p) == 0:
        score = 0.0
    else:
        score = min(g, p) / max(g, p)
    return _base_result(
        score=score, strict=strict, metric="count_ratio",
        gold=g, pred=p,
        note="Invalid or negative counts receive zero." if not valid else "",
    )


def _score_discrete_range(gold: str, pred: str) -> dict[str, Any]:
    result = mapwise_exact.evaluate_range_exact(gold, pred)
    return _base_result(
        score=float(result["strict_exact_match"]),
        strict=bool(result["strict_exact_match"]),
        metric="discrete_range_exact_match",
        gold=result["normalized_ground_truth"],
        pred=result["normalized_prediction"],
        note=result.get("evaluation_note", ""),
    )


def _score_continuous_range(gold: str, pred: str) -> dict[str, Any]:
    gold_surface = mapwise_exact.normalize_range_surface(gold)
    pred_surface = mapwise_exact.normalize_range_surface(pred)
    # Some continuous legends have a real one-sided terminal bin (e.g. >10M).
    # Such a category is not a finite interval, so IoU is undefined; retain
    # normalized exact match for that case instead of inventing an endpoint.
    if gold_surface and gold_surface == pred_surface:
        return _base_result(
            score=1.0, strict=True, metric="continuous_range_iou",
            gold=gold_surface, pred=pred_surface,
            note="Normalized exact match; IoU is unnecessary or interval is one-sided.",
        )
    g = _parse_numeric_interval(gold)
    p = _parse_numeric_interval(pred)
    if g is None or p is None:
        return _base_result(
            score=0.0, strict=False, metric="continuous_range_iou",
            gold=list(g) if g is not None else None,
            pred=list(p) if p is not None else None,
            note="Both answers must parse as two-ended numeric intervals.",
        )
    strict = mapwise_exact.ranges_exact(g, p)
    g_length = max(0.0, g[1] - g[0])
    p_length = max(0.0, p[1] - p[0])
    union_left = min(g[0], p[0])
    union_right = max(g[1], p[1])
    union = max(0.0, union_right - union_left)
    intersection = max(0.0, min(g[1], p[1]) - max(g[0], p[0]))
    if g_length == 0.0 and p_length == 0.0:
        score = 1.0 if strict else 0.0
    elif union == 0.0:
        score = 0.0
    else:
        score = intersection / union
    return _base_result(
        score=score, strict=strict, metric="continuous_range_iou",
        gold=list(g), pred=list(p),
        intersection_length=intersection, union_length=union,
    )


def _parse_numeric_interval(value: Any) -> tuple[float, float] | None:
    """Parse a bounded interval or a single numeric degenerate interval."""
    bounded = mapwise_exact.parse_semantic_range(value)
    if bounded is not None:
        return bounded
    values = mapwise_exact._extract_numeric_tokens(value)
    if len(values) == 1 and not re.search(r"[<>]", str(value)):
        return values[0], values[0]
    return None


def _score_listing(gold: str, pred: str, country: Any) -> dict[str, Any]:
    g, gold_status = _parse_listing(gold, country)
    p, pred_status = _parse_listing(pred, country)
    if g is None or p is None:
        return _base_result(
            score=0.0, strict=False, metric="listing_entity_f1",
            gold=sorted(g) if g is not None else None,
            pred=sorted(p) if p is not None else None,
            note=f"gold_parse={gold_status}; prediction_parse={pred_status}",
            entity_f1=0.0,
        )
    f1 = _entity_f1(g, p)
    return _base_result(
        score=f1, strict=g == p, metric="listing_entity_f1",
        gold=sorted(g), pred=sorted(p), entity_f1=f1,
        gold_parse_status=gold_status, prediction_parse_status=pred_status,
    )


def _score_ranking(gold: str, pred: str, country: Any) -> dict[str, Any]:
    g, gold_status = _strict_ranking_parse(gold, country)
    p, pred_status = _strict_ranking_parse(pred, country)
    if g is None or p is None:
        return _base_result(
            score=0.0, strict=False, metric="ranking_rwp_times_entity_f1",
            gold=[sorted(group) for group in g] if g is not None else None,
            pred=[sorted(group) for group in p] if p is not None else None,
            note=f"gold_parse={gold_status}; prediction_parse={pred_status}",
            rankwise_precision=0.0, entity_f1=0.0,
        )
    rwp, per_rank = mapwise_parser.rankwise_precision(g, p)
    gold_entities = set().union(*g) if g else set()
    pred_entities = set().union(*p) if p else set()
    entity_f1 = _entity_f1(gold_entities, pred_entities)
    score = rwp * entity_f1
    strict = mapwise_parser.exact_rank_match(g, p)
    return _base_result(
        score=score, strict=strict, metric="ranking_rwp_times_entity_f1",
        gold=[sorted(group) for group in g],
        pred=[sorted(group) for group in p],
        rankwise_precision=rwp, rank_precisions=per_rank,
        entity_f1=entity_f1,
    )


def _answer_type(record: Mapping[str, Any]) -> str:
    raw = str(
        record.get("ground_truth_type", record.get("answer_type", ""))
    ).casefold().strip()
    aliases = {
        "boolean": "binary", "binary": "binary",
        "counting": "count", "count": "count",
        "single entity": "single", "single": "single",
        "range": "range", "list": "list", "listing": "list",
        "rank": "rank", "ranking": "rank",
    }
    if raw not in aliases:
        raise RewardMetadataError(f"Unsupported answer type {raw!r}")
    return aliases[raw]


def validate_mapwise_training_record(record: Mapping[str, Any]) -> str | None:
    """Return a skip reason for intentionally excluded or malformed rows."""
    template_no = int(record.get("template_no", -1))
    answer_type = _answer_type(record)
    gold = str(record.get("ground_truth", record.get("correct_answer", "")) or "").strip()
    country = record.get("country", "")
    if answer_type == "range" and str(record.get("c_or_d", "")).casefold() not in {"c", "d"}:
        return "missing_range_c_or_d"
    if answer_type == "binary" and mapwise_exact.parse_binary(gold) is None:
        return "invalid_binary_ground_truth"
    if answer_type == "count":
        count = mapwise_exact.parse_count(gold)
        if count is None or count < 0:
            return "invalid_count_ground_truth"
    if answer_type == "range" and _parse_numeric_interval(gold) is None:
        surface = mapwise_exact.normalize_range_surface(gold)
        one_sided = re.fullmatch(
            r"[<>]=?[+-]?(?:\d+(?:\.\d*)?|\.\d+)[km]?%?", surface
        ) is not None
        segments = [part.strip() for part in str(gold).split(";")]
        multiple_intervals = len(segments) > 1 and all(
            mapwise_exact.parse_semantic_range(part) is not None for part in segments
        )
        exact_only_category = mapwise_exact.normalize_text(gold) in {"n a", "na", "none"}
        count_like_question = bool(re.match(
            r"^\s*(?:how many|count)\b", str(record.get("question", "")), flags=re.I
        ))
        if count_like_question or not (one_sided or multiple_intervals or exact_only_category):
            return "invalid_range_ground_truth"
    if template_no == 43:
        parsed, status = _strict_ranking_parse(gold, country)
        if parsed is None:
            return f"invalid_ranking_ground_truth:{status}"
    elif answer_type == "list":
        parsed, status = _parse_listing(gold, country)
        if parsed is None:
            return f"invalid_listing_ground_truth:{status}"
        # Known source corruption: binary questions mislabeled as List.
        if mapwise_exact.parse_binary(gold) is not None and re.match(
            r"^\s*(?:yes\s+or\s+no|are|does|do|is|has|have|can|could|was|were)\b",
            str(record.get("question", "")), flags=re.I,
        ):
            return "binary_question_mislabeled_as_list"
    return None


def score_mapwise_record(
    record: Mapping[str, Any], *, mode: str = "continuous",
) -> dict[str, Any]:
    """Score one MAPWise response without mutating the benchmark evaluator."""
    if mode not in REWARD_MODES:
        raise ValueError(f"mode must be one of {REWARD_MODES}, got {mode!r}")
    template_no = int(record.get("template_no", -1))

    pred, extraction_method = mapwise_exact.resolve_prediction_answer(record)
    gold = str(record.get("ground_truth", "") or "").strip()
    country = mapwise_exact.normalize_country(record.get("country", ""))
    answer_type = _answer_type(record)
    override = record.get("reward_answer_type_override")
    effective_type = (
        _answer_type({"ground_truth_type": override}) if override
        else "rank" if template_no == 43 else answer_type
    )

    if not pred:
        result = _base_result(
            score=0.0, strict=False, metric="not_extractable",
            gold="", pred="", note="No extractable final answer.",
        )
    elif effective_type == "binary":
        result = _score_binary(gold, pred)
    elif effective_type == "single":
        result = _score_single(gold, pred, country)
    elif effective_type == "count":
        result = _score_count(gold, pred)
    elif effective_type == "range":
        range_kind = str(record.get("c_or_d", "")).casefold().strip()
        if range_kind not in {"c", "d"}:
            raise RewardMetadataError(
                "Range reward requires metadata c_or_d='c' or 'd'; refusing to infer it"
            )
        result = (
            _score_continuous_range(gold, pred)
            if range_kind == "c" else _score_discrete_range(gold, pred)
        )
    elif effective_type == "list":
        result = _score_listing(gold, pred, country)
    elif effective_type == "rank":
        result = _score_ranking(gold, pred, country)
    else:  # pragma: no cover - guarded by _answer_type
        raise RewardMetadataError(f"Unsupported effective answer type {effective_type!r}")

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


def score_training_record(
    record: Mapping[str, Any], *, mode: str = "continuous",
) -> dict[str, Any]:
    """Dataset-aware training scorer; MapVerse retains its established exact reward."""
    dataset = str(record.get("dataset", "mapwise")).casefold().strip()
    if dataset == "mapwise":
        return score_mapwise_record(record, mode=mode)
    if dataset != "mapverse":
        raise RewardMetadataError(f"Unsupported dataset {dataset!r}")
    pred, extraction_method = mapwise_exact.resolve_prediction_answer(record)
    exact = mapverse_exact.evaluate_exact(
        pred,
        record.get("ground_truth", ""),
        record.get("ground_truth_type", ""),
    )
    strict = int(bool(exact.get("correct", exact.get("reward", 0))))
    return {
        "correctness_reward": float(strict),
        "continuous_correctness_reward": float(strict),
        "strict_exact_match": strict,
        "metric": "mapverse_exact",
        "normalized_ground_truth": exact.get("ground_truth_canonical", ""),
        "normalized_prediction": exact.get("prediction_canonical", ""),
        "evaluation_note": "MapVerse retains established exact correctness.",
        "reward_mode": mode,
        "effective_answer_type": _answer_type(record),
        "evaluated_answer": pred,
        "answer_extraction_method": extraction_method,
    }
