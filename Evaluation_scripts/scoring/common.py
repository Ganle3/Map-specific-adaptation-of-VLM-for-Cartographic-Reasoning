"""Pure reward primitives shared by dataset-specific GRPO scorers."""

from __future__ import annotations

import math
from typing import Any

REWARD_MODES = ("binary", "continuous")


class RewardMetadataError(ValueError):
    """Raised when a reward cannot be selected safely from record metadata."""


def clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def base_result(*, score: float, strict: bool, metric: str, gold: Any,
                pred: Any, note: str = "", **extra: Any) -> dict[str, Any]:
    result = {
        "correctness_reward": clamp01(score),
        "strict_exact_match": int(bool(strict)),
        "metric": metric,
        "normalized_ground_truth": gold,
        "normalized_prediction": pred,
        "evaluation_note": note,
    }
    result.update(extra)
    return result


def entity_f1(gold: set[str], pred: set[str]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    return 2.0 * len(gold & pred) / (len(gold) + len(pred))
