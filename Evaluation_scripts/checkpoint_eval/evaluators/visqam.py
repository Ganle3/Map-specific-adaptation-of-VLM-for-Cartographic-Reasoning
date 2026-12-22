"""VISQAM verify yes/no rule and semantic judge for open answers."""

from __future__ import annotations

import time
import re
import unicodedata
from typing import Any, Mapping

from checkpoint_eval.evaluators.frieda_rules import extract_final_answer


def normalize(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def binary_label(text: Any) -> str | None:
    match = re.match(r"^\s*(yes|no)\b", normalize(text))
    return match.group(1) if match else None


def evaluate(sample: Mapping[str, Any], raw: str, final: str, judge: Any = None) -> dict[str, Any]:
    answer = final or extract_final_answer(raw)
    gold = str(sample["gold_answer"])
    result: dict[str, Any] = {"correct": 0, "evaluated_answer": answer}
    if not answer:
        result["evaluator"] = "missing_prediction"
    elif sample.get("structural") == "verify" and binary_label(gold) is not None:
        result["correct"] = int(binary_label(answer) == binary_label(gold))
        result["evaluator"] = "binary_rule"
    elif normalize(answer) == normalize(gold):
        result["correct"] = 1
        result["evaluator"] = "normalized_exact"
    elif judge is None:
        result["evaluator"] = "mismatch_no_judge"
    else:
        start = time.perf_counter()
        result["correct"] = int(bool(judge(str(sample["question"]), gold, answer)))
        result["judge_seconds"] = (
            judge.last_seconds if hasattr(judge, "last_seconds")
            else time.perf_counter() - start
        )
        result["evaluator"] = "llm_judge"
    return result
