"""Score stored checkpoint predictions without loading a VLM.

Run: python checkpoint_eval/evaluate.py --dataset mapwise --gold GOLD.json
     --predictions PREDICTIONS.jsonl --output RESULT.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

EVALUATION_ROOT = Path(__file__).resolve().parents[1]
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))

from checkpoint_eval.datasets.gold import DATASETS, load_gold  # noqa: E402
from checkpoint_eval.report import efficiency_reason, summarize  # noqa: E402
from checkpoint_eval.evaluators.frieda_rules import TransformersJudge, extract_final_answer  # noqa: E402

DEFAULT_JUDGE = "mistralai/Ministral-8B-Instruct-2410"
RESPONSE_FIELDS = ("raw_response", "response", "model_output", "prediction", "generated_text", "output")


class LazyJudge:
    def __init__(self, model: str, load_in_4bit: bool):
        self.model = model
        self.load_in_4bit = load_in_4bit
        self.instance: TransformersJudge | None = None
        self.last_seconds: float | None = None

    def __call__(self, question: str, expected: str, response: str) -> int:
        if self.instance is None:
            self.instance = TransformersJudge(self.model, load_in_4bit=self.load_in_4bit)
        start = time.perf_counter()
        try:
            return self.instance(question, expected, response)
        finally:
            self.last_seconds = time.perf_counter() - start


def read_predictions(path: Path, dataset: str,
                     samples: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    if path.suffix.casefold() == ".jsonl":
        data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("predictions", data.get("results", data))
    if isinstance(data, dict):
        data = [{"sample_id": key, **(value if isinstance(value, dict) else {"raw_response": value})} for key, value in data.items()]
    if not isinstance(data, list):
        raise ValueError("Predictions must be a JSON/JSONL list or keyed JSON object")
    output: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Prediction row {index} is not an object")
        sample_id = item.get("sample_id")
        if sample_id is None:
            keys = {"mapwise": ("source_index",), "mapverse": ("source_row",), "frieda": ("question_ref",), "visqam": ("image_id", "qa_index")}[dataset]
            if all(item.get(key) is not None for key in keys):
                sample_id = ":".join(str(item[key]) for key in keys)
        if sample_id is None and item.get("dataset_index") is not None and samples is not None:
            gold_index = int(item["dataset_index"]) - 1  # historical relay output is one-based
            if not 0 <= gold_index < len(samples):
                raise ValueError(f"Prediction row {index} has out-of-range dataset_index")
            if str(item.get("question", "")).strip() != str(samples[gold_index]["question"]).strip():
                raise ValueError(f"Prediction row {index} question does not match gold dataset_index")
            sample_id = samples[gold_index]["sample_id"]
        if sample_id is None:
            raise ValueError(f"Prediction row {index} has no stable sample ID")
        key = str(sample_id)
        if key in output:
            raise ValueError(f"Duplicate prediction sample ID {key!r}")
        output[key] = item
    return output


def response_of(record: dict[str, Any]) -> str:
    for field in RESPONSE_FIELDS:
        if record.get(field) is not None:
            return str(record[field])
    return ""


def explicit_final(record: dict[str, Any], raw: str) -> str:
    saved = str(record.get("final_answer", "") or "").strip()
    if saved:
        return saved
    if re.search(r"final\s+answer\s*:", raw, flags=re.I):
        return extract_final_answer(raw)
    return ""


def evaluate(dataset: str, gold: Path, predictions: Path, *, judge_model: str = DEFAULT_JUDGE,
             no_judge: bool = False, load_in_4bit: bool = True,
             start_index: int = 0, limit: int | None = None,
             exclude_reasoning: bool = False) -> dict[str, Any]:
    samples, skipped = load_gold(dataset, gold,
                                 exclude_reasoning=exclude_reasoning)
    if start_index < 0 or (limit is not None and limit < 1):
        raise ValueError("start_index must be >= 0 and limit must be positive")
    samples = samples[start_index:start_index + limit if limit is not None else None]
    if not samples:
        raise ValueError("No samples in the requested slice")
    predicted = read_predictions(predictions, dataset, samples)
    run_metadata: dict[str, Any] = {}
    for field in ("model", "model_name", "checkpoint", "checkpoint_step",
                  "adapter_path", "backend_module", "load_in_4bit",
                  "max_new_tokens", "max_pixels", "thinking_mode", "response_style",
                  "exclude_reasoning", "checkpoint_components"):
        values = {str(row[field]) for row in predicted.values() if row.get(field) not in (None, "")}
        if len(values) > 1:
            raise ValueError(f"Prediction file mixes {field} values: {sorted(values)}")
        if values:
            run_metadata[field] = next(iter(values))
    evaluator = importlib.import_module(f"checkpoint_eval.evaluators.{dataset}").evaluate
    judge = None if no_judge or dataset not in {"frieda", "visqam"} else LazyJudge(judge_model, load_in_4bit)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        record = predicted.get(sample["sample_id"], {})
        raw = response_of(record)
        final = explicit_final(record, raw)
        scored = evaluator(sample, raw, final, judge)
        row = {
            "sample_id": sample["sample_id"],
            "dataset_index": sample["dataset_index"] if "dataset_index" in sample else None,
            "question": sample["question"],
            "gold_answer": sample["gold_answer"],
            "answer_type": sample.get("answer_type", sample.get("structural", "unknown")),
            "structural": sample.get("structural"),
            "semantic": sample.get("semantic"),
            "ability_level": sample.get("ability_level"),
            "raw_response": raw,
            "final_answer": final,
            "generated_tokens": record.get("generated_tokens"),
            "inference_seconds": record.get("inference_seconds"),
            "prediction_missing": not bool(record),
            **scored,
        }
        row["efficiency_exclusion_reason"] = efficiency_reason(row)
        rows.append(row)
    return {
        "metadata": {
            "dataset": dataset, "gold_path": str(gold.resolve()),
            "prediction_path": str(predictions.resolve()),
            "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
            "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
            "prediction_count": len(predicted),
            "start_index": start_index,
            "limit": limit,
            "exclude_reasoning": exclude_reasoning,
            "unmatched_predictions": len(set(predicted) - {sample["sample_id"] for sample in samples}),
            "run": run_metadata,
            "judge_model": judge_model if judge is not None else None,
            "judge_enabled": judge is not None,
        },
        "summary": summarize(rows, skipped),
        "details": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--no-judge", action="store_true", help="Smoke test only for FRIEDA/VISQAM")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--exclude-reasoning", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.dataset, args.gold, args.predictions,
                      judge_model=args.judge_model, no_judge=args.no_judge,
                      load_in_4bit=not args.no_4bit,
                      start_index=args.start_index, limit=args.limit,
                      exclude_reasoning=args.exclude_reasoning)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
