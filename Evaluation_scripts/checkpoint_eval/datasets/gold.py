"""Read original gold files without changing their scoring metadata."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

DATASETS = ("mapwise", "mapverse", "frieda", "visqam")


def load_visqam_gold(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    source = json.loads(path.read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)
    for image in source["images"]:
        for qa_index, qa in enumerate(image.get("qa_annotations", [])):
            answer = str(qa.get("answer", "")).strip()
            question = str(qa.get("question", "")).strip()
            if not answer:
                skipped["empty_gold_answer"] += 1
                continue
            if re.search(r"\{[^{}]+\}", question):
                skipped["unresolved_question_template"] += 1
                continue
            samples.append({
                "sample_id": f"{image['id']}:{qa_index}",
                "image_id": image["id"],
                "image_file_name": image.get("file_name", ""),
                "qa_index": qa_index,
                "question_id": qa.get("question_id"),
                "question": question,
                "gold_answer": answer,
                "structural": qa.get("structural", ""),
                "semantic": qa.get("semantic", ""),
            })
    return samples, dict(skipped)


def load_gold(dataset: str, path: Path, *, exclude_reasoning: bool = False
              ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    dataset = dataset.casefold()
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASETS}")
    if dataset == "visqam":
        return load_visqam_gold(path)

    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON list: {path}")
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    skipped: dict[str, int] = defaultdict(int)
    for index, source in enumerate(rows):
        if not isinstance(source, dict):
            raise ValueError(f"Gold row {index} is not an object")
        row = dict(source)
        if dataset == "mapwise":
            required = ("question", "ground_truth", "ground_truth_type")
            sample_id = str(row.get("source_index", index))
            row["gold_answer"] = row["ground_truth"]
            mislabeled_binary = (
                str(row.get("template_no")) == "43"
                and str(row.get("ground_truth", "")).strip().casefold() in {"yes", "no"}
                and bool(re.match(r"^\s*yes\s+or\s+no\s*:", str(row.get("question", "")), re.I))
            )
            if mislabeled_binary:
                row["answer_type"] = "Binary"
                row["reward_answer_type_override"] = "binary"
                row["gold_correction"] = "template_43_binary_source_error"
            else:
                row["answer_type"] = (
                    "Rank" if str(row.get("template_no")) == "43"
                    else str(row["ground_truth_type"])
                )
        elif dataset == "mapverse":
            required = ("question", "correct_answer", "answer_type")
            if str(row.get("answer_type", "")).casefold() == "reasoning":
                if exclude_reasoning:
                    skipped["reasoning_excluded"] += 1
                    continue
                raise ValueError(
                    f"MapVerse row {index} is Reasoning; remove it from the split "
                    "before running this protocol"
                )
            sample_id = str(row.get("source_row", index))
            row["gold_answer"] = row["correct_answer"]
        else:
            required = ("question_ref", "question_text", "expected_answer", "answer_type")
            sample_id = str(row.get("question_ref", ""))
            row["gold_answer"] = row["expected_answer"]
            row["question"] = row["question_text"]
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Gold row {index} missing {missing}")
        if not sample_id or sample_id in seen:
            raise ValueError(f"Missing/duplicate sample ID {sample_id!r} at row {index}")
        seen.add(sample_id)
        row["sample_id"] = sample_id
        row["dataset_index"] = index
        output.append(row)
    return output, dict(skipped)
