#!/usr/bin/env python3
"""Preflight validation for the PIL-compatible MapVerse-only splits."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from PIL import Image


EXPECTED_SIZES = {"train": 7325, "validation": 1000, "test": 2000}
SUPPORTED_ANSWER_TYPES = {
    "Boolean", "Counting", "Listing", "Ranking", "Reasoning", "Single Entity",
}


def load_split(path: Path, name: str) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise RuntimeError(f"{name} is not a JSON list: {path}")
    if len(rows) != EXPECTED_SIZES[name]:
        raise RuntimeError(
            f"{name} contains {len(rows)} rows; expected {EXPECTED_SIZES[name]}"
        )
    required = {
        "source_row", "image_name", "question", "correct_answer",
        "answer_type", "ability_level",
    }
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise RuntimeError(f"{name}[{index}] is missing fields: {sorted(missing)}")
        for key in ("image_name", "question", "correct_answer"):
            if not str(row[key]).strip():
                raise RuntimeError(f"{name}[{index}] has an empty {key}")
        if str(row["answer_type"]) not in SUPPORTED_ANSWER_TYPES:
            raise RuntimeError(
                f"{name}[{index}] has unsupported answer_type={row['answer_type']!r}"
            )
        if str(row.get("dataset", "mapverse")).casefold() != "mapverse":
            raise RuntimeError(f"{name}[{index}] is not a MapVerse record")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    args = parser.parse_args()

    splits = {
        "train": load_split(args.train, "train"),
        "test": load_split(args.test, "test"),
    }
    if args.validation is not None:
        splits["validation"] = load_split(args.validation, "validation")
    source_rows = {
        name: {int(row["source_row"]) for row in rows}
        for name, rows in splits.items()
    }
    image_names = {
        name: {str(row["image_name"]) for row in rows}
        for name, rows in splits.items()
    }
    for name, rows in splits.items():
        if len(source_rows[name]) != len(rows):
            raise RuntimeError(f"{name} contains duplicate source_row values")
    for left, right in combinations(splits, 2):
        row_overlap = source_rows[left] & source_rows[right]
        image_overlap = image_names[left] & image_names[right]
        if row_overlap:
            raise RuntimeError(f"{left}/{right} source_row overlap: {len(row_overlap)}")
        if image_overlap:
            raise RuntimeError(f"{left}/{right} image overlap: {sorted(image_overlap)[:5]}")

    all_images = set().union(*image_names.values())
    for image_name in sorted(all_images):
        path = args.image_root / image_name
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            raise RuntimeError(f"PIL cannot verify {path}: {error}") from error

    print(json.dumps({
        "dataset": "mapverse",
        "questions": {name: len(rows) for name, rows in splits.items()},
        "images": {name: len(values) for name, values in image_names.items()},
        "verified_unique_images": len(all_images),
        "source_row_overlap": 0,
        "image_overlap": 0,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
