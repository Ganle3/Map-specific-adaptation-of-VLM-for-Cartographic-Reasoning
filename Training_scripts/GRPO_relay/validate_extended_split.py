#!/usr/bin/env python3
"""Check the exact extended MapWise split expected by the two-GPU job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    train = json.loads(args.train.read_text(encoding="utf-8"))
    test = json.loads(args.test.read_text(encoding="utf-8"))
    train_ids = {int(row["source_index"]) for row in train}
    test_ids = {int(row["source_index"]) for row in test}
    if (len(train), len(test), len(train_ids), len(test_ids)) != (2131, 600, 2131, 600):
        raise RuntimeError("Expected 2131 unique train and 600 unique test source rows")
    if train_ids & test_ids:
        raise RuntimeError("Train and test contain overlapping source rows")
    if 137 not in train_ids or 137 in test_ids or 293 not in test_ids or 293 in train_ids:
        raise RuntimeError("Test rank correction is missing; upload the current split files")
    corrected = next(row for row in test if int(row["source_index"]) == 1248)
    if corrected.get("reward_answer_type_override") != "Binary":
        raise RuntimeError("Protected-family source 1248 needs Binary reward metadata")
    if (sum(int(row["template_no"]) == 40 for row in train),
            sum(int(row["template_no"]) == 40 for row in test)) != (36, 5):
        raise RuntimeError("Template 40 coverage does not match the extended split")
    print("Extended MapWise train/test split preflight passed", flush=True)


if __name__ == "__main__":
    main()
