"""Create deterministic 600/300/2131 MAPWise test/validation/train splits."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "statistic_with_annotations" / "with_annotations_merged.json"
BASE_TEST = HERE / "mapwise_grpo_test_400.json"
TEST_OUT = HERE / "mapwise_grpo_test_600.json"
VAL_OUT = ROOT / "Train_Val" / "mapwise_grpo_validation_300.json"
TRAIN_OUT = ROOT / "Train_Val" / "mapwise_grpo_train_2131.json"
REPORT_OUT = HERE / "mapwise_grpo_split_600_300_2131_sampling.json"
SEED = 3407

# Two source rows assigned raw template 43 are actually Yes/No questions.
# Source 137 was sampled into the extra test rows and can be replaced without
# changing the original held-out map families. Source 1248 belongs to one of
# those protected families and must remain in test to prevent map leakage.
INVALID_EXTRA_RANK_REPLACEMENTS = {137: 293}

TYPES = ("Binary", "Count", "List", "Range", "Single")
COUNTRIES = ("china", "india", "usa")

# Exact final test composition. It contains all 487 rows from the original 45
# held-out map families, plus 113 rows sampled from the rest of the source.
TEST_TYPE_COUNTRY = {
    "Binary": {"china": 80, "india": 84, "usa": 86},
    "Count": {"china": 19, "india": 17, "usa": 14},
    "List": {"china": 39, "india": 37, "usa": 34},
    "Range": {"china": 32, "india": 26, "usa": 22},
    "Single": {"china": 30, "india": 36, "usa": 44},
}
TEST_RANK_COUNTRY = {"china": 13, "india": 13, "usa": 14}

# Validation is half the size of test and uses the same answer-type ratios.
VAL_TYPE_COUNTRY = {
    "Binary": {"china": 42, "india": 42, "usa": 41},
    "Count": {"china": 10, "india": 10, "usa": 5},
    "List": {"china": 18, "india": 18, "usa": 19},
    "Range": {"china": 14, "india": 13, "usa": 13},
    "Single": {"china": 16, "india": 17, "usa": 22},
}
VAL_RANK_COUNTRY = {"china": 6, "india": 7, "usa": 7}


def load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"Expected JSON array of objects: {path}")
    return rows


def dump(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(row: dict[str, Any]) -> str:
    map_no = str(row["map_no"])
    if map_no.endswith(("C", "D")):
        map_no = map_no[:-1]
    return f'{row["country"]}:{map_no}'


def corrected_template(raw: int) -> int:
    if 1 <= raw <= 13:
        return raw
    if 15 <= raw <= 43:
        return raw - 1
    raise ValueError(f"Unexpected raw template_no={raw}")


def ability(corrected: int) -> str:
    levels = {
        "L0": {1, 2, 3, 4, 5, 6, 7, 8, 40},
        "L1": {9, 10, 15, 18},
        "L2": {11, 12, 13, 14, 16, *range(20, 32), 34, 37, 38, 41, 42},
        "L3": {17, 19, 32, 33, 35, 36, 39},
    }
    for level, templates in levels.items():
        if corrected in templates:
            return level
    raise ValueError(f"No ability mapping for corrected_template_no={corrected}")


def identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("country"), row.get("map_no"), row.get("template_no"),
        row.get("question"), row.get("ground_truth"),
    )


def enrich(row: dict[str, Any], source_index: int, split: str) -> dict[str, Any]:
    raw = int(row["template_no"])
    corrected = corrected_template(raw)
    result = dict(row)
    result.update({
        "source_index": source_index,
        "corrected_template_no": corrected,
        "ability_level": ability(corrected),
        "map_family": family(row),
        "split": split,
    })
    if split == "test" and source_index == 1248:
        # This protected-family row has a Yes/No question and a "No" gold
        # answer despite raw template 43 / List labels.  Keep its source
        # labels for provenance and identify the scorer's effective type.
        result["reward_answer_type_override"] = "Binary"
    return result


def cell_counts(indices: set[int], source: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result = {kind: {country: 0 for country in COUNTRIES} for kind in TYPES}
    for index in indices:
        row = source[index]
        result[str(row["ground_truth_type"])][str(row["country"])] += 1
    return result


def choose_stratified(
    available: set[int],
    source: list[dict[str, Any]],
    quotas: dict[str, dict[str, int]],
    rank_quotas: dict[str, int],
    rng: random.Random,
) -> set[int]:
    chosen: set[int] = set()
    for country in COUNTRIES:
        list_quota = quotas["List"][country]
        rank_quota = rank_quotas[country]
        if rank_quota > list_quota:
            raise ValueError("Rank quota cannot exceed List quota")

        rank_candidates = [
            i for i in available
            if source[i]["country"] == country
            and source[i]["ground_truth_type"] == "List"
            and int(source[i]["template_no"]) == 43
        ]
        nonrank_list_candidates = [
            i for i in available
            if source[i]["country"] == country
            and source[i]["ground_truth_type"] == "List"
            and int(source[i]["template_no"]) != 43
        ]
        rng.shuffle(rank_candidates)
        rng.shuffle(nonrank_list_candidates)
        if len(rank_candidates) < rank_quota:
            raise ValueError(f"Insufficient Rank rows for {country}")
        nonrank_quota = list_quota - rank_quota
        if len(nonrank_list_candidates) < nonrank_quota:
            raise ValueError(f"Insufficient non-Rank List rows for {country}")
        chosen.update(rank_candidates[:rank_quota])
        chosen.update(nonrank_list_candidates[:nonrank_quota])

        for kind in TYPES:
            if kind == "List":
                continue
            candidates = [
                i for i in available
                if source[i]["country"] == country
                and source[i]["ground_truth_type"] == kind
            ]
            rng.shuffle(candidates)
            quota = quotas[kind][country]
            if len(candidates) < quota:
                raise ValueError(f"Insufficient {kind}/{country} rows")
            chosen.update(candidates[:quota])

    if not chosen <= available:
        raise AssertionError("Selected unavailable source row")
    return chosen


def distribution(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def rank_count(rows: list[dict[str, Any]]) -> int:
    return sum(int(row["template_no"]) == 43 for row in rows)


def main() -> None:
    source = load(SOURCE)
    base = load(BASE_TEST)
    if len(source) != 3031 or len(base) != 400:
        raise ValueError(f"Unexpected input sizes: source={len(source)}, base={len(base)}")

    by_identity: dict[tuple[Any, ...], list[int]] = {}
    for index, row in enumerate(source):
        key = identity(row)
        by_identity.setdefault(key, []).append(index)
    duplicate_indices = {
        index
        for indices in by_identity.values() if len(indices) > 1
        for index in indices
    }

    base_order = [int(row["source_index"]) for row in base]
    for row, index in zip(base, base_order):
        if identity(row) != identity(source[index]):
            raise ValueError(f"Base source_index={index} does not match merged source")
    base_indices = set(base_order)
    if len(base_indices) != 400:
        raise ValueError("Could not map every base test row uniquely to source")

    original_test_families = {str(row["map_family"]) for row in base}
    forced_test = {i for i, row in enumerate(source) if family(row) in original_test_families}
    if len(forced_test) != 487 or not base_indices <= forced_test:
        raise ValueError(f"Expected 487 rows on original held-out families, got {len(forced_test)}")

    forced_cells = cell_counts(forced_test, source)
    extra_quotas = {
        kind: {
            country: TEST_TYPE_COUNTRY[kind][country] - forced_cells[kind][country]
            for country in COUNTRIES
        }
        for kind in TYPES
    }
    forced_rank = Counter(
        str(source[i]["country"])
        for i in forced_test if int(source[i]["template_no"]) == 43
    )
    extra_rank_quotas = {
        country: TEST_RANK_COUNTRY[country] - forced_rank[country]
        for country in COUNTRIES
    }
    if any(value < 0 for cells in extra_quotas.values() for value in cells.values()):
        raise ValueError("A forced test stratum exceeds its target")

    rng = random.Random(SEED)
    remaining = set(range(len(source))) - forced_test
    selectable_remaining = remaining - duplicate_indices
    extra_test = choose_stratified(
        selectable_remaining, source, extra_quotas, extra_rank_quotas, rng
    )
    test_indices = forced_test | extra_test
    remaining -= extra_test
    selectable_remaining = remaining - duplicate_indices

    validation_indices = choose_stratified(
        selectable_remaining, source, VAL_TYPE_COUNTRY, VAL_RANK_COUNTRY, rng
    )
    train_indices = remaining - validation_indices

    for invalid_index, replacement_index in INVALID_EXTRA_RANK_REPLACEMENTS.items():
        if invalid_index not in extra_test or replacement_index not in train_indices:
            raise ValueError(
                f"Expected test/train rank swap unavailable: {invalid_index}/{replacement_index}"
            )
        if (source[invalid_index]["country"] != source[replacement_index]["country"]
                or source[invalid_index]["ground_truth_type"] != "List"
                or source[replacement_index]["ground_truth_type"] != "List"
                or int(source[invalid_index]["template_no"]) != 43
                or int(source[replacement_index]["template_no"]) != 43):
            raise ValueError("Rank replacement must preserve country and raw template 43")
        test_indices.remove(invalid_index)
        test_indices.add(replacement_index)
        train_indices.remove(replacement_index)
        train_indices.add(invalid_index)

    if len(test_indices) != 600 or len(validation_indices) != 300 or len(train_indices) != 2131:
        raise ValueError(
            f"Bad split sizes: {len(test_indices)}/{len(validation_indices)}/{len(train_indices)}"
        )
    if test_indices & validation_indices or test_indices & train_indices or validation_indices & train_indices:
        raise ValueError("Split source indices overlap")
    if test_indices | validation_indices | train_indices != set(range(len(source))):
        raise ValueError("Split source indices do not cover the source")

    # Preserve the original 400 test rows and order, then append new test rows in source order.
    appended_test = sorted(test_indices - base_indices)
    test_order = [*base_order, *appended_test]
    val_order = sorted(validation_indices)
    train_order = sorted(train_indices)

    test_rows = [enrich(source[i], i, "test") for i in test_order]
    val_rows = [enrich(source[i], i, "validation") for i in val_order]
    train_rows = [enrich(source[i], i, "train") for i in train_order]

    dump(TEST_OUT, test_rows)
    dump(VAL_OUT, val_rows)
    dump(TRAIN_OUT, train_rows)

    report = {
        "purpose": "Deterministic full partition of all 3031 annotated MAPWise rows.",
        "seed": SEED,
        "source": "../statistic_with_annotations/with_annotations_merged.json",
        "outputs": {
            "test": TEST_OUT.name,
            "validation": "../Train_Val/" + VAL_OUT.name,
            "train": "../Train_Val/" + TRAIN_OUT.name,
        },
        "method": [
            "Keep all original 400 test questions in test and preserve their order.",
            "Keep all 487 questions from the original 45 held-out map families in test, preventing those maps from leaking into train/validation.",
            "Sample another 113 questions with fixed answer-type/country quotas to reach 600 test questions.",
            "Oversample raw template_no=43 rows to 40 in test; 39 are actual Ranking questions after one protected-family Yes/No label correction.",
            "Replace the extra-test raw-template-43 Yes/No row 137 with a valid China Ranking row; keep all original held-out map families and the original 400 unchanged.",
            "Annotate protected-family source row 1248 as Binary for the training reward scorer; its raw template and List source label remain unchanged.",
            "Select validation with exactly half the test answer-type counts and 100 questions per country.",
            "Assign every remaining source row to train; partitioning is by source_index with no row overlap or omission.",
        ],
        "counts": {"source": 3031, "test": 600, "validation": 300, "train": 2131},
        "distributions": {
            "test": {
                "ground_truth_type": distribution(test_rows, "ground_truth_type"),
                "country": distribution(test_rows, "country"),
                "ability_level": distribution(test_rows, "ability_level"),
                "rank_template_43": rank_count(test_rows),
                "reward_effective_ranking": sum(
                    int(row["template_no"]) == 43
                    and not row.get("reward_answer_type_override")
                    for row in test_rows
                ),
            },
            "validation": {
                "ground_truth_type": distribution(val_rows, "ground_truth_type"),
                "country": distribution(val_rows, "country"),
                "ability_level": distribution(val_rows, "ability_level"),
                "rank_template_43": rank_count(val_rows),
            },
            "train": {
                "ground_truth_type": distribution(train_rows, "ground_truth_type"),
                "country": distribution(train_rows, "country"),
                "ability_level": distribution(train_rows, "ability_level"),
                "rank_template_43": rank_count(train_rows),
            },
        },
        "source_indices": {
            "test_appended_after_original_400": appended_test,
            "validation": val_order,
            "train": train_order,
        },
        "sha256": {
            "source": sha256(SOURCE),
            "base_test": sha256(BASE_TEST),
            "test": sha256(TEST_OUT),
            "validation": sha256(VAL_OUT),
            "train": sha256(TRAIN_OUT),
        },
    }
    dump(REPORT_OUT, report)


if __name__ == "__main__":
    main()
