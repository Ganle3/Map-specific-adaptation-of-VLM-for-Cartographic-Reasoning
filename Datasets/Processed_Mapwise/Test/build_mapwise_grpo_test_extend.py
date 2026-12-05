"""Build the extended held-out MAPWise test set with omitted List/Rank items."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "statistic_with_annotations" / "with_annotations_merged.json"
BASE = HERE / "mapwise_grpo_test_400.json"
ADDON = HERE / "mapwise_grpo_test_extend_list_rank_79.json"
OUTPUT = HERE / "mapwise_grpo_test_extend_479.json"
REPORT = HERE / "mapwise_grpo_test_extend_479_sampling.json"


def load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise TypeError(f"Expected a JSON array of objects: {path}")
    return value


def dump(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def map_family(row: dict[str, Any]) -> str:
    map_no = str(row["map_no"])
    if map_no.endswith(("C", "D")):
        map_no = map_no[:-1]
    return f'{row["country"]}:{map_no}'


def corrected_template_no(raw: int) -> int:
    # MAPWise has no raw template 14; downstream files use contiguous numbering.
    if 1 <= raw <= 13:
        return raw
    if 15 <= raw <= 43:
        return raw - 1
    raise ValueError(f"Unexpected raw template_no={raw}")


def ability_level(corrected: int) -> str:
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


def distribution(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts = Counter(str(row[field]) for row in rows)
    return dict(sorted(counts.items()))


def identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("country"),
        row.get("map_no"),
        row.get("template_no"),
        row.get("question"),
        row.get("ground_truth"),
    )


def main() -> None:
    base = load(BASE)
    source = load(SOURCE)
    if len(base) != 400:
        raise ValueError(f"Expected 400 base rows, found {len(base)}")

    base_types = {str(row["ground_truth_type"]) for row in base}
    source_types = {str(row["ground_truth_type"]) for row in source}
    missing_types = source_types - base_types
    if missing_types != {"List"}:
        raise ValueError(f"Expected only List to be absent; got {sorted(missing_types)}")

    test_families = {str(row["map_family"]) for row in base}
    base_ids = {identity(row) for row in base}
    selected: list[dict[str, Any]] = []
    selected_source_indices: list[int] = []

    for source_index, source_row in enumerate(source):
        if str(source_row["ground_truth_type"]) not in missing_types:
            continue
        family = map_family(source_row)
        if family not in test_families or identity(source_row) in base_ids:
            continue

        raw_template = int(source_row["template_no"])
        corrected = corrected_template_no(raw_template)
        row = dict(source_row)
        row.update(
            {
                "source_index": source_index,
                "corrected_template_no": corrected,
                "ability_level": ability_level(corrected),
                "map_family": family,
                "split": "test",
            }
        )
        selected.append(row)
        selected_source_indices.append(source_index)

    if len(selected) != 79:
        raise ValueError(f"Expected 79 held-out List/Rank rows, found {len(selected)}")
    if len({identity(row) for row in selected}) != len(selected):
        raise ValueError("Duplicate question identities in selected add-on")

    extended = [*base, *selected]
    if len({identity(row) for row in extended}) != len(extended):
        raise ValueError("Duplicate question identities in extended test set")

    dump(ADDON, selected)
    dump(OUTPUT, extended)

    rank_rows = [row for row in selected if int(row["template_no"]) == 43]
    report = {
        "purpose": "Extend the held-out 400-row MAPWise test set with answer types omitted from the base set.",
        "base": BASE.name,
        "source": "../statistic_with_annotations/with_annotations_merged.json",
        "base_count": len(base),
        "addon_count": len(selected),
        "extended_count": len(extended),
        "selection_method": [
            "Detect ground_truth_type values present in the source but absent from the base test set (List only).",
            "Restrict candidates to the same 45 held-out map_family values as the base test set to prevent train/test map leakage.",
            "Keep every eligible candidate, preserving the source proportions across country, template, and map family.",
            "Treat raw template_no=43 as the Rank subset of List questions.",
            "Append selected rows in source order; preserve the original 400 rows and their order.",
        ],
        "missing_answer_types_added": sorted(missing_types),
        "rank_definition": "raw template_no == 43",
        "rank_addon_count": len(rank_rows),
        "selected_source_indices_zero_based": selected_source_indices,
        "base_distributions": {
            "ground_truth_type": distribution(base, "ground_truth_type"),
            "country": distribution(base, "country"),
            "ability_level": distribution(base, "ability_level"),
        },
        "addon_distributions": {
            "ground_truth_type": distribution(selected, "ground_truth_type"),
            "country": distribution(selected, "country"),
            "template_no": distribution(selected, "template_no"),
            "ability_level": distribution(selected, "ability_level"),
        },
        "extended_distributions": {
            "ground_truth_type": distribution(extended, "ground_truth_type"),
            "country": distribution(extended, "country"),
            "ability_level": distribution(extended, "ability_level"),
        },
        "unique_test_map_families": len(test_families),
        "source_sha256": sha256(SOURCE),
        "base_sha256": sha256(BASE),
        "addon_sha256": sha256(ADDON),
        "extended_sha256": sha256(OUTPUT),
    }
    dump(REPORT, report)


if __name__ == "__main__":
    main()
