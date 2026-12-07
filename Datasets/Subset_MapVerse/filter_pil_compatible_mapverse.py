"""Build PIL-compatible, image-disjoint MapVerse train/validation/test files."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT.parents[2] / "MapVerse" / "data" / "imgs"
SOURCE = ROOT / "MapVerse_non_choropleth.json"
OUTPUTS = {
    "all": ROOT / "MapVerse_non_choropleth_pil_compatible.json",
    "train": ROOT / "MapVerse_non_choropleth_train_7325_pil_compatible.json",
    "validation": ROOT / "MapVerse_non_choropleth_validation_1000_pil_compatible.json",
    "test": ROOT / "MapVerse_non_choropleth_test_2000_pil_compatible.json",
    "audit": ROOT / "MapVerse_non_choropleth_pil_compatible_audit.json",
}
LEVELS = ("L0", "L1", "L2", "L3", "L4")


def load(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return value


def save(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def verify_image(image_name: str) -> tuple[bool, str]:
    path = IMAGE_ROOT / image_name
    try:
        with Image.open(path) as image:
            image.verify()
        return True, ""
    except Exception as error:  # PIL exposes several format-specific errors.
        return False, f"{type(error).__name__}: {error}"


def level_vector(rows: list[dict]) -> tuple[int, ...]:
    counts = Counter(str(row.get("ability_level", "")) for row in rows)
    return tuple(counts[level] for level in LEVELS)


def vector_score(vector: tuple[float, ...], target: tuple[float, ...]) -> float:
    return sum((vector[index] - target[index]) ** 2 for index in range(len(LEVELS)))


def improve_equal_size_swaps(
    groups: list[dict], selected: set[int], target: tuple[int, ...]
) -> tuple[set[int], tuple[int, ...]]:
    selected = set(selected)
    current = tuple(
        sum(groups[index]["vector"][level] for index in selected)
        for level in range(len(LEVELS))
    )
    current_score = vector_score(current, target)
    while True:
        chosen: dict[int, list[int]] = defaultdict(list)
        available: dict[int, list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            (chosen if index in selected else available)[group["size"]].append(index)
        best_swap = None
        best_vector = None
        best_score = current_score
        for size in chosen.keys() & available.keys():
            for old_index in chosen[size]:
                for new_index in available[size]:
                    candidate = tuple(
                        current[level]
                        - groups[old_index]["vector"][level]
                        + groups[new_index]["vector"][level]
                        for level in range(len(LEVELS))
                    )
                    score = vector_score(candidate, target)
                    if score < best_score:
                        best_score = score
                        best_swap = old_index, new_index
                        best_vector = candidate
        if best_swap is None or best_vector is None:
            return selected, current
        selected.remove(best_swap[0])
        selected.add(best_swap[1])
        current = best_vector
        current_score = best_score


def select_balanced_exact(
    groups: list[dict],
    target_size: int,
    target_vector: tuple[int, ...],
    seed: int,
    trials: int = 6,
) -> tuple[set[int], tuple[int, ...]]:
    """Select whole-image groups with exact size and balanced existing labels."""
    rng = random.Random(seed)
    group_ids = list(range(len(groups)))
    best = None
    for _ in range(trials):
        rng.shuffle(group_ids)
        states: dict[int, tuple[tuple[int, ...], int]] = {
            0: ((0,) * len(LEVELS), 0)
        }
        for group_id in group_ids:
            size = groups[group_id]["size"]
            vector = groups[group_id]["vector"]
            for total in range(target_size - size, -1, -1):
                if total not in states:
                    continue
                new_total = total + size
                old_vector, old_mask = states[total]
                new_vector = tuple(
                    old_vector[index] + vector[index]
                    for index in range(len(LEVELS))
                )
                scaled_target = tuple(
                    target_vector[index] * new_total / target_size
                    for index in range(len(LEVELS))
                )
                current = states.get(new_total)
                if current is None or (
                    vector_score(new_vector, scaled_target)
                    < vector_score(current[0], scaled_target)
                ) or (
                    vector_score(new_vector, scaled_target)
                    == vector_score(current[0], scaled_target)
                    and rng.random() < 0.5
                ):
                    states[new_total] = (new_vector, old_mask | (1 << group_id))
        if target_size not in states:
            continue
        vector, mask = states[target_size]
        score = vector_score(vector, target_vector)
        if best is None or score < best[0]:
            selected = {
                index for index in range(len(groups)) if mask & (1 << index)
            }
            best = score, selected, vector
    if best is None:
        raise RuntimeError(
            f"Cannot form an image-disjoint split of exactly {target_size} questions"
        )
    return improve_equal_size_swaps(groups, best[1], target_vector)


def main() -> None:
    all_rows = load(SOURCE)

    image_names = sorted({str(row["image_name"]) for row in all_rows})
    invalid_images = {}
    for image_name in image_names:
        valid, reason = verify_image(image_name)
        if not valid:
            invalid_images[image_name] = reason

    invalid_records = []
    filtered_all = []
    for row in all_rows:
        if str(row["image_name"]) in invalid_images:
            continue
        missing = [
            key for key in ("image_name", "question", "correct_answer")
            if not str(row.get(key, "")).strip()
        ]
        if missing:
            invalid_records.append({
                "source_row": row.get("source_row"),
                "image_name": row.get("image_name"),
                "missing_fields": missing,
            })
            continue
        filtered_all.append(row)

    # Re-split the filtered pool from semantic labels only. The selection
    # utility operates on whole image groups and targets an even L0--L4 held-
    # out distribution; it does not classify questions or use keywords.
    by_image: dict[str, list[dict]] = defaultdict(list)
    for row in filtered_all:
        by_image[str(row["image_name"])].append(row)
    groups = []
    for image_name in sorted(by_image, key=lambda name: int(Path(name).stem)):
        rows = by_image[image_name]
        groups.append({
            "image_name": image_name,
            "items": rows,
            "size": len(rows),
            "vector": level_vector(rows),
        })

    overall_vector = level_vector(filtered_all)
    heldout_target = [min(600, overall_vector[index]) for index in range(5)]
    deficit = 3000 - sum(heldout_target)
    while deficit:
        for index in sorted(
            range(5),
            key=lambda item: overall_vector[item] - heldout_target[item],
            reverse=True,
        ):
            if heldout_target[index] < overall_vector[index]:
                heldout_target[index] += 1
                deficit -= 1
                if not deficit:
                    break

    heldout_ids, heldout_vector = select_balanced_exact(
        groups, 3000, tuple(heldout_target), 20261207, trials=6
    )
    heldout_groups = [groups[index] for index in sorted(heldout_ids)]
    test_target = [round(value * 2 / 3) for value in heldout_vector]
    adjustment = 2000 - sum(test_target)
    for index in sorted(range(5), key=lambda item: heldout_vector[item], reverse=True):
        if not adjustment:
            break
        test_target[index] += 1 if adjustment > 0 else -1
        adjustment += -1 if adjustment > 0 else 1
    test_ids, _ = select_balanced_exact(
        heldout_groups, 2000, tuple(test_target), 20261208, trials=6
    )
    test_images = {heldout_groups[index]["image_name"] for index in test_ids}
    validation_images = {
        group["image_name"]
        for index, group in enumerate(heldout_groups)
        if index not in test_ids
    }
    filtered = {"train": [], "validation": [], "test": []}
    for row in filtered_all:
        image_name = str(row["image_name"])
        if image_name in test_images:
            filtered["test"].append(row)
        elif image_name in validation_images:
            filtered["validation"].append(row)
        else:
            filtered["train"].append(row)

    expected = {"train": 7325, "validation": 1000, "test": 2000}
    for name, count in expected.items():
        if len(filtered[name]) != count:
            raise AssertionError(
                f"Unexpected {name} size: {len(filtered[name])}, expected {count}"
            )

    image_sets = {
        name: {str(row["image_name"]) for row in rows}
        for name, rows in filtered.items()
    }
    overlap = {
        "train_validation": sorted(image_sets["train"] & image_sets["validation"]),
        "train_test": sorted(image_sets["train"] & image_sets["test"]),
        "validation_test": sorted(image_sets["validation"] & image_sets["test"]),
    }
    if any(overlap.values()):
        raise AssertionError(f"Images overlap across splits: {overlap}")

    save(OUTPUTS["all"], filtered_all)
    for name in ("train", "validation", "test"):
        save(OUTPUTS[name], filtered[name])

    audit = {
        "source_questions": len(all_rows),
        "source_images": len(image_names),
        "pil_compatible_questions": len(filtered_all),
        "pil_compatible_images": len({row["image_name"] for row in filtered_all}),
        "removed_questions": len(all_rows) - len(filtered_all),
        "invalid_images": invalid_images,
        "invalid_records": invalid_records,
        "split_method": (
            "whole-image semantic-label balancing; no keyword classification"
        ),
        "splits": {
            name: {
                "questions": len(rows),
                "images": len(image_sets[name]),
                "ability_distribution": dict(zip(LEVELS, level_vector(rows))),
                "answer_type_distribution": dict(sorted(Counter(
                    str(row.get("answer_type", "")) for row in rows
                ).items())),
            }
            for name, rows in filtered.items()
        },
        "image_overlap": {name: len(images) for name, images in overlap.items()},
    }
    save(OUTPUTS["audit"], audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
