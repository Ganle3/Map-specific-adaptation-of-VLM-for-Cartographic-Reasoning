"""Select the 140 Ranking questions newly added to the MapVerse test split.

The pinned source_row manifest was derived by comparing the original and
revised test splits. No old predictions or prompt metadata are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def select(new_gold: Path, source_rows: Path) -> list[dict]:
    rows = json.loads(new_gold.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 2000:
        raise ValueError("Current MapVerse gold must be a list of exactly 2000 rows")
    new_ids = [str(row["source_row"]) for row in rows]
    if len(set(new_ids)) != 2000:
        raise ValueError("Current MapVerse gold has missing or duplicate source_row IDs")
    if sum(row.get("answer_type") == "Ranking" for row in rows) != 152:
        raise ValueError("Current MapVerse gold must contain 152 Ranking questions")

    pinned = json.loads(source_rows.read_text(encoding="utf-8"))
    if not isinstance(pinned, list) or len(pinned) != 140 or len(set(map(str, pinned))) != 140:
        raise ValueError("Pinned source_row manifest must contain 140 unique IDs")
    selected_ids = {str(sample_id) for sample_id in pinned}
    selected = [row for row in rows if str(row["source_row"]) in selected_ids]
    if len(selected) != 140 or any(row["answer_type"] != "Ranking" for row in selected):
        raise ValueError("Expected exactly 140 newly added Ranking questions")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument(
        "--source-rows", type=Path,
        default=Path(__file__).with_name("datasets") / "mapverse_new140_source_rows.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = select(args.gold, args.source_rows)
    payload = json.dumps(selected, ensure_ascii=False, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Existing subset differs; refusing to overwrite {args.output}")
    else:
        args.output.write_text(payload, encoding="utf-8")
    print(f"Selected {len(selected)} new Ranking questions: {args.output}", flush=True)


if __name__ == "__main__":
    main()
