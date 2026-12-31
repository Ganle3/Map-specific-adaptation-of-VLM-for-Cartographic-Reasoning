"""Reuse unchanged MapVerse predictions after a test-set replacement.

This is orchestration, not a new scoring rule. It seeds a new prediction file
with old records whose stable source_row IDs remain in the new gold, infers the
missing rows using the original run settings, and rescores the full new gold.
The old predictions and report are never modified.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

EVALUATION_ROOT = Path(__file__).resolve().parents[1]
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))

from checkpoint_eval.datasets.gold import load_gold  # noqa: E402


SETTINGS = (
    "dataset", "model", "checkpoint", "backend_module", "load_in_4bit",
    "max_new_tokens", "thinking_mode", "max_pixels", "exclude_reasoning",
    "response_style", "checkpoint_components",
)


def _setting(row: dict, name: str):
    return row.get(name, "full") if name == "checkpoint_components" else row[name]


def read_records(path: Path) -> list[dict]:
    records = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", ""))
            if not sample_id or sample_id in ids:
                raise ValueError(f"Missing or duplicate sample_id at {path}:{line_number}")
            ids.add(sample_id)
            records.append(row)
    if not records:
        raise ValueError(f"Empty prediction file: {path}")
    return records


def run_settings(records: list[dict]) -> dict:
    first = records[0]
    missing = [name for name in SETTINGS
               if name not in first and name != "checkpoint_components"]
    if missing:
        raise ValueError(f"Prediction metadata is missing {missing}; cannot prove reuse settings")
    settings = {name: _setting(first, name) for name in SETTINGS}
    if settings["dataset"] != "mapverse":
        raise ValueError("Only MapVerse predictions can be refreshed here")
    if not settings["model"] or not settings["backend_module"]:
        raise ValueError("Missing model or backend module in prediction metadata")
    if type(settings["load_in_4bit"]) is not bool or type(settings["exclude_reasoning"]) is not bool:
        raise ValueError("load_in_4bit and exclude_reasoning must be booleans")
    if type(settings["max_new_tokens"]) is not int or settings["max_new_tokens"] < 1:
        raise ValueError("Invalid max_new_tokens in prediction metadata")
    if settings["max_pixels"] is not None and (
        type(settings["max_pixels"]) is not int or settings["max_pixels"] < 1
    ):
        raise ValueError("Invalid max_pixels in prediction metadata")
    if settings["checkpoint_components"] not in {
        "full", "relay_only", "adapter_only", "adapter_relay_first4", "adapter_relay_last4",
    }:
        raise ValueError("Invalid checkpoint_components in prediction metadata")
    for row in records:
        if any((name not in row and name != "checkpoint_components")
               or _setting(row, name) != value for name, value in settings.items()):
            raise ValueError("Old predictions mix inference settings; refusing to reuse them")
        if row.get("error") is not None:
            raise ValueError(f"Old prediction {row['sample_id']} contains an inference error")
    return settings


def prepare_reuse(old_records: list[dict], gold_samples: list[dict],
                  expected_reused: int) -> list[dict]:
    old_by_id = {str(row["sample_id"]): row for row in old_records}
    kept = [old_by_id[sample["sample_id"]] for sample in gold_samples
            if sample["sample_id"] in old_by_id]
    if len(kept) != expected_reused:
        raise ValueError(
            f"Expected {expected_reused} unchanged predictions, found {len(kept)}; "
            "check that this is the completed old 2000-question test"
        )
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-predictions", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not args.old_predictions.is_file() or not args.gold.is_file() or not args.image_root.is_dir():
        parser.error("Old predictions, new gold, and image root must exist")
    old_records = read_records(args.old_predictions)
    settings = run_settings(old_records)
    if len(old_records) != 2000:
        raise ValueError(f"Expected 2000 old predictions, found {len(old_records)}")
    gold_samples, _ = load_gold("mapverse", args.gold,
                                exclude_reasoning=settings["exclude_reasoning"])
    if len(gold_samples) != 2000 or sum(
        row.get("answer_type") == "Ranking" for row in gold_samples
    ) != 152:
        raise ValueError("New gold must contain 2000 scoreable questions, including 152 Ranking")
    kept = prepare_reuse(old_records, gold_samples, expected_reused=1860)
    gold_ids = {row["sample_id"] for row in gold_samples}
    reused_ids = {str(row["sample_id"]) for row in kept}
    missing_images = sorted({
        str(row["image_name"]) for row in gold_samples
        if row["sample_id"] not in reused_ids
        and not (args.image_root / str(row["image_name"])).is_file()
    })
    if missing_images:
        raise FileNotFoundError(f"Missing images for new questions: {missing_images}")
    output = args.output_dir / "predictions.jsonl"
    if output.resolve() == args.old_predictions.resolve():
        raise ValueError("New output must not overwrite old predictions")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if output.exists():
        current = read_records(output)
        if not {str(row["sample_id"]) for row in current}.issubset(gold_ids):
            raise ValueError("Existing revised output contains IDs outside the new gold")
        if run_settings(current) != settings:
            raise ValueError("Existing revised output uses different inference settings")
        print(f"[REFRESH] Resuming {len(current)}/2000 existing revised predictions", flush=True)
    else:
        staging = output.with_suffix(".jsonl.tmp")
        if staging.exists():
            raise FileExistsError(f"Stale staging file: {staging}")
        with staging.open("w", encoding="utf-8", newline="\n") as stream:
            for row in kept:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        staging.replace(output)
        print("[REFRESH] Reused 1860 old predictions; 140 new questions pending", flush=True)

    infer = [
        sys.executable, "-u", str(Path(__file__).with_name("infer.py")),
        "--dataset", "mapverse", "--gold", str(args.gold),
        "--image-root", str(args.image_root), "--model", settings["model"],
        "--backend-module", settings["backend_module"],
        "--max-new-tokens", str(settings["max_new_tokens"]),
        "--thinking-mode", settings["thinking_mode"],
        "--response-style", settings["response_style"],
        "--checkpoint-components", settings["checkpoint_components"],
        "--output", str(output), "--resume", "--fail-on-error",
    ]
    if settings["checkpoint"] is not None:
        infer += ["--checkpoint", settings["checkpoint"]]
    if settings["max_pixels"] is not None:
        infer += ["--max-pixels", str(settings["max_pixels"])]
    if not settings["load_in_4bit"]:
        infer.append("--no-4bit")
    if settings["exclude_reasoning"]:
        infer.append("--exclude-reasoning")
    subprocess.run(infer, check=True)

    finished = read_records(output)
    if len(finished) != 2000 or {str(row["sample_id"]) for row in finished} != gold_ids:
        raise RuntimeError("Revised predictions do not cover exactly the new 2000 questions")
    report = args.output_dir / "report.json"
    subprocess.run([
        sys.executable, "-u", str(Path(__file__).with_name("evaluate.py")),
        "--dataset", "mapverse", "--gold", str(args.gold),
        "--predictions", str(output), "--output", str(report),
        *(["--exclude-reasoning"] if settings["exclude_reasoning"] else []),
    ], check=True)
    print(f"[REFRESH] New 2000-question report: {report}", flush=True)


if __name__ == "__main__":
    main()
