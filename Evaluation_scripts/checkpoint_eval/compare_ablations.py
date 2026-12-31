"""Compare already scored relay ablations by dataset, ability, and answer type.

Example: python compare_ablations.py --full full/report.json
  --adapter-only adapter/report.json --first4 first/report.json
  --last4 last/report.json --output comparison.csv
Run once per dataset; scoring itself remains in evaluate.py.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODES = ("full", "adapter_only", "adapter_relay_first4", "adapter_relay_last4")
METRICS = (
    "entity_f1", "entity_precision", "entity_recall", "rwp", "absolute_percentage_error",
)


def _group_rows(summary: dict):
    yield "overall", "", "", summary["overall"]
    for kind, group in summary.get("by_answer_type", {}).items():
        yield "answer_type", "", kind, group
    for level, group in summary.get("by_ability_level", {}).items():
        yield "ability_level", level, "", group
    for level, kinds in summary.get("by_ability_level_and_answer_type", {}).items():
        for kind, group in kinds.items():
            yield "ability_level_and_answer_type", level, kind, group


def compare(reports: dict[str, dict]) -> list[dict]:
    if set(reports) != set(MODES):
        raise ValueError(f"Expected exactly these modes: {MODES}")
    reference = reports["full"]
    reference_metadata = reference["metadata"]
    reference_run = reference_metadata.get("run", {})
    stable_metadata = ("dataset", "gold_sha256", "start_index", "limit", "judge_model", "judge_enabled")
    stable_run = ("model", "checkpoint", "backend_module", "load_in_4bit",
                  "max_new_tokens", "max_pixels", "thinking_mode", "response_style")
    reference_ids = [row["sample_id"] for row in reference["details"]]
    for mode, report in reports.items():
        metadata = report["metadata"]
        run = metadata.get("run", {})
        if any(metadata.get(key) != reference_metadata.get(key) for key in stable_metadata):
            raise ValueError(f"{mode} differs from full in gold, dataset, slice, or judge")
        if any(run.get(key) != reference_run.get(key) for key in stable_run):
            raise ValueError(f"{mode} differs from full in model or generation settings")
        if mode != "full" and run.get("checkpoint_components") != mode:
            raise ValueError(f"{mode} report has mismatched checkpoint_components")
        if [row["sample_id"] for row in report["details"]] != reference_ids:
            raise ValueError(f"{mode} has a different question sequence")
        if metadata["prediction_count"] != len(reference_ids):
            raise ValueError(f"{mode} does not contain one prediction per gold question")
    groups = {mode: {(level_type, level, kind): group
                     for level_type, level, kind, group in _group_rows(report["summary"])}
              for mode, report in reports.items()}
    if any(set(group) != set(groups["full"]) for group in groups.values()):
        raise ValueError("Ability/answer-type groups differ between reports")
    result = []
    for key in groups["full"]:
        expected_n = groups["full"][key]["total"]
        for mode in MODES:
            group = groups[mode][key]
            if group["total"] != expected_n:
                raise ValueError(f"{mode} has a different denominator for group {key}")
            row = {
                "dataset": reference_metadata["dataset"], "group": key[0],
                "ability_level": key[1], "answer_type": key[2], "mode": mode,
                "n": group["total"], "correct": group["correct"],
                "accuracy": group["accuracy"],
                "delta_accuracy_vs_full": group["accuracy"] - groups["full"][key]["accuracy"],
                "delta_accuracy_vs_adapter_only": group["accuracy"] - groups["adapter_only"][key]["accuracy"],
                "efficiency_included": group["efficiency"]["included"],
                "mean_inference_seconds": group["efficiency"]["mean_inference_seconds"],
                "mean_generated_tokens": group["efficiency"]["mean_generated_tokens"],
            }
            for metric in METRICS:
                row[metric] = group.get(metric, {}).get("mean")
                row[f"{metric}_n"] = group.get(metric, {}).get("count", 0)
            result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--adapter-only", type=Path, required=True)
    parser.add_argument("--first4", type=Path, required=True)
    parser.add_argument("--last4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = dict(zip(MODES, (args.full, args.adapter_only, args.first4, args.last4)))
    reports = {mode: json.loads(path.read_text(encoding="utf-8"))
               for mode, path in paths.items()}
    rows = compare(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} comparable group rows to {args.output}")


if __name__ == "__main__":
    main()
