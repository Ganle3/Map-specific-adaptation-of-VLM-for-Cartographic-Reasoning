"""Generate dataset predictions; scoring is deliberately a separate command.

Learnable-token variants implement the same Backend(model_name, checkpoint,
load_in_4bit, thinking_mode).generate(images, prompt, max_new_tokens, question=...) interface
and are selected with --backend-module. The adapter-only backend is built in.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from pathlib import Path

EVALUATION_ROOT = Path(__file__).resolve().parents[1]
if str(EVALUATION_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALUATION_ROOT))

from checkpoint_eval.datasets.gold import DATASETS, load_gold  # noqa: E402
from checkpoint_eval.datasets.images import image_paths  # noqa: E402
from checkpoint_eval.prompts import build_prompt  # noqa: E402
from checkpoint_eval.evaluators.frieda_rules import extract_final_answer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backend-module", default="checkpoint_eval.loaders.adapter_only",
                        help="Python module exposing Backend; use a scheme-specific module for learnable tokens")
    parser.add_argument("--checkpoint-components", choices=(
        "full", "relay_only", "adapter_only", "adapter_relay_first4", "adapter_relay_last4",
    ), default="full", help="Relay checkpoint component ablation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--max-pixels", type=int, default=None,
                        help="Cap each source image at this many pixels before model processing")
    parser.add_argument("--thinking-mode", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--response-style", choices=("legacy", "direct", "reasoning"),
                        default="legacy", help="Prompt protocol; recorded and checked on resume")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--start-index", type=int, default=0,
                        help="Zero-based position in the scoreable gold samples")
    parser.add_argument("--limit", type=int, default=None,
                        help="Generate only this many samples; useful for smoke tests")
    parser.add_argument("--resume", action="store_true",
                        help="Append missing samples to an existing JSONL run after checking its settings")
    parser.add_argument("--fail-on-error", action="store_true",
                        help="Stop at the first sample error without writing a failed prediction")
    parser.add_argument("--exclude-reasoning", action="store_true",
                        help="Explicitly omit MapVerse Reasoning rows; required for unfiltered original split")
    args = parser.parse_args()
    if args.checkpoint_components != "full" and (
        args.backend_module != "checkpoint_eval.loaders.relay" or args.checkpoint is None
    ):
        parser.error("Non-full --checkpoint-components requires the relay backend and --checkpoint")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.max_pixels is not None and args.max_pixels < 1:
        parser.error("--max-pixels must be positive")
    if args.start_index < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start-index must be >= 0 and --limit must be positive")
    samples, _ = load_gold(args.dataset, args.gold,
                           exclude_reasoning=args.exclude_reasoning)
    samples = samples[args.start_index:args.start_index + args.limit if args.limit is not None else None]
    if not samples:
        parser.error("No samples in the requested slice")
    if args.output.exists() and not args.resume:
        parser.error(f"Output already exists; use --resume or a new run path: {args.output}")
    completed: set[str] = set()
    checkpoint = str(args.checkpoint) if args.checkpoint else None
    if args.output.exists():
        for line_number, line in enumerate(args.output.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            expected = {
                "dataset": args.dataset, "model": args.model, "checkpoint": checkpoint,
                "backend_module": args.backend_module, "load_in_4bit": not args.no_4bit,
                "max_new_tokens": args.max_new_tokens, "thinking_mode": args.thinking_mode,
                "max_pixels": args.max_pixels,
                "exclude_reasoning": args.exclude_reasoning,
                "response_style": args.response_style,
                "checkpoint_components": args.checkpoint_components,
            }
            for field, value in expected.items():
                legacy_default = {"response_style": "legacy", "checkpoint_components": "full"}.get(field)
                if record.get(field, legacy_default) != value:
                    parser.error(f"Resume settings differ at line {line_number}: {field}")
            sample_id = str(record.get("sample_id", ""))
            if not sample_id or sample_id in completed:
                parser.error(f"Missing/duplicate sample_id at line {line_number}")
            completed.add(sample_id)
        requested = {sample["sample_id"] for sample in samples}
        if completed - requested:
            parser.error("Existing output contains samples outside the requested slice")
    pending = [sample for sample in samples if sample["sample_id"] not in completed]
    if not pending:
        print(f"All {len(samples)} samples already present in {args.output}", flush=True)
        return
    print(f"[INFER] {len(completed)}/{len(samples)} already completed; {len(pending)} pending", flush=True)
    backend_type = importlib.import_module(args.backend_module).Backend
    backend_kwargs = {"load_in_4bit": not args.no_4bit,
                      "thinking_mode": args.thinking_mode}
    if args.max_pixels is not None:
        backend_kwargs["max_pixels"] = args.max_pixels
    if args.backend_module == "checkpoint_eval.loaders.relay":
        backend_kwargs["checkpoint_components"] = args.checkpoint_components
    backend = backend_type(args.model, args.checkpoint, **backend_kwargs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for position, sample in enumerate(pending, start=len(completed) + 1):
            start = time.perf_counter()
            try:
                paths = image_paths(args.dataset, sample, args.image_root)
                prompt = build_prompt(args.dataset, str(sample["question"]),
                                      response_style=args.response_style)
                raw, generated_tokens = backend.generate(
                    paths, prompt, args.max_new_tokens,
                    question=str(sample["question"]),
                )
                error = None
            except Exception as exc:
                if args.fail_on_error:
                    raise RuntimeError(
                        f"Inference failed for sample {sample['sample_id']}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                raw, generated_tokens = "", 0
                error = f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - start
            markers = list(re.finditer(r"final\s+answer\s*:", raw, flags=re.I))
            has_marker = bool(markers)
            visible_reasoning = bool(markers and raw[:markers[-1].start()].strip())
            final = extract_final_answer(raw) if has_marker else ""
            row = {
                "sample_id": sample["sample_id"], "dataset": args.dataset,
                "model": args.model, "checkpoint": checkpoint,
                "backend_module": args.backend_module, "load_in_4bit": not args.no_4bit,
                "raw_response": raw, "final_answer": final,
                "generated_tokens": generated_tokens, "inference_seconds": seconds,
                "max_new_tokens": args.max_new_tokens, "thinking_mode": args.thinking_mode,
                "max_pixels": args.max_pixels,
                "exclude_reasoning": args.exclude_reasoning,
                "response_style": args.response_style,
                "checkpoint_components": args.checkpoint_components,
                "visible_reasoning": visible_reasoning,
                "error": error,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(
                f"[INFER] {position}/{len(samples)} sample_id={sample['sample_id']} "
                f"tokens={generated_tokens} inference_s={seconds:.3f}"
                + (f" visible_reasoning={int(visible_reasoning)}"
                   if args.response_style == "reasoning" else "")
                + (f" error={error}" if error else ""),
                flush=True,
            )
    print(f"Wrote {len(pending)} predictions ({len(completed)} resumed) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
