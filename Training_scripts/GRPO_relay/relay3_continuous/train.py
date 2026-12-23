#!/usr/bin/env python3
"""Relay3 GRPO with continuous answer-type rewards.

The shared core owns rollout/replay, scoring, optimizer and checkpoint logic.
This entry point pins the dynamic append placement and continuous reward mode.
"""
from __future__ import annotations

import sys
from pathlib import Path


RELAY_ROOT = Path(__file__).resolve().parents[1]


def prepare_argv(argv: list[str]) -> list[str]:
    fixed_options = {
        "--policy-kind", "--placement", "--relay-layer-mode",
        "--correctness-reward-mode", "--train-adapter", "--max-grad-norm",
    }
    specified = {argument.split("=", 1)[0] for argument in argv}
    forbidden = fixed_options & specified
    if forbidden:
        raise ValueError(f"This entry point fixes {', '.join(sorted(forbidden))}")
    relay_only = "--relay-only" in argv
    if relay_only:
        argv = [argument for argument in argv if argument != "--relay-only"]
    relay_count = [] if "--num-relay-tokens" in specified else ["--num-relay-tokens", "8"]
    return [
        "--policy-kind", "image_question_cot_shared",
        "--placement", "dynamic_cot_relay",
        "--relay-layer-mode", "continuous",
        "--correctness-reward-mode", "continuous",
        *([] if relay_only else ["--train-adapter"]),
        "--max-grad-norm", "0.1",
        *relay_count,
        *argv,
    ]


def main() -> None:
    try:
        sys.argv[1:] = prepare_argv(sys.argv[1:])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if str(RELAY_ROOT) not in sys.path:
        sys.path.insert(0, str(RELAY_ROOT))
    from train_core import main as train_main
    train_main()


if __name__ == "__main__":
    main()
