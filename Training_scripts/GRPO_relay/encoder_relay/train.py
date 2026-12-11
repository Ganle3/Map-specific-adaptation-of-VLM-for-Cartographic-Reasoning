#!/usr/bin/env python3
"""Train encoder relay, tied projector, and the complete loaded VLM LoRA adapter."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_core import main


if __name__ == "__main__":
    forbidden = {"--policy-kind", "--placement", "--adapter-train-scope"}.intersection(sys.argv[1:])
    if forbidden:
        raise SystemExit("This entry point fixes " + ", ".join(sorted(forbidden)))
    sys.argv[1:1] = [
        "--policy-kind", "encoder_relay",
        "--placement", "vision_encoder",
        "--train-adapter", "--adapter-train-scope", "all",
        "--max-grad-norm", "0.1",
    ]
    main()
