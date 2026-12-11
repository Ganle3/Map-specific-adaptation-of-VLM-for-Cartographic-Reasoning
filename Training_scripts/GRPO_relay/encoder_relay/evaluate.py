#!/usr/bin/env python3
"""Evaluate encoder relay checkpoints with answer-type-aware GRPO metrics."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_core import main


if __name__ == "__main__":
    forbidden = {"--policy-kind", "--placement"}.intersection(sys.argv[1:])
    if forbidden:
        raise SystemExit("This entry point fixes " + ", ".join(sorted(forbidden)))
    sys.argv[1:1] = ["--policy-kind", "encoder_relay",
                     "--placement", "vision_encoder"]
    main()
