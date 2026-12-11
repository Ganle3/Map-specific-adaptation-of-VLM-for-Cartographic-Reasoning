#!/usr/bin/env python3
"""Train ViT registers and the complete loaded Qwen3-VL LoRA adapter."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "GRPO_relay"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_core import main


if __name__ == "__main__":
    forbidden = {"--policy-kind", "--placement", "--adapter-train-scope",
                 "--train-adapter"}.intersection(sys.argv[1:])
    if forbidden:
        raise SystemExit("This entry point fixes " + ", ".join(sorted(forbidden)))
    sys.argv[1:1] = [
        "--policy-kind", "vision_register", "--placement", "vision_encoder",
        "--num-relay-tokens", "4", "--train-adapter", "--adapter-train-scope", "all",
        "--max-grad-norm", "0.1",
    ]
    main()
