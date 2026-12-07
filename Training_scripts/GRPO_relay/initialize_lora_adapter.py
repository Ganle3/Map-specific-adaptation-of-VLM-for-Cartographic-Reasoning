#!/usr/bin/env python3
"""Create a fresh joint Qwen3-VL LoRA adapter without using a checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model


THIS_DIR = Path(__file__).resolve().parent
VLM_ROOT = THIS_DIR.parents[1]
MODEL_CODE = VLM_ROOT / "SparseVLM_eliminateCONTEXT"
if str(MODEL_CODE) not in sys.path:
    sys.path.insert(0, str(MODEL_CODE))

from rolling_sparse_qwen3vl import load_model


def joint_targets() -> set[str]:
    vision = {
        f"model.visual.blocks.{index}.{suffix}"
        for index in range(27)
        for suffix in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    }
    mergers = {
        f"model.visual.{module}.linear_fc{linear}"
        for module in ("merger", *(f"deepstack_merger_list.{index}" for index in range(3)))
        for linear in (1, 2)
    }
    language = {
        f"model.language_model.layers.{index}.{suffix}"
        for index in range(36)
        for suffix in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        )
    }
    return vision | mergers | language


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.rank < 1:
        parser.error("--rank must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory is not empty: {args.output}")

    # Force the one-process initialization step onto one GPU. The subsequent
    # torchrun training still creates one complete replica on each GPU.
    os.environ.setdefault("LOCAL_RANK", "0")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    base, _ = load_model(args.model, None, load_in_4bit=True)
    targets = joint_targets()
    target_regex = "^(?:" + "|".join(re.escape(name) for name in sorted(targets)) + ")$"
    config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=target_regex,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)

    found = set(model.targeted_module_names)
    if found != targets:
        raise RuntimeError(
            f"LoRA target mismatch: missing={sorted(targets - found)[:10]}, "
            f"extra={sorted(found - targets)[:10]}"
        )
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if len(trainable) != 2 * len(targets) or any(
        ".lora_A." not in name and ".lora_B." not in name for name, _ in trainable
    ):
        raise RuntimeError("Fresh adapter exposes unexpected trainable parameters")
    nonzero_b = [
        name for name, value in trainable
        if ".lora_B." in name and torch.count_nonzero(value.detach()).item() != 0
    ]
    if nonzero_b:
        raise RuntimeError(f"Expected zero-initialized LoRA B tensors: {nonzero_b[:5]}")

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    manifest = {
        "initialization": "fresh_peft_default_A_kaiming_B_zero",
        "base_model": args.model,
        "rank": args.rank,
        "alpha": args.rank,
        "seed": args.seed,
        "target_module_count": len(targets),
        "trainable_tensor_count": len(trainable),
        "trainable_parameter_count": sum(value.numel() for _, value in trainable),
        "source_adapter": None,
    }
    (args.output / "fresh_initialization.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
