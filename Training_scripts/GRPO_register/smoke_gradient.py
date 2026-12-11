#!/usr/bin/env python3
"""Real-Qwen one-token gradient and register-removal smoke test."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VLM = ROOT.parent
for path in (ROOT, ROOT / "GRPO_relay", VLM / "SparseVLM_eliminateCONTEXT"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from continuous_cache_qwen3vl import _content_inputs, _resize_to_pixel_cap
from data import build_cartographic_prompt, load_mapverse_questions
from rolling_sparse_qwen3vl import load_model
from utils import (clipped_language_grpo_loss, completion_log_probs,
                   explicit_relay_decoder_inputs, generate_from_relays)
from GRPO_register.layout import build_prefill
from GRPO_register.policy import VisionRegisters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mapverse-root", type=Path, required=True)
    parser.add_argument("--mapwise-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset-index", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=100_000)
    parser.add_argument("--num-registers", type=int, default=4)
    args = parser.parse_args()

    item = load_mapverse_questions(args.dataset, args.mapverse_root,
                                   mapwise_root=args.mapwise_root,
                                   limit=args.dataset_index)[-1]
    model, processor = load_model(None, args.adapter, load_in_4bit=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapter = [(name, parameter) for name, parameter in model.named_parameters()
               if any(marker in name for marker in (".lora_A.", ".lora_B.",
                                                       ".lora_embedding_A.", ".lora_embedding_B."))]
    for _, parameter in adapter:
        parameter.requires_grad_(True)
    if not adapter:
        raise RuntimeError("No LoRA tensors in loaded adapter")
    device = model.get_input_embeddings().weight.device
    with Image.open(item.image_path) as handle:
        image = _resize_to_pixel_cap(handle.convert("RGB"), args.max_pixels)
    source = _content_inputs(processor, [image], build_cartographic_prompt(item.question),
                             device, args.max_pixels)
    policy = VisionRegisters(int(model.get_base_model().model.visual.config.hidden_size),
                             num_registers=args.num_registers).to(device)
    augmented, _ = build_prefill(model, processor.tokenizer, source, policy,
                                 item.question, with_grad=True)
    features = augmented["mm_encoder_outputs"]["image"]
    base = model.get_base_model()
    with torch.no_grad():
        decoder_inputs, _, _ = explicit_relay_decoder_inputs(
            model, source["input_ids"], features)
        native_text = base.get_input_embeddings()(source["input_ids"])
        text_mask = source["input_ids"].ne(base.config.image_token_id)
        text_unchanged = torch.equal(decoder_inputs[:, text_mask[0]],
                                     native_text[:, text_mask[0]])
    image_rows = int(source["input_ids"].eq(base.config.image_token_id).sum())
    if image_rows != features.pooler_output[0].shape[0]:
        raise RuntimeError("Register tokens leaked into decoder image placeholders")
    target_ids = processor.tokenizer.encode(" So", add_special_tokens=False)[:1]
    target = torch.tensor(target_ids, device=device)
    current = completion_log_probs(model, augmented, target)
    loss = clipped_language_grpo_loss(current, current.detach(),
                                      torch.tensor(1.0, device=device),
                                      torch.ones_like(current), 0.2)
    loss.backward()
    gradient = policy.prototypes.grad
    register_rms = (0.0 if gradient is None else
                    float(gradient.float().norm()) / math.sqrt(gradient.numel()))
    count = lambda part: sum(part in name and parameter.grad is not None
                             and bool(parameter.grad.count_nonzero())
                             for name, parameter in adapter)
    result = {
        "register_rms": register_rms,
        "register_grad_finite": gradient is not None and bool(torch.isfinite(gradient).all()),
        "visual_lora_tensors": count(".visual.blocks."),
        "merger_lora_tensors": count(".visual.merger.") + count(".visual.deepstack_merger_list."),
        "language_lora_tensors": count(".language_model."),
        "decoder_text_unchanged": text_unchanged,
        "image_feature_rows": image_rows,
        "register_count": args.num_registers,
    }
    with torch.no_grad():
        generated = generate_from_relays(model, **augmented, do_sample=False,
                                         num_beams=1, max_new_tokens=2, use_cache=True)
    result["generated_tokens"] = int(generated.shape[1] - source["input_ids"].shape[1])
    if (register_rms <= 0 or not result["register_grad_finite"]
            or not text_unchanged or result["generated_tokens"] < 1
            or min(result["visual_lora_tensors"], result["merger_lora_tensors"],
                   result["language_lora_tensors"]) == 0):
        raise RuntimeError(json.dumps({"status": "FAIL", **result}))
    print(json.dumps({"status": "PASS", **result}), flush=True)


if __name__ == "__main__":
    main()
