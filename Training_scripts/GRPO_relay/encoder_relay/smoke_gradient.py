#!/usr/bin/env python3
"""Real-model route/gradient audit with a nonzero policy advantage."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VLM = ROOT.parents[1]
for path in (ROOT, VLM / "SparseVLM_eliminateCONTEXT"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from continuous_cache_qwen3vl import _content_inputs, _resize_to_pixel_cap
from data import build_cartographic_prompt, load_mapverse_questions
from rolling_sparse_qwen3vl import load_model
from utils import (clipped_language_grpo_loss, completion_log_probs,
                   decoder_hidden_size, explicit_relay_decoder_inputs,
                   generate_from_relays)
from encoder_relay.layout import build_prefill, question_positions
from encoder_relay.policy import EncoderRelay


def _stats(parameter):
    gradient = parameter.grad
    if gradient is None:
        return {"rms": 0.0, "norm": 0.0, "finite": False}
    values = gradient.float()
    return {"rms": float(values.norm()) / math.sqrt(values.numel()),
            "norm": float(values.norm()),
            "finite": bool(torch.isfinite(values).all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mapverse-root", type=Path, required=True)
    parser.add_argument("--mapwise-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset-index", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=100_000)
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
    if not adapter:
        raise RuntimeError("Loaded model has no LoRA adapter")
    for _, parameter in adapter:
        parameter.requires_grad_(True)
    device = model.get_input_embeddings().weight.device
    with Image.open(item.image_path) as handle:
        image = _resize_to_pixel_cap(handle.convert("RGB"), args.max_pixels)
    source = _content_inputs(processor, [image], build_cartographic_prompt(item.question),
                             device, args.max_pixels)
    base = model.get_base_model()
    policy = EncoderRelay(decoder_hidden_size(model),
                          base.model.visual.config.hidden_size).to(device)
    augmented, _ = build_prefill(model, processor.tokenizer, source, policy,
                                 item.question, with_grad=True)
    features = augmented["mm_encoder_outputs"]["image"]
    positions = question_positions(processor.tokenizer, source["input_ids"], item.question)
    with torch.no_grad():
        decoder_inputs, _, _ = explicit_relay_decoder_inputs(
            model, source["input_ids"], features)
        original_question = base.get_input_embeddings()(source["input_ids"][:, positions])
        unchanged_text = torch.equal(decoder_inputs[:, positions], original_question)
    if int(source["input_ids"].eq(base.config.image_token_id).sum()) != features.pooler_output[0].shape[0]:
        raise RuntimeError("Image placeholders do not match encoder features")
    target_ids = processor.tokenizer.encode(" So", add_special_tokens=False)[:1]
    if not target_ids:
        raise RuntimeError("Smoke target did not tokenize")
    target = torch.tensor(target_ids, device=device)
    current = completion_log_probs(model, augmented, target)
    loss = clipped_language_grpo_loss(current, current.detach(),
                                      torch.tensor(1.0, device=device),
                                      torch.ones_like(current), 0.2)
    loss.backward()
    relay_before = policy.prototypes.detach().clone()
    projector_before = policy.projector.weight.detach().clone()
    def count(part):
        return sum(part in name and parameter.grad is not None
                   and bool(parameter.grad.count_nonzero()) for name, parameter in adapter)
    result = {
        "relay": _stats(policy.prototypes),
        "projector": _stats(policy.projector.weight),
        "visual_lora_tensors": count(".visual.blocks."),
        "merger_lora_tensors": count(".visual.merger.") + count(".visual.deepstack_merger_list."),
        "language_lora_tensors": count(".language_model."),
        "decoder_question_unchanged": unchanged_text,
        "image_feature_rows": int(features.pooler_output[0].shape[0]),
    }
    optimizer = torch.optim.AdamW([
        {"params": [policy.prototypes], "lr": 2e-3, "weight_decay": 0.0},
        {"params": [policy.projector.weight], "lr": 1e-4, "weight_decay": 0.0},
        {"params": [parameter for _, parameter in adapter], "lr": 5e-6},
    ])
    torch.nn.utils.clip_grad_norm_(policy.trainable_parameters() +
                                   [parameter for _, parameter in adapter], 0.1)
    optimizer.step()
    result["relay_update_norm"] = float((policy.prototypes.detach() - relay_before).norm())
    result["projector_update_norm"] = float((policy.projector.weight.detach() - projector_before).norm())
    with torch.no_grad():
        generated = generate_from_relays(
            model, **augmented, do_sample=False, num_beams=1,
            max_new_tokens=2, use_cache=True,
        )
        original_features = policy.encode(model, source, positions)
        changed_source = dict(source)
        changed_source["input_ids"] = source["input_ids"].clone()
        changed_source["input_ids"][:, positions] = torch.roll(
            changed_source["input_ids"][:, positions], shifts=1, dims=1)
        changed_features = policy.encode(model, changed_source, positions)
    result["generated_tokens"] = int(generated.shape[1] - source["input_ids"].shape[1])
    result["image_change_from_question_norm"] = float((
        original_features.pooler_output[0] - changed_features.pooler_output[0]).float().norm())
    if (min(result["relay"]["rms"], result["projector"]["rms"]) <= 0
            or not result["relay"]["finite"] or not result["projector"]["finite"]
            or min(result["visual_lora_tensors"], result["merger_lora_tensors"],
                   result["language_lora_tensors"]) == 0
            or not result["decoder_question_unchanged"]
            or result["relay_update_norm"] <= 0 or result["projector_update_norm"] <= 0
            or result["generated_tokens"] < 1
            or result["image_change_from_question_norm"] <= 0):
        raise RuntimeError(json.dumps({"status": "FAIL", **result}))
    print(json.dumps({"status": "PASS", **result}), flush=True)


if __name__ == "__main__":
    main()
