"""Scheme 3 prompt metadata; this scheme inserts no persistent prefill token."""
from __future__ import annotations

import torch

from utils import qwen_lm


RELAY_VISIBLE_SCOPES = ("image_question", "image_only")


def relay_visible_prompt_positions(model, tokenizer, source_inputs: dict,
                                   scope: str = "image_question") -> torch.Tensor:
    """Mark the prompt K/V positions that a temporary relay may read."""
    if scope not in RELAY_VISIBLE_SCOPES:
        raise ValueError(f"Unknown relay visible scope: {scope}")
    ids = source_inputs["input_ids"][0]
    types = source_inputs["mm_token_type_ids"][0]
    config = qwen_lm(model).config

    image_positions = ids.eq(int(config.image_token_id)).nonzero().flatten()
    if not len(image_positions):
        raise RuntimeError("Processor input contains no image placeholder tokens")
    final_image = int(image_positions[-1])
    later_end = ids[final_image + 1:].eq(int(config.vision_end_token_id)).nonzero().flatten()
    if not len(later_end):
        raise RuntimeError("Cannot locate <vision_end> after the final image placeholder")
    vision_end = final_image + 1 + int(later_end[0])

    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) != 1:
        raise RuntimeError("Unexpected Qwen <|im_end|> tokenization")
    user_ends = ids.eq(int(im_end[0])).nonzero().flatten()
    if not len(user_ends):
        raise RuntimeError("Cannot locate the user-turn end before the assistant prefix")
    user_end = int(user_ends[-1])
    if user_end <= vision_end:
        raise RuntimeError("User question span must follow <vision_end>")

    visible = types.eq(1)  # image placeholders, whose K/V contain merged visual features
    if scope == "image_question":
        visible[vision_end + 1:user_end + 1] = True  # question and user-turn terminator
    return visible


def build_prefill(model, tokenizer, source_inputs: dict, global_features,
                  relay_module, *, with_grad: bool,
                  relay_visible_scope: str = "image_question"):
    """Keep the native prompt and attach the shared relay bank for dynamic steps."""
    relays = (relay_module.prototypes if with_grad
              else relay_module.prototypes.detach())
    if relays.ndim != 2 or relays.shape[0] < 1:
        raise ValueError("Scheme 3 requires relay embeddings with shape [R,H], R >= 1")
    return {
        "input_ids": source_inputs["input_ids"],
        "attention_mask": source_inputs["attention_mask"],
        "mm_token_type_ids": source_inputs["mm_token_type_ids"],
        "image_grid_thw": source_inputs["image_grid_thw"],
        "mm_encoder_outputs": {"image": global_features},
        "relay_embeddings": relays,
        "relay_visible_prompt_mask": relay_visible_prompt_positions(
            model, tokenizer, source_inputs, relay_visible_scope
        ),
        "relay_visible_scope": relay_visible_scope,
        "policy_kind": "image_question_cot_shared",
    }, None
