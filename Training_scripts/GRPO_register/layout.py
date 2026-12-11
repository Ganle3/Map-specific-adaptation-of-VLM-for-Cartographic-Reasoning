"""Keep Qwen's native decoder prompt; only image features change."""
from __future__ import annotations


def build_prefill(model, tokenizer, source_inputs, policy, question: str,
                  *, with_grad: bool):
    features = policy.encode(model, source_inputs, checkpoint_blocks=with_grad)
    return {
        "input_ids": source_inputs["input_ids"],
        "attention_mask": source_inputs["attention_mask"],
        "mm_token_type_ids": source_inputs["mm_token_type_ids"],
        "image_grid_thw": source_inputs["image_grid_thw"],
        "mm_encoder_outputs": {"image": features},
        "policy_kind": "vision_register",
    }, None
