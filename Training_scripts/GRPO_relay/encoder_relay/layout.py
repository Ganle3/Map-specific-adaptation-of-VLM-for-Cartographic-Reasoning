"""Find the actual question tokens and assemble native Qwen decoder inputs."""
from __future__ import annotations

import torch


def question_positions(tokenizer, input_ids: torch.Tensor, question: str) -> torch.Tensor:
    if input_ids.shape[0] != 1 or not question.strip():
        raise ValueError("Expected one prompt and a nonempty question")
    ids = input_ids[0].tolist()
    for candidate in (question, "\n" + question, "\n\n" + question):
        needle = tokenizer.encode(candidate, add_special_tokens=False)
        hits = [start for start in range(len(ids) - len(needle) + 1)
                if ids[start:start + len(needle)] == needle]
        if hits:
            start = hits[-1]
            return torch.arange(start, start + len(needle), device=input_ids.device)
    # Byte-level tokenization can merge the first/last word with surrounding
    # whitespace or punctuation, so separately tokenizing the question need
    # not reproduce its IDs inside the chat prompt. Align on decoded offsets.
    def decoded_length(count):
        return len(tokenizer.decode(ids[:count], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False))
    full = tokenizer.decode(ids, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
    char_start = full.rfind(question)
    if char_start < 0:
        raise RuntimeError("Question text was not found in decoded processor prompt")
    char_end = char_start + len(question)
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if decoded_length(mid) <= char_start:
            lo = mid + 1
        else:
            hi = mid
    first = lo - 1
    lo, hi = first + 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if decoded_length(mid) < char_end:
            lo = mid + 1
        else:
            hi = mid
    if first < 0 or lo <= first or lo > len(ids):
        raise RuntimeError("Could not align decoded question with token positions")
    return torch.arange(first, lo, device=input_ids.device)


def build_prefill(model, tokenizer, source_inputs, policy, question: str,
                  *, with_grad: bool):
    positions = question_positions(tokenizer, source_inputs["input_ids"], question)
    features = policy.encode(
        model, source_inputs, positions, checkpoint_blocks=with_grad,
    )
    augmented = {
        "input_ids": source_inputs["input_ids"],
        "attention_mask": source_inputs["attention_mask"],
        "mm_token_type_ids": source_inputs["mm_token_type_ids"],
        "image_grid_thw": source_inputs["image_grid_thw"],
        "mm_encoder_outputs": {"image": features},
        "policy_kind": "encoder_relay",
    }
    return augmented, None
