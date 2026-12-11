"""Append learned registers to Qwen3-VL image patches and discard them after ViT."""
from __future__ import annotations

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

from encoder_relay.policy import EncoderRelay
from encoder_relay.vision_compat import extra_rope, join_rope, legacy_vision, prepare_image


class VisionRegisters(nn.Module):
    """Four 1152-d registers by default; no text bridge or decoder tokens."""

    def __init__(self, vision_width: int, *, num_registers: int = 4):
        super().__init__()
        if vision_width < 1 or num_registers < 1:
            raise ValueError("Register count and vision width must be positive")
        # Keep the shared core's policy parameter/gradient/checkpoint convention.
        self.prototypes = nn.Parameter(torch.empty(num_registers, vision_width))
        nn.init.normal_(self.prototypes, std=0.02)

    def trainable_parameters(self):
        return [self.prototypes]

    def encode(self, model, source_inputs: dict, question_positions=None,
               *, checkpoint_blocks: bool = False):
        """Encode one still image, preserving native patch and DeepStack layout."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        visual = base.model.visual
        image, image_rope = prepare_image(visual, source_inputs)

        registers = self.prototypes.to(dtype=image.dtype)
        n_image = image.shape[0]
        states = torch.cat((image, registers), dim=0)
        # A register is not a spatial patch. Zero coordinates yield identity RoPE.
        register_pos = torch.zeros((registers.shape[0], 2),
                                   device=image.device, dtype=torch.long)
        rope = join_rope(image_rope, extra_rope(visual, registers, register_pos))
        deepstack = []
        for index, block in enumerate(visual.blocks):
            states = EncoderRelay._run(block, states, rope,
                                       checkpoint_blocks=checkpoint_blocks,
                                       legacy=legacy_vision(visual))
            if index in visual.deepstack_visual_indexes:
                deepstack.append(visual.deepstack_merger_list[
                    visual.deepstack_visual_indexes.index(index)](states[:n_image]))

        image = states[:n_image]  # Registers never enter merger or decoder.
        pooled = visual.merger(image)
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=image, pooler_output=(pooled,),
            deepstack_features=[(level,) for level in deepstack],
        )
