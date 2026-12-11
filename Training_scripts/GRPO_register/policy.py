"""Append learned registers to Qwen3-VL image patches and discard them after ViT."""
from __future__ import annotations

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from encoder_relay.policy import EncoderRelay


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
        grid = source_inputs["image_grid_thw"]
        if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
            raise ValueError("Registers currently require exactly one still image")
        if source_inputs["input_ids"].shape[0] != 1:
            raise ValueError("Registers currently require batch size one")

        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size, kwargs={},
        )
        image_pos = get_vision_position_ids(grid, visual.spatial_merge_size, kwargs={})
        image_cu, _ = get_vision_attention_seqlens(grid, visual.config, kwargs={})
        image = visual.patch_embed(source_inputs["pixel_values"])
        pos = (visual.pos_embed(indices) * weights[:, :, None]).sum(1)
        image = image + pos.to(image.dtype)
        if image_cu.numel() != 2 or int(image_cu[-1]) != image.shape[0]:
            raise ValueError("One-image attention must have exactly one visual segment")
        if image_pos.shape != (image.shape[0], 2):
            raise RuntimeError("Image positions do not match visual patch count")

        registers = self.prototypes.to(dtype=image.dtype)
        n_image = image.shape[0]
        states = torch.cat((image, registers), dim=0)
        # A register is not a spatial patch. Zero coordinates yield identity RoPE.
        register_pos = torch.zeros((registers.shape[0], 2),
                                   device=image.device, dtype=image_pos.dtype)
        rope = visual.rotary_pos_emb(states, torch.cat((image_pos, register_pos), dim=0))
        deepstack = []
        for index, block in enumerate(visual.blocks):
            states = EncoderRelay._run(block, states, rope,
                                       checkpoint_blocks=checkpoint_blocks)
            if index in visual.deepstack_visual_indexes:
                deepstack.append(visual.deepstack_merger_list[
                    visual.deepstack_visual_indexes.index(index)](states[:n_image]))

        image = states[:n_image]  # Registers never enter merger or decoder.
        pooled = visual.merger(image)
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=image, pooler_output=(pooled,),
            deepstack_features=[(level,) for level in deepstack],
        )
