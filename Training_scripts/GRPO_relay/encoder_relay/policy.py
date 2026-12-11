"""Shared relay tokens through the existing Qwen3-VL vision blocks.

At every fourth block, the same vision block first lets relays read fixed
question embeddings and then processes [updated relay, image]. Question
embeddings are never updated by the visual encoder or written to the decoder.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)


class EncoderRelay(nn.Module):
    """Two trainable relays and one shared 4096->1152 linear bridge."""

    def __init__(self, text_width: int, vision_width: int, *, num_relays: int = 2,
                 interval: int = 4):
        super().__init__()
        if min(text_width, vision_width, num_relays, interval) < 1:
            raise ValueError("Widths, relay count, and interval must be positive")
        self.prototypes = nn.Parameter(torch.empty(num_relays, vision_width))
        nn.init.normal_(self.prototypes, std=0.02)
        self.projector = nn.Linear(text_width, vision_width, bias=False)
        nn.init.orthogonal_(self.projector.weight)
        self.interval = interval

    def trainable_parameters(self):
        return [self.prototypes, self.projector.weight]

    @staticmethod
    def _run(block, states, rope, *, checkpoint_blocks: bool):
        boundaries = torch.tensor([0, states.shape[0]], dtype=torch.int32,
                                  device=states.device)
        def forward(x):
            return block(x, cu_seqlens=boundaries, max_seqlen=x.shape[0],
                         position_embeddings=rope)
        return (checkpoint(forward, states, use_reentrant=False)
                if checkpoint_blocks else forward(states))

    def encode(self, model, source_inputs: dict, question_positions: torch.Tensor,
               *, checkpoint_blocks: bool = False):
        """Return native visual features conditioned on fixed question embeddings.

        This version deliberately supports one still image and one question per
        call, matching the current GRPO rollout unit. It fails closed on video
        or multi-image input so the relay cannot silently mix image segments.
        """
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        visual = base.model.visual
        grid = source_inputs["image_grid_thw"]
        if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
            raise ValueError("Encoder relay currently requires exactly one still image")
        ids = source_inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("Encoder relay currently requires batch size one")
        positions = question_positions.to(ids.device, dtype=torch.long)
        if positions.ndim != 1 or positions.numel() == 0:
            raise ValueError("question_positions must be a nonempty 1-D tensor")
        if int(positions.min()) < 0 or int(positions.max()) >= ids.shape[1]:
            raise ValueError("Question positions lie outside the prompt")
        question = base.get_input_embeddings()(ids[:, positions])[0]
        text = self.projector(question.to(self.projector.weight.dtype))
        text = text.to(dtype=visual.patch_embed.proj.weight.dtype)
        relay = self.prototypes.to(dtype=text.dtype)

        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size, kwargs={},
        )
        image_pos = get_vision_position_ids(grid, visual.spatial_merge_size, kwargs={})
        image_cu, _ = get_vision_attention_seqlens(grid, visual.config, kwargs={})
        image = visual.patch_embed(source_inputs["pixel_values"])
        pos = (visual.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        image = image + pos.to(image.dtype)
        if image_cu.numel() != 2 or int(image_cu[-1]) != image.shape[0]:
            raise ValueError("One-image attention must have exactly one visual segment")
        if image_pos.shape != (image.shape[0], 2):
            raise RuntimeError("Image positions do not match visual patch count")

        relay_pos = torch.zeros((relay.shape[0], 2), device=image.device, dtype=image_pos.dtype)
        text_pos = torch.stack((torch.zeros(text.shape[0], device=image.device,
                                            dtype=image_pos.dtype),
                                torch.arange(text.shape[0], device=image.device,
                                             dtype=image_pos.dtype)), dim=1)
        image_rope = visual.rotary_pos_emb(image, image_pos)
        text_rope = visual.rotary_pos_emb(text, torch.cat((relay_pos, text_pos), dim=0))
        relay_image_rope = visual.rotary_pos_emb(image, torch.cat((relay_pos, image_pos), dim=0))
        deepstack = []
        for index, block in enumerate(visual.blocks):
            if (index + 1) % self.interval == 0:
                joint_text = self._run(block, torch.cat((relay, text)), text_rope,
                                       checkpoint_blocks=checkpoint_blocks)
                # Discard the text rows: only relay reads the fixed question.
                relay = joint_text[:relay.shape[0]]
                joint_image = self._run(block, torch.cat((relay, image)), relay_image_rope,
                                        checkpoint_blocks=checkpoint_blocks)
                relay, image = joint_image[:relay.shape[0]], joint_image[relay.shape[0]:]
            else:
                image = self._run(block, image, image_rope,
                                  checkpoint_blocks=checkpoint_blocks)
            if index in visual.deepstack_visual_indexes:
                deepstack.append(visual.deepstack_merger_list[
                    visual.deepstack_visual_indexes.index(index)](image))

        pooled = visual.merger(image)
        features = BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=image, pooler_output=(pooled,),
            deepstack_features=[(level,) for level in deepstack],
        )
        return features
