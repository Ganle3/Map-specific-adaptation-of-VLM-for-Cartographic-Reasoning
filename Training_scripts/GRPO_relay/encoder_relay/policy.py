"""Shared relay tokens through the existing Qwen3-VL vision blocks.

At every fourth block, the same vision block first lets relays read fixed
question embeddings and then processes [updated relay, image]. Question
embeddings are never updated by the visual encoder or written to the decoder.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

from .vision_compat import extra_rope, join_rope, legacy_vision, prepare_image, split_still_images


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
    def _run(block, states, rope, *, checkpoint_blocks: bool, legacy: bool = False):
        boundaries = torch.tensor([0, states.shape[0]], dtype=torch.int32,
                                  device=states.device)
        def forward(x):
            kwargs = {"cu_seqlens": boundaries, "position_embeddings": rope}
            if not legacy:
                kwargs["max_seqlen"] = x.shape[0]
            return block(x, **kwargs)
        return (checkpoint(forward, states, use_reentrant=False)
                if checkpoint_blocks else forward(states))

    def encode(self, model, source_inputs: dict, question_positions: torch.Tensor,
               *, checkpoint_blocks: bool = False):
        """Apply the same learned relays to every still image independently."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        visual = base.model.visual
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
        hidden_states = []
        pooled_images = []
        deepstack_images = []
        for single_inputs in split_still_images(source_inputs):
            # Reset to the same trained bank for each image. Do not carry
            # transient relay states from map 1 into map 2.
            relay = self.prototypes.to(dtype=text.dtype)
            image, image_rope = prepare_image(visual, single_inputs)
            relay_pos = torch.zeros((relay.shape[0], 2), device=image.device, dtype=torch.long)
            text_pos = torch.stack((torch.zeros(text.shape[0], device=image.device,
                                                dtype=torch.long),
                                    torch.arange(text.shape[0], device=image.device,
                                                 dtype=torch.long)), dim=1)
            relay_rope = extra_rope(visual, relay, relay_pos)
            text_rope = join_rope(relay_rope, extra_rope(visual, text, text_pos))
            relay_image_rope = join_rope(relay_rope, image_rope)
            deepstack = []
            for index, block in enumerate(visual.blocks):
                if (index + 1) % self.interval == 0:
                    joint_text = self._run(block, torch.cat((relay, text)), text_rope,
                                           checkpoint_blocks=checkpoint_blocks,
                                           legacy=legacy_vision(visual))
                    # Discard the text rows: only relay reads the fixed question.
                    relay = joint_text[:relay.shape[0]]
                    joint_image = self._run(block, torch.cat((relay, image)), relay_image_rope,
                                            checkpoint_blocks=checkpoint_blocks,
                                            legacy=legacy_vision(visual))
                    relay, image = joint_image[:relay.shape[0]], joint_image[relay.shape[0]:]
                else:
                    image = self._run(block, image, image_rope,
                                      checkpoint_blocks=checkpoint_blocks,
                                      legacy=legacy_vision(visual))
                if index in visual.deepstack_visual_indexes:
                    deepstack.append(visual.deepstack_merger_list[
                        visual.deepstack_visual_indexes.index(index)](image))
            hidden_states.append(image)
            pooled_images.append(visual.merger(image))
            deepstack_images.append(deepstack)

        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=torch.cat(hidden_states, dim=0),
            pooler_output=tuple(pooled_images),
            deepstack_features=[tuple(level) for level in zip(*deepstack_images)],
        )
