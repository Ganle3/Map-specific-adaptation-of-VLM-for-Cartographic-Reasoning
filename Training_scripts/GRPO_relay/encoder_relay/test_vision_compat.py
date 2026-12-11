"""Small legacy-vision API test; no model weights or GPU needed."""
from __future__ import annotations

import torch

from encoder_relay.policy import EncoderRelay
from encoder_relay.vision_compat import extra_rope, join_rope, prepare_image


class LegacyVision:
    def patch_embed(self, pixels):
        return pixels

    def fast_pos_embed_interpolate(self, grid):
        return torch.zeros((int(grid[0].prod()), 8))

    def rot_pos_emb(self, grid):
        return torch.zeros((int(grid[0].prod()), 4))

    def rotary_pos_emb(self, length):
        return torch.arange(length, dtype=torch.float32)[:, None].expand(-1, 2)


def test_legacy_positions():
    visual = LegacyVision()
    source = {
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "input_ids": torch.zeros((1, 3), dtype=torch.long),
        "pixel_values": torch.ones((4, 8)),
    }
    image, image_rope = prepare_image(visual, source)
    assert image.shape == (4, 8)
    assert image_rope[0].shape == (4, 8)
    assert torch.equal(image_rope[0], torch.ones_like(image_rope[0]))
    zero = extra_rope(visual, torch.zeros((2, 8)), torch.zeros((2, 2), dtype=torch.long))
    assert torch.equal(zero[0], torch.ones_like(zero[0]))
    assert torch.equal(zero[1], torch.zeros_like(zero[1]))
    text_pos = torch.tensor([[0, 0], [0, 1], [0, 2]])
    text = extra_rope(visual, torch.zeros((3, 8)), text_pos)
    assert text[0].shape == (3, 8)
    assert not torch.equal(text[0][0], text[0][2])
    assert join_rope(zero, image_rope)[0].shape == (6, 8)

    class LegacyBlock:
        def __call__(self, states, **kwargs):
            assert "max_seqlen" not in kwargs
            assert kwargs["cu_seqlens"].tolist() == [0, 6]
            return states

    states = torch.zeros((6, 8))
    EncoderRelay._run(LegacyBlock(), states, join_rope(zero, image_rope),
                      checkpoint_blocks=False, legacy=True)


if __name__ == "__main__":
    test_legacy_positions()
    print("legacy vision compatibility PASS")
