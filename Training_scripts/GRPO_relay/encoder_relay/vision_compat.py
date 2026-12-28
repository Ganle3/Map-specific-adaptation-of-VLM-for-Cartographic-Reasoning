"""Native Qwen3-VL ViT preparation across Transformers vision API versions.

Older releases keep position helpers on the vision module; newer releases
expose them in transformers.vision_utils. Preserve each release's native image
positions, then use a neutral zero-coordinate RoPE for non-spatial tokens.
"""
from __future__ import annotations

import torch


def legacy_vision(visual) -> bool:
    return callable(getattr(visual, "fast_pos_embed_interpolate", None)) and callable(
        getattr(visual, "rot_pos_emb", None)
    )


def split_still_images(source_inputs: dict) -> list[dict]:
    """Expose each image's contiguous Qwen patches without changing their order.

    The learned vision parameters are shared across images, but each image
    must keep its own grid/RoPE and its own visual attention segment.
    """
    grid = source_inputs["image_grid_thw"]
    pixels = source_inputs["pixel_values"]
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.shape[0] < 1:
        raise ValueError("Expected one or more image_grid_thw rows")
    if source_inputs["input_ids"].shape[0] != 1:
        raise ValueError("Encoder vision tokens require batch size one")
    if any(int(row[0]) != 1 for row in grid):
        raise ValueError("Encoder vision tokens support still images, not video")
    counts = [int(row.prod()) for row in grid]
    if sum(counts) != pixels.shape[0]:
        raise ValueError("Image grids do not match the pixel patch count")
    output = []
    start = 0
    for index, count in enumerate(counts):
        output.append({
            "input_ids": source_inputs["input_ids"],
            "image_grid_thw": grid[index:index + 1],
            "pixel_values": pixels[start:start + count],
        })
        start += count
    return output


def prepare_image(visual, source_inputs: dict):
    """Return patch states and native image RoPE for exactly one still image."""
    grid = source_inputs["image_grid_thw"]
    if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError("Encoder vision tokens require exactly one still image")
    if source_inputs["input_ids"].shape[0] != 1:
        raise ValueError("Encoder vision tokens require batch size one")
    image = visual.patch_embed(source_inputs["pixel_values"])

    if legacy_vision(visual):
        image = image + visual.fast_pos_embed_interpolate(grid).to(image.dtype)
        raw = visual.rot_pos_emb(grid).reshape(image.shape[0], -1)
        phase = torch.cat((raw, raw), dim=-1)
        image_rope = (phase.cos(), phase.sin())
    else:
        # Import lazily: these functions do not exist in the Euler container's
        # older Transformers build and must not break module import there.
        from transformers.vision_utils import (
            get_vision_attention_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_position_ids,
        )

        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size, kwargs={},
        )
        pos = (visual.pos_embed(indices) * weights[:, :, None]).sum(1)
        image = image + pos.to(image.dtype)
        image_pos = get_vision_position_ids(grid, visual.spatial_merge_size, kwargs={})
        image_cu, _ = get_vision_attention_seqlens(grid, visual.config, kwargs={})
        if image_cu.numel() != 2 or int(image_cu[-1]) != image.shape[0]:
            raise ValueError("One-image attention must have exactly one visual segment")
        if image_pos.shape != (image.shape[0], 2):
            raise RuntimeError("Image positions do not match visual patch count")
        image_rope = visual.rotary_pos_emb(image, image_pos)

    if int(grid[0].prod()) != image.shape[0]:
        raise RuntimeError("Image grid and patch count differ")
    return image, image_rope


def extra_rope(visual, states: torch.Tensor, positions: torch.Tensor):
    """RoPE for relay/register (0,0) and optional ordered text (0,j)."""
    if positions.shape != (states.shape[0], 2):
        raise ValueError("Extra-token coordinates do not match states")
    if legacy_vision(visual):
        if int(positions.min()) < 0:
            raise ValueError("Visual RoPE positions must be non-negative")
        table = visual.rotary_pos_emb(int(positions.max()) + 1)
        raw = table[positions.to(table.device, dtype=torch.long)].flatten(1)
        phase = torch.cat((raw, raw), dim=-1)
        return phase.cos(), phase.sin()
    return visual.rotary_pos_emb(states, positions)


def join_rope(*parts):
    """Concatenate RoPE tuples in exactly the same order as token states."""
    return tuple(torch.cat([part[index] for part in parts], dim=0)
                 for index in (0, 1))
