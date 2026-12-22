"""Model-independent source-image resizing for checkpoint evaluation."""

from __future__ import annotations

import math

from PIL import Image


def resize_to_max_pixels(image: Image.Image, max_pixels: int | None) -> Image.Image:
    """Limit source-image area without upscaling or changing aspect ratio."""
    if max_pixels is None:
        return image
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    if image.width * image.height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (image.width * image.height))
    size = (max(1, int(image.width * scale)),
            max(1, int(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)
