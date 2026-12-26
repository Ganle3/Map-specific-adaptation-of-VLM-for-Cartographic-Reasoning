"""Regression checks for Ministral image-size argument handling."""

from __future__ import annotations

import contextlib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from checkpoint_eval.loaders import ministral3


class _Pixels:
    shape = (1, 3, 4, 6)

    def to(self, **kwargs):
        return self


class _Inputs(dict):
    def to(self, **kwargs):
        return self


class _Generated:
    shape = (2,)

    def tolist(self):
        return [7, 8]


class _Output:
    def __getitem__(self, key):
        return _Generated()


class _Model:
    device = "cpu"

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return _Output()


class MinistralImageSizesTests(unittest.TestCase):
    def check_generate(self, image_sizes):
        inputs = _Inputs(input_ids=SimpleNamespace(shape=(1, 3)), pixel_values=_Pixels())
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda *args, **kwargs: inputs,
            decode=lambda ids: "Final answer: yes",
        )
        backend = ministral3.Backend.__new__(ministral3.Backend)
        backend.tokenizer = tokenizer
        backend.model = _Model()
        backend.torch = SimpleNamespace(bfloat16="bf16", inference_mode=contextlib.nullcontext)
        backend.max_pixels = 1_000_000
        with patch.object(ministral3, "build_messages", return_value=[{}]):
            self.assertEqual(backend.generate([Path("map.png")], "question", 10),
                             ("Final answer: yes", 2))
        return backend.model.kwargs["image_sizes"]

    def test_keeps_tokenizer_image_sizes(self):
        image_sizes = [(8, 10)]
        self.assertIs(self.check_generate(image_sizes), image_sizes)

    def test_fills_missing_image_sizes_once(self):
        self.assertEqual(self.check_generate(None), [(4, 6)])


if __name__ == "__main__":
    unittest.main()
