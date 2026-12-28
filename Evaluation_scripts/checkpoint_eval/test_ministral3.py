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


class _ShapeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def unsqueeze(self, dimension):
        shape = list(self.shape)
        shape.insert(dimension, 1)
        return _ShapeTensor(shape)

    def to(self, **kwargs):
        return self


class _FakeTorch:
    bfloat16 = "bf16"
    long = "long"
    inference_mode = contextlib.nullcontext

    @staticmethod
    def as_tensor(value, dtype=None):
        if isinstance(value, _ShapeTensor):
            return value
        shape = []
        while isinstance(value, list):
            shape.append(len(value))
            value = value[0]
        return _ShapeTensor(shape)

    @staticmethod
    def stack(tensors):
        return _ShapeTensor((len(tensors), *tensors[0].shape))

    nn = SimpleNamespace(functional=SimpleNamespace(
        pad=lambda tensor, padding: _ShapeTensor((
            tensor.shape[0], tensor.shape[1] + padding[2] + padding[3],
            tensor.shape[2] + padding[0] + padding[1],
        )),
    ))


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

    def test_different_size_maps_are_padded_without_losing_true_sizes(self):
        calls = []

        def tokenize(*args, **kwargs):
            calls.append(kwargs)
            return {
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
                "pixel_values": [_ShapeTensor((3, 4, 6)), _ShapeTensor((3, 8, 5))],
                "image_sizes": [[4, 6], [8, 5]],
            }

        backend = ministral3.Backend.__new__(ministral3.Backend)
        backend.tokenizer = SimpleNamespace(
            apply_chat_template=tokenize,
            decode=lambda ids: "Final answer: yes",
        )
        backend.model = _Model()
        backend.torch = _FakeTorch()
        backend.max_pixels = 1_000_000
        with patch.object(ministral3, "build_messages", return_value=[{}]):
            self.assertEqual(
                backend.generate([Path("first.png"), Path("second.png")], "question", 10),
                ("Final answer: yes", 2),
            )
        self.assertIsNone(calls[0]["return_tensors"])
        self.assertEqual(backend.model.kwargs["input_ids"].shape, (1, 3))
        self.assertEqual(backend.model.kwargs["pixel_values"].shape, (2, 3, 8, 6))
        self.assertEqual(backend.model.kwargs["image_sizes"].shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
