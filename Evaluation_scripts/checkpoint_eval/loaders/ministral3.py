"""Native Mistral 3 vision backend for the common checkpoint evaluator.

The Mistral 3 HF release uses MistralCommonBackend for multimodal tokenization;
the generic AutoProcessor path is not equivalent for this model family.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

from checkpoint_eval.loaders.image_utils import resize_to_max_pixels


def image_data_url(path: Path, max_pixels: int | None = None) -> str:
    """Give mistral-common a portable image URL without network access."""
    from PIL import Image

    with Image.open(path) as source:
        output = io.BytesIO()
        resize_to_max_pixels(source.convert("RGB"), max_pixels).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def build_messages(paths: list[Path], prompt: str,
                   max_pixels: int | None = None) -> list[dict]:
    if not paths:
        raise ValueError("At least one map image is required")
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            *({"type": "image_url", "image_url": {"url": image_data_url(path, max_pixels)}}
              for path in paths),
        ],
    }]


def pad_multi_image_inputs(tokenized, torch):
    """Batch variable-size Pixtral images without changing their true sizes.

    MistralCommonBackend's ``return_tensors='pt'`` stacks its processed
    images directly, which fails when a FRIEDA question has maps with
    different shapes. Its list output retains each image and image_sizes.
    Pixtral uses image_sizes to ignore the right/bottom tensor padding.
    """
    images = tokenized.get("pixel_values")
    if not isinstance(images, list) or not images:
        raise ValueError("MistralCommonBackend did not return an image list")
    sizes = tokenized.get("image_sizes")
    if sizes is None or len(sizes) != len(images):
        raise ValueError("Missing or mismatched Mistral image_sizes")
    tensors = [torch.as_tensor(image) for image in images]
    if any(tensor.ndim != 3 for tensor in tensors):
        raise ValueError("Expected channel-first Mistral image arrays")
    if any(tuple(map(int, size)) != tuple(tensor.shape[-2:])
           for size, tensor in zip(sizes, tensors)):
        raise ValueError("Mistral image_sizes do not match pixel arrays")
    height = max(tensor.shape[-2] for tensor in tensors)
    width = max(tensor.shape[-1] for tensor in tensors)
    result = {}
    for key, value in tokenized.items():
        if key in {"pixel_values", "image_sizes"}:
            continue
        tensor = torch.as_tensor(value)
        if key in {"input_ids", "attention_mask"} and tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        result[key] = tensor
    result["pixel_values"] = torch.stack([
        torch.nn.functional.pad(tensor, (0, width - tensor.shape[-1],
                                         0, height - tensor.shape[-2]))
        for tensor in tensors
    ])
    result["image_sizes"] = torch.as_tensor(sizes, dtype=torch.long)
    return result


class Backend:
    def __init__(self, model_name: str, checkpoint: Path | None, *, load_in_4bit: bool,
                 thinking_mode: str, max_pixels: int | None = None):
        if checkpoint is not None:
            raise ValueError("The Ministral 3 baseline backend does not load adapters")
        if thinking_mode == "off":
            raise ValueError("The Ministral 3 Reasoning baseline cannot disable reasoning")
        import torch
        from transformers import BitsAndBytesConfig, Mistral3ForConditionalGeneration, MistralCommonBackend

        self.torch = torch
        self.max_pixels = max_pixels
        self.tokenizer = MistralCommonBackend.from_pretrained(model_name)
        quantization = (BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        ) if load_in_4bit else None)
        self.model = Mistral3ForConditionalGeneration.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map={"": 0},
            quantization_config=quantization, low_cpu_mem_usage=True,
        ).eval()

    def generate(self, image_paths: list[Path], prompt: str, max_new_tokens: int,
                 *, question: str | None = None) -> tuple[str, int]:
        messages = build_messages(image_paths, prompt, self.max_pixels)
        if len(image_paths) > 1:
            unbatched = self.tokenizer.apply_chat_template(
                messages, return_tensors=None, return_dict=True,
            )
            tokenized = pad_multi_image_inputs(unbatched, self.torch)
            tokenized = {key: value.to(device=self.model.device)
                         for key, value in tokenized.items()}
        else:
            tokenized = self.tokenizer.apply_chat_template(
                messages, return_tensors="pt", return_dict=True,
            ).to(device=self.model.device)
        pixels = tokenized.get("pixel_values")
        if pixels is None:
            raise ValueError("MistralCommonBackend did not return pixel_values")
        tokenized["pixel_values"] = pixels.to(dtype=self.torch.bfloat16)
        # Recent MistralCommonBackend versions already return image_sizes.
        # Only fill it for older versions, and pass it to generate exactly once.
        if tokenized.get("image_sizes") is None:
            tokenized["image_sizes"] = [tuple(pixels.shape[-2:])] * len(image_paths)
        prompt_length = tokenized["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **tokenized, max_new_tokens=max_new_tokens,
                do_sample=False, use_cache=True,
            )
        generated = output[0, prompt_length:]
        return self.tokenizer.decode(generated.tolist()).strip(), int(generated.shape[0])
