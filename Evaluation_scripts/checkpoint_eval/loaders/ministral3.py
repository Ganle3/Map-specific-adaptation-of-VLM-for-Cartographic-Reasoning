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

    def generate(self, image_paths: list[Path], prompt: str, max_new_tokens: int) -> tuple[str, int]:
        tokenized = self.tokenizer.apply_chat_template(
            build_messages(image_paths, prompt, self.max_pixels), return_tensors="pt", return_dict=True,
        )
        tokenized = tokenized.to(device=self.model.device)
        pixels = tokenized.get("pixel_values")
        if pixels is None:
            raise ValueError("MistralCommonBackend did not return pixel_values")
        tokenized["pixel_values"] = pixels.to(dtype=self.torch.bfloat16)
        # Mistral 3 requires one image size per supplied image. The tokenizer
        # pads processed images to a common shape, which is what the vision
        # encoder consumes (see the model card's single-image example).
        image_sizes = [tuple(pixels.shape[-2:])] * len(image_paths)
        prompt_length = tokenized["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(
                **tokenized, image_sizes=image_sizes, max_new_tokens=max_new_tokens,
                do_sample=False, use_cache=True,
            )
        generated = output[0, prompt_length:]
        return self.tokenizer.decode(generated.tolist()).strip(), int(generated.shape[0])
