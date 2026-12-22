"""Adapter-only Qwen/Gemma loader using the shared checkpoint generation core."""

from __future__ import annotations

from pathlib import Path

from checkpoint_eval.loaders import vlm


class Backend:
    def __init__(self, model_name: str, checkpoint: Path | None, *, load_in_4bit: bool,
                 thinking_mode: str):
        self.model, self.processor, _ = vlm.load_model_and_processor(
            model_name=model_name, adapter_path=checkpoint, load_in_4bit=load_in_4bit
        )
        self.thinking_mode = thinking_mode

    def generate(self, image_paths: list[Path], prompt: str, max_new_tokens: int) -> tuple[str, int]:
        if len(image_paths) == 1:
            return vlm.generate_response(
                self.model, self.processor, image_paths[0], prompt,
                max_new_tokens=max_new_tokens, thinking_mode=self.thinking_mode,
            )
        import torch
        from PIL import Image

        images = []
        try:
            for path in image_paths:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            inputs = vlm.prepare_multimodal_inputs_multi(
                self.processor, images, prompt, thinking_mode=self.thinking_mode
            )
            inputs = vlm.move_inputs_to_model_device(inputs, self.model)
            input_length = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                ids = self.model.generate(**inputs, do_sample=False, use_cache=True,
                                          max_new_tokens=max_new_tokens)
            generated = ids[:, input_length:]
            text = self.processor.batch_decode(generated, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0]
            return text.strip(), int(generated.shape[1])
        finally:
            for image in images:
                image.close()
