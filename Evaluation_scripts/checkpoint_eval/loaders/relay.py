"""Qwen3-VL relay-policy checkpoint backend (adapter-only and learnable tokens).

The relay model operations remain in Training_scripts/GRPO_relay because they
define the trained architecture. This module only adapts them to the common
checkpoint inference interface; it never scores predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _relay_modules():
    vlm_root = Path(__file__).resolve().parents[3]
    relay_root = vlm_root / "Training_scripts" / "GRPO_relay"
    if str(relay_root) not in sys.path:
        sys.path.insert(0, str(relay_root))
    from evaluate_core import checkpoint_adapter_path, load_policy
    from continuous_cache_qwen3vl import _content_inputs, _resize_to_pixel_cap
    from rolling_sparse_qwen3vl import load_model
    from relay_module import RelayModule
    from utils import build_adapter_only_prefill, decoder_hidden_size, encode_global_image, generate_from_relays
    from only_visual_relay.layout import build_prefill as visual_prefill
    from Image_question_shared_relay.layout import build_prefill as shared_prefill
    from Image_question_CoT_shared_relay.layout import build_prefill as cot_prefill
    from Image_question_CoT_shared_relay.dynamic_decode import generate_with_cot_relay
    return locals()


class Backend:
    def __init__(self, model_name: str, checkpoint: Path | None, *,
                 load_in_4bit: bool, thinking_mode: str, max_pixels: int | None = None):
        import torch

        if checkpoint is None:
            raise ValueError("Relay backend requires a .pt checkpoint")
        if thinking_mode != "auto":
            raise ValueError("Relay backend uses the trained prompt protocol; thinking_mode must be auto")
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file() or checkpoint.suffix != ".pt":
            raise FileNotFoundError(f"Expected a relay .pt checkpoint: {checkpoint}")
        self.ops = _relay_modules()
        self.checkpoint = checkpoint
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.policy_kind = str(state.get("policy_kind", ""))
        placements = {
            "adapter_only": ("none", None, "generate_from_relays"),
            "only_visual": ("after_vision_end", "visual_prefill", "generate_from_relays"),
            "image_question_shared": ("shared_dual_placement", "shared_prefill", "generate_from_relays"),
            "image_question_cot_shared": ("dynamic_cot_relay", "cot_prefill", "generate_with_cot_relay"),
        }
        if self.policy_kind not in placements:
            raise ValueError(f"Unsupported relay policy_kind: {self.policy_kind!r}")
        self.placement, builder, generator = placements[self.policy_kind]
        if state.get("placement") != self.placement:
            raise ValueError("Relay checkpoint placement does not match policy_kind")
        self.builder = self.ops[builder] if builder else None
        self.generator = self.ops[generator]
        self.relay_visible_scope = str(state.get("relay_visible_scope", "image_question"))
        self.relay_layer_mode = str(state.get("relay_layer_mode", "continuous"))
        self.max_pixels = int(state.get("max_pixels", 1_000_000))
        if max_pixels is not None and max_pixels != self.max_pixels:
            raise ValueError("Requested max_pixels differs from relay checkpoint training metadata")
        self.model, self.processor = self.ops["load_model"](
            model_name or None,
            self.ops["checkpoint_adapter_path"](checkpoint),
            load_in_4bit=load_in_4bit,
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = self.model.get_input_embeddings().weight.device
        self.policy = None
        if self.policy_kind != "adapter_only":
            count = int(state.get("num_relay_tokens", 0))
            if count < 1:
                raise ValueError("Relay checkpoint has invalid num_relay_tokens")
            self.policy = self.ops["RelayModule"](
                self.ops["decoder_hidden_size"](self.model), num_relays=count,
            ).to(self.device).eval()
            loaded = self.ops["load_policy"](
                self.policy, checkpoint, self.placement, self.policy_kind,
            )
            if int(loaded.get("num_relay_tokens", -1)) != count:
                raise ValueError("Loaded relay count differs from checkpoint metadata")

    def generate(self, image_paths: list[Path], prompt: str,
                 max_new_tokens: int) -> tuple[str, int]:
        import torch
        from PIL import Image

        if not image_paths:
            raise ValueError("At least one image is required")
        images = []
        try:
            for path in image_paths:
                with Image.open(path) as source:
                    images.append(self.ops["_resize_to_pixel_cap"](
                        source.convert("RGB"), self.max_pixels,
                    ))
            inputs = self.ops["_content_inputs"](
                self.processor, images, prompt, self.device, self.max_pixels,
            )
            with torch.inference_mode():
                global_features = self.ops["encode_global_image"](self.model, inputs)
                if self.policy is None:
                    augmented, _ = self.ops["build_adapter_only_prefill"](
                        inputs, global_features,
                    )
                else:
                    builder_kwargs = {"with_grad": False}
                    if self.policy_kind == "image_question_cot_shared":
                        builder_kwargs["relay_visible_scope"] = self.relay_visible_scope
                    augmented, _ = self.builder(
                        self.model, self.processor.tokenizer, inputs,
                        global_features, self.policy, **builder_kwargs,
                    )
                    if self.policy_kind == "image_question_cot_shared":
                        augmented["relay_layer_mode"] = self.relay_layer_mode
                prefix_length = augmented["input_ids"].shape[1]
                generated = self.generator(
                    self.model, **augmented, do_sample=False, num_beams=1,
                    max_new_tokens=max_new_tokens, use_cache=True,
                )
            completion = generated[:, prefix_length:]
            raw = self.processor.batch_decode(
                completion, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            return raw, int(completion.shape[1])
        finally:
            for image in images:
                image.close()
