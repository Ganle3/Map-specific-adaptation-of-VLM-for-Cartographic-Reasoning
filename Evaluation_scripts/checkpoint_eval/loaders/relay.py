"""Qwen3-VL checkpoint backend for adapter-only and learnable-token policies.

The relay model operations remain in Training_scripts/GRPO_relay because they
define the trained architecture. This module only adapts them to the common
checkpoint inference interface; it never scores predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _relay_modules():
    vlm_root = Path(__file__).resolve().parents[3]
    training_root = vlm_root / "Training_scripts"
    relay_root = vlm_root / "Training_scripts" / "GRPO_relay"
    for path in (training_root, relay_root, vlm_root / "SparseVLM_eliminateCONTEXT"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from evaluate_core import checkpoint_adapter_path, load_policy
    from continuous_cache_qwen3vl import _content_inputs, _resize_to_pixel_cap
    from rolling_sparse_qwen3vl import _matches_adapter_base, load_model
    from relay_module import RelayModule
    from utils import build_adapter_only_prefill, decoder_hidden_size, encode_global_image, generate_from_relays
    from only_visual_relay.layout import build_prefill as visual_prefill
    from Image_question_shared_relay.layout import build_prefill as shared_prefill
    from Image_question_CoT_shared_relay.layout import build_prefill as cot_prefill
    from Image_question_CoT_shared_relay.dynamic_decode import generate_with_cot_relay
    from encoder_relay.policy import EncoderRelay
    from encoder_relay.layout import build_prefill as encoder_prefill
    from GRPO_register.policy import VisionRegisters
    from GRPO_register.layout import build_prefill as register_prefill
    from utils import qwen_lm
    return locals()


def selected_relay_rows(components: str, count: int) -> slice | None:
    """Select a contiguous half of the trained eight-token Relay3 bank."""
    if components == "adapter_relay_first4":
        if count != 8:
            raise ValueError("First-four ablation requires exactly eight trained relay tokens")
        return slice(0, 4)
    if components == "adapter_relay_last4":
        if count != 8:
            raise ValueError("Last-four ablation requires exactly eight trained relay tokens")
        return slice(4, 8)
    return None


class Backend:
    def __init__(self, model_name: str, checkpoint: Path | None, *,
                 load_in_4bit: bool, thinking_mode: str, max_pixels: int | None = None,
                 checkpoint_components: str = "full"):
        import torch

        if checkpoint is None:
            raise ValueError("Relay backend requires a .pt checkpoint")
        if thinking_mode != "auto":
            raise ValueError("Relay backend uses the trained prompt protocol; thinking_mode must be auto")
        supported_components = {
            "full", "relay_only", "adapter_only",
            "adapter_relay_first4", "adapter_relay_last4",
        }
        if checkpoint_components not in supported_components:
            raise ValueError(f"checkpoint_components must be one of {sorted(supported_components)}")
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
            "encoder_relay": ("vision_encoder", "encoder_prefill", "generate_from_relays"),
            "vision_register": ("vision_encoder", "register_prefill", "generate_from_relays"),
        }
        if self.policy_kind not in placements:
            raise ValueError(f"Unsupported relay policy_kind: {self.policy_kind!r}")
        if checkpoint_components == "relay_only" and self.policy_kind == "adapter_only":
            raise ValueError("adapter_only checkpoint has no relay policy to load")
        if checkpoint_components in {"adapter_relay_first4", "adapter_relay_last4"} and (
            self.policy_kind != "image_question_cot_shared"
        ):
            raise ValueError("First/last-four ablations require a decoder Relay3 checkpoint")
        selected_rows = selected_relay_rows(
            checkpoint_components, int(state.get("num_relay_tokens", 0))
        )
        self.checkpoint_components = checkpoint_components
        self.placement, builder, generator = placements[self.policy_kind]
        if state.get("placement") != self.placement:
            raise ValueError("Relay checkpoint placement does not match policy_kind")
        self.builder = self.ops[builder] if builder else None
        self.generator = self.ops["generate_from_relays" if checkpoint_components == "adapter_only" else generator]
        self.relay_visible_scope = str(state.get("relay_visible_scope", "image_question"))
        self.relay_layer_mode = str(state.get("relay_layer_mode", "continuous"))
        trained_max_pixels = int(state.get("max_pixels", 1_000_000))
        self.max_pixels = trained_max_pixels if max_pixels is None else max_pixels
        if self.max_pixels < 1 or self.max_pixels > trained_max_pixels:
            raise ValueError(
                f"Evaluation max_pixels must be in 1..{trained_max_pixels} "
                "(the checkpoint's training cap)"
            )
        if checkpoint_components == "relay_only":
            adapter_config = checkpoint.with_suffix("") / "adapter_config.json"
            if not adapter_config.is_file():
                raise FileNotFoundError(
                    f"Relay-only evaluation still needs base-model metadata: {adapter_config}"
                )
            expected_base = json.loads(adapter_config.read_text(encoding="utf-8")).get(
                "base_model_name_or_path"
            )
            if not expected_base or not model_name or not self.ops["_matches_adapter_base"](
                model_name, expected_base
            ):
                raise ValueError(
                    f"Relay checkpoint expects base {expected_base!r}, but --model is {model_name!r}"
                )
            adapter_path = None
        else:
            adapter_path = self.ops["checkpoint_adapter_path"](checkpoint)
        self.model, self.processor = self.ops["load_model"](
            model_name or None, adapter_path, load_in_4bit=load_in_4bit,
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.device = self.model.get_input_embeddings().weight.device
        self.policy = None
        if self.policy_kind != "adapter_only" and checkpoint_components != "adapter_only":
            count = int(state.get("num_relay_tokens", 0))
            if count < 1:
                raise ValueError("Relay checkpoint has invalid num_relay_tokens")
            if self.policy_kind in {"encoder_relay", "vision_register"}:
                vision_width = int(self.ops["qwen_lm"](self.model).model.visual.config.hidden_size)
                if self.policy_kind == "encoder_relay":
                    self.policy = self.ops["EncoderRelay"](
                        self.ops["decoder_hidden_size"](self.model), vision_width,
                        num_relays=count,
                    )
                else:
                    self.policy = self.ops["VisionRegisters"](
                        vision_width, num_registers=count,
                    )
            else:
                self.policy = self.ops["RelayModule"](
                    self.ops["decoder_hidden_size"](self.model), num_relays=count,
                )
            self.policy = self.policy.to(self.device).eval()
            loaded = self.ops["load_policy"](
                self.policy, checkpoint, self.placement, self.policy_kind,
            )
            if int(loaded.get("num_relay_tokens", -1)) != count:
                raise ValueError("Loaded relay count differs from checkpoint metadata")
            if selected_rows is not None:
                selected = self.policy.prototypes[selected_rows]
                # Slice *after* validating and loading the complete trained bank.
                # Keep the original order of the chosen four learned embeddings.
                self.policy.prototypes = torch.nn.Parameter(selected.detach().clone(), requires_grad=False)
                self.policy.num_prototypes = 4

    def generate(self, image_paths: list[Path], prompt: str,
                 max_new_tokens: int, *, question: str | None = None) -> tuple[str, int]:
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
                if self.policy_kind in {"encoder_relay", "vision_register"}:
                    if not question:
                        raise ValueError("Vision-token policies require the original question text")
                    augmented, _ = self.builder(
                        self.model, self.processor.tokenizer, inputs,
                        self.policy, question, with_grad=False,
                    )
                elif self.policy is None:
                    global_features = self.ops["encode_global_image"](self.model, inputs)
                    augmented, _ = self.ops["build_adapter_only_prefill"](
                        inputs, global_features,
                    )
                else:
                    global_features = self.ops["encode_global_image"](self.model, inputs)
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
