"""Shared checkpoint generation primitives; no dataset loop or CLI."""
from __future__ import annotations

import copy
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from checkpoint_eval.loaders.image_utils import resize_to_max_pixels
try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None

MODEL_NAME = "Qwen/Qwen3-VL-8B-Thinking"
MAX_NEW_TOKENS: Optional[int] = None
DO_SAMPLE = False
THINKING_MODE = "auto"
SUPPORTED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
SUPPORTED_COUNTRIES = {"china", "india", "usa", "mapverse"}


def make_qa_id(sample: dict[str, Any], index: int) -> str:
    country = str(sample.get("country", "unknown")).strip().lower()
    map_no = str(sample.get("map_no", "unknown")).strip()
    template_no = int(sample.get("template_no", -1))
    return f"mapwise_{country}_{map_no}_t{template_no}_idx{index:04d}"


def load_json_list(json_path: Path) -> list[dict[str, Any]]:
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file does not exist:\n{json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError(
            "The top level of the MapWise JSON must be a list, "
            f"but received {type(data).__name__}."
        )
    if not data:
        raise ValueError(f"The MapWise JSON is empty:\n{json_path}")

    required_fields = (
        "country", "map_no", "question", "ground_truth", "ground_truth_type"
    )

    for index, sample in enumerate(data):
        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index} must be a dictionary, "
                f"but received {type(sample).__name__}."
            )
        if "correct_answer" in sample and "ground_truth" not in sample:
            sample["ground_truth"] = sample["correct_answer"]
            sample["ground_truth_type"] = sample.get("answer_type", "")
            sample["country"] = sample.get("country", "mapverse")
            sample["map_no"] = sample.get("image_name", str(sample.get("sample_id", index)))
            sample["template_no"] = int(sample.get("sample_id", index))
            sample["source_index"] = int(sample.get("source_row", index))
            sample["qa_id"] = str(sample.get("qa_id", f"mapverse_{sample.get('sample_id', index)}"))
        missing = [field for field in required_fields if field not in sample]
        if missing:
            raise KeyError(f"Sample {index} is missing required fields: {missing}")

        country = str(sample.get("country", "")).strip().lower()
        if country not in SUPPORTED_COUNTRIES:
            raise ValueError(
                f"Sample {index} has unsupported country={country!r}. "
                f"Expected one of {sorted(SUPPORTED_COUNTRIES)}."
            )

        if not str(sample.get("qa_id", "")).strip():
            sample["qa_id"] = make_qa_id(sample, index)

    return data


def validate_image(image_path: Path) -> None:
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist:\n{image_path}")
    try:
        with Image.open(image_path) as image:
            image.verify()
    except Exception as error:
        raise RuntimeError(
            f"Image cannot be opened:\n{image_path}\nOriginal error: {error}"
        ) from error


def resolve_mapwise_image(sample: dict[str, Any], image_root: Path) -> Path:
    if sample.get("image_name"):
        direct = image_root / str(sample["image_name"])
        if direct.is_file():
            validate_image(direct)
            return direct.resolve()
    country = str(sample.get("country", "")).strip().lower()
    map_no = str(sample.get("map_no", "")).strip()
    qa_id = str(sample.get("qa_id", "unknown"))

    if country not in SUPPORTED_COUNTRIES:
        raise ValueError(f"Unsupported country={country!r} for qa_id={qa_id}.")
    if not map_no:
        raise ValueError(f"Sample {qa_id} has an empty map_no.")

    country_image_root = image_root / country / "images" / "with_annotations"
    if not country_image_root.exists():
        raise FileNotFoundError(
            f"Country image directory does not exist:\n{country_image_root}"
        )

    raw_path = Path(map_no)
    if raw_path.suffix:
        direct_path = country_image_root / raw_path
        if direct_path.exists():
            validate_image(direct_path)
            return direct_path.resolve()

    for suffix in SUPPORTED_IMAGE_SUFFIXES:
        candidate = country_image_root / f"{map_no}{suffix}"
        if candidate.exists():
            validate_image(candidate)
            return candidate.resolve()

    target_stem = raw_path.stem.casefold()
    matches = [
        path for path in country_image_root.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES
        and path.stem.casefold() == target_stem
    ]

    if len(matches) == 1:
        validate_image(matches[0])
        return matches[0].resolve()
    if len(matches) > 1:
        formatted = "\n".join(str(path) for path in matches)
        raise RuntimeError(
            f"Multiple images match country={country!r}, map_no={map_no!r}, "
            f"qa_id={qa_id}:\n{formatted}"
        )

    tried = "\n".join(
        str(country_image_root / f"{map_no}{suffix}")
        for suffix in SUPPORTED_IMAGE_SUFFIXES
    )
    raise FileNotFoundError(
        f"No image found for sample {qa_id}, country={country!r}, "
        f"map_no={map_no!r}.\nTried:\n{tried}"
    )


# ============================================================
# 4. Prompt
# ============================================================

def build_mapwise_prompt(question: str) -> str:
    """Use exactly the same prompt as formal GRPO training."""
    return f"""
This is a cartographic reasoning question from the MapWise dataset.

Use only the supplied map image to answer the question. Carefully inspect the
map legend, labels, colors, boundaries, spatial relationships, and other
relevant visual information.

Question:
{question}

Provide your answer on a separate line using exactly this format:
Final answer: <answer>
""".strip()


def build_messages(image: Image.Image, prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


# ============================================================
# 5. Final-answer extraction and generation status
# ============================================================

def extract_final_answer(raw_response: Any) -> str:
    if raw_response is None:
        return ""
    text = str(raw_response).strip()
    if not text:
        return ""

    matches = list(re.finditer(r"final\s+answer\s*:\s*", text, flags=re.IGNORECASE))
    if matches:
        answer = text[matches[-1].end():].strip()
    elif "</think>" in text.lower():
        marker_index = text.lower().rfind("</think>")
        answer = text[marker_index + len("</think>"):].strip()
    else:
        answer = text

    answer = re.split(
        r"(?:<\|im_end\|>|<\|endoftext\|>|</s>)",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    return answer


def classify_generation_status(
    raw_response: str,
    final_answer: str,
    generated_tokens: int,
    max_new_tokens: Optional[int],
) -> str:
    if not raw_response.strip():
        return "empty"

    has_marker = bool(re.search(r"final\s+answer\s*:", raw_response, flags=re.IGNORECASE))
    reached_limit = max_new_tokens is not None and generated_tokens >= max_new_tokens

    if has_marker and final_answer.strip():
        return "complete"
    if reached_limit:
        return "truncated"
    if final_answer.strip():
        return "fallback_extracted"
    return "not_extractable"


# ============================================================
# 6. Base model + adapter loading
# ============================================================

def print_gpu_information() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch did not detect a CUDA GPU.\n"
            f"torch version: {torch.__version__}\n"
            f"torch CUDA build: {torch.version.cuda}"
        )
    properties = torch.cuda.get_device_properties(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"GPU VRAM: {properties.total_memory / 1024**3:.2f} GB", flush=True)


def normalize_adapter_path(adapter_path: Optional[Path]) -> Optional[Path]:
    if adapter_path is None:
        return None

    path = Path(adapter_path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter checkpoint directory not found:\n{path}")

    adapter_config = path / "adapter_config.json"
    if not adapter_config.is_file():
        raise FileNotFoundError(
            "The supplied --adapter-path does not look like a PEFT/LoRA checkpoint.\n"
            f"Missing: {adapter_config}"
        )
    return path


def load_model_and_processor(
    model_name: str = MODEL_NAME,
    adapter_path: Optional[Path] = None,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    load_in_4bit: bool = True,
):
    """Load a VLM in 4-bit NF4 or native BF16 precision."""
    adapter_path = normalize_adapter_path(adapter_path)

    print("\nLoading VLM...", flush=True)
    print(f"Base model: {model_name}", flush=True)
    print(f"Adapter:    {adapter_path if adapter_path else 'None (baseline)'}", flush=True)
    print(f"Precision:  {'4-bit NF4' if load_in_4bit else 'BF16'}", flush=True)
    print_gpu_information()

    processor = AutoProcessor.from_pretrained(model_name)
    if hasattr(processor, "image_processor"):
        if min_pixels is not None:
            processor.image_processor.min_pixels = min_pixels
        if max_pixels is not None:
            processor.image_processor.max_pixels = max_pixels
        print(
            "Image processor pixel limits: "
            f"min_pixels={getattr(processor.image_processor, 'min_pixels', None)}, "
            f"max_pixels={getattr(processor.image_processor, 'max_pixels', None)}",
            flush=True,
        )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    normalized_model_name = model_name.casefold()
    model_class = (
        AutoModelForMultimodalLM
        if any(family in normalized_model_name for family in ("gemma-3n", "gemma-4"))
        and AutoModelForMultimodalLM is not None
        else AutoModelForImageTextToText
    )
    model = model_class.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )

    model.eval()
    model_type = getattr(getattr(model, "config", None), "model_type", "unknown")
    print(f"Detected model type: {model_type}", flush=True)
    print("Model and processor loaded successfully.", flush=True)
    return model, processor, adapter_path


# ============================================================
# 7. Single-sample inference
# ============================================================

def move_inputs_to_model_device(inputs: dict[str, Any], model) -> dict[str, Any]:
    model_device = next(model.parameters()).device
    if hasattr(inputs, "to"):
        try:
            return inputs.to(model_device)
        except Exception:
            pass
    return {
        key: value.to(model_device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def prepare_multimodal_inputs(
    processor,
    image: Image.Image,
    prompt: str,
    *,
    thinking_mode: str = THINKING_MODE,
):
    thinking_mode = str(thinking_mode).casefold().strip()
    if thinking_mode not in {"auto", "on", "off"}:
        raise ValueError(
            f"thinking_mode must be one of auto/on/off, got {thinking_mode!r}."
        )

    messages = build_messages(image=image, prompt=prompt)
    template_kwargs = {}
    if thinking_mode != "auto":
        template_kwargs["enable_thinking"] = thinking_mode == "on"

    try:
        return processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )
    except Exception as primary_error:
        placeholder_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            rendered_text = processor.apply_chat_template(
                placeholder_messages,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            try:
                return processor(
                    images=image,
                    text=rendered_text,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
            except TypeError:
                return processor(
                    images=image,
                    text=rendered_text,
                    return_tensors="pt",
                )
        except Exception as fallback_error:
            raise RuntimeError(
                "The model processor could not prepare the multimodal input "
                "with either the standard or fallback chat-template path.\n"
                f"thinking_mode={thinking_mode!r}\n"
                f"Primary error: {type(primary_error).__name__}: {primary_error}\n"
                f"Fallback error: {type(fallback_error).__name__}: {fallback_error}"
            ) from fallback_error


def prepare_multimodal_inputs_multi(
    processor,
    images: list[Image.Image],
    prompt: str,
    *,
    thinking_mode: str = THINKING_MODE,
):
    """Prepare one prompt with multiple images, preserving image order."""
    if not images:
        raise ValueError("At least one image is required.")
    messages = [{
        "role": "user",
        "content": [
            *({"type": "image", "image": image} for image in images),
            {"type": "text", "text": prompt},
        ],
    }]
    template_kwargs = {}
    mode = str(thinking_mode).casefold().strip()
    if mode not in {"auto", "on", "off"}:
        raise ValueError(f"Invalid thinking_mode: {thinking_mode!r}")
    if mode != "auto":
        template_kwargs["enable_thinking"] = mode == "on"
    try:
        return processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", **template_kwargs,
        )
    except Exception as primary_error:
        placeholders = [{
            "role": "user",
            "content": [
                *({"type": "image"} for _ in images),
                {"type": "text", "text": prompt},
            ],
        }]
        try:
            rendered = processor.apply_chat_template(
                placeholders, tokenize=False, add_generation_prompt=True,
                **template_kwargs,
            )
            try:
                return processor(images=images, text=rendered,
                                 add_special_tokens=False, return_tensors="pt")
            except TypeError:
                return processor(images=images, text=rendered,
                                 return_tensors="pt")
        except Exception as fallback_error:
            raise RuntimeError(
                "Could not prepare multi-image input. "
                f"Primary: {primary_error}; fallback: {fallback_error}"
            ) from fallback_error


def generate_response(
    model,
    processor,
    image_path: Path,
    prompt: str,
    *,
    max_new_tokens: Optional[int] = MAX_NEW_TOKENS,
    do_sample: bool = DO_SAMPLE,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    seed: Optional[int] = None,
    thinking_mode: str = THINKING_MODE,
    max_pixels: Optional[int] = None,
) -> tuple[str, int]:
    """Generate one response.

    Stochastic arguments are optional so the established deterministic
    inference entry point retains its exact previous behaviour.  Rollout
    evaluations can pass them to use this shared multimodal preparation and
    decoding path instead of maintaining a second implementation.
    """
    if do_sample and temperature is not None and temperature <= 0:
        raise ValueError("temperature must be positive when sampling.")
    with Image.open(image_path) as source_image:
        image = resize_to_max_pixels(source_image.convert("RGB"), max_pixels)
        inputs = prepare_multimodal_inputs(
            processor=processor,
            image=image,
            prompt=prompt,
            thinking_mode=thinking_mode,
        )

    inputs = move_inputs_to_model_device(inputs, model)
    if "input_ids" not in inputs:
        raise KeyError(
            "Prepared model inputs do not contain input_ids. "
            f"Available keys: {list(inputs.keys())}"
        )

    input_length = inputs["input_ids"].shape[1]
    generation_kwargs = {
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        if temperature is not None:
            generation_kwargs["temperature"] = temperature
        if top_p is not None:
            generation_kwargs["top_p"] = top_p
        if top_k is not None:
            generation_kwargs["top_k"] = top_k
    if max_new_tokens is not None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive when supplied.")
        generation_kwargs["max_new_tokens"] = max_new_tokens
    else:
        # Transformers can otherwise fall back to GenerationConfig.max_length
        # (often a small/default cap).  Remove that implicit cap as well.
        generation_config = copy.deepcopy(getattr(model, "generation_config", None))
        if generation_config is not None:
            generation_config.max_length = None
            generation_kwargs["generation_config"] = generation_config

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    generated_token_ids = generated_ids[:, input_length:]
    generated_tokens = int(generated_token_ids.shape[1])
    output_text = processor.batch_decode(
        generated_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    del inputs, generated_ids, generated_token_ids
    return output_text.strip(), generated_tokens


# ============================================================
# 8. Output naming and checkpoint-safe resume
# ============================================================


def adapter_identity(adapter_path: Optional[Path]) -> str:
    return "" if adapter_path is None else str(Path(adapter_path).resolve())



def build_prediction_record(
    *,
    sample: dict[str, Any],
    sample_index: int,
    image_path: Path,
    raw_response: str,
    generated_tokens: int,
    model_name: str,
    adapter_path: Optional[Path],
    thinking_mode: str,
    max_new_tokens: Optional[int],
    inference_seconds: float,
) -> dict[str, Any]:
    qa_id = str(sample.get("qa_id", make_qa_id(sample, sample_index)))
    final_answer = extract_final_answer(raw_response)
    generation_status = classify_generation_status(
        raw_response=raw_response,
        final_answer=final_answer,
        generated_tokens=generated_tokens,
        max_new_tokens=max_new_tokens,
    )

    adapter_str = adapter_identity(adapter_path)
    return {
        "qa_id": qa_id,
        "sample_index": sample_index,
        "country": str(sample.get("country", "")).strip().lower(),
        "map_type": str(sample.get("map_type", "")).strip(),
        "map_no": str(sample.get("map_no", "")).strip(),
        "template_no": int(sample.get("template_no", -1)),
        "question": str(sample.get("question", "")).strip(),
        "ground_truth": str(sample.get("ground_truth", "")).strip(),
        "ground_truth_type": str(sample.get("ground_truth_type", "")).strip(),
        "c_or_d": str(sample.get("c_or_d", "")).strip(),
        "relative_region": str(sample.get("relative_region", "")).strip(),
        "source_index": sample.get("source_index"),
        "data_group_id": str(sample.get("data_group_id", "")).strip(),
        "legend_style": str(
            sample.get("legend_style", sample.get("c_or_d", ""))
        ).strip(),
        "reasoning_eligible": sample.get("reasoning_eligible"),
        "ability_level": str(sample.get("ability_level", "")).strip(),
        "corrected_template_no": sample.get("corrected_template_no"),
        "map_family": str(sample.get("map_family", "")).strip(),
        "split": str(sample.get("split", "")).strip(),
        "resolved_image_path": str(image_path),
        "model_name": model_name,
        "adapter_path": adapter_str,
        "adapter_name": Path(adapter_str).name if adapter_str else "baseline",
        "thinking_mode": thinking_mode,
        "max_new_tokens": max_new_tokens,
        "generated_tokens": generated_tokens,
        "generation_status": generation_status,
        "raw_response": raw_response,
        "final_answer": final_answer,
        "inference_seconds": round(inference_seconds, 3),
        "generated_at": datetime.now().astimezone().isoformat(),
    }
