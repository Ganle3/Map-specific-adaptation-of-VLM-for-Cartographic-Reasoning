"""FRIEDA dataset paths and resumable prediction records for relay evaluations."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from PIL import Image
from checkpoint_eval.prompts import build_prompt
from checkpoint_eval.evaluators.frieda_rules import extract_final_answer


def build_frieda_prompt(question: str) -> str:
    return build_prompt("frieda", question)


def load_json_list(json_path: Path) -> list[dict[str, Any]]:
    """Load a JSON file whose top level must be a non-empty list."""
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file does not exist:\n{json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError(
            "The top level of the FRIEDA JSON must be a list, "
            f"but received {type(data).__name__}."
        )

    if not data:
        raise ValueError(f"The FRIEDA JSON is empty:\n{json_path}")

    for index, sample in enumerate(data):
        if not isinstance(sample, dict):
            raise TypeError(
                f"Sample {index} must be a dictionary, "
                f"but received {type(sample).__name__}."
            )

    return data


def validate_image(image_path: Path) -> None:
    """Verify that an image exists and can be opened by Pillow."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file does not exist:\n{image_path}")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image path is not a file:\n{image_path}")

    try:
        with Image.open(image_path) as image:
            image.verify()
    except Exception as error:
        raise RuntimeError(
            f"Image cannot be opened:\n{image_path}\n"
            f"Original error: {error}"
        ) from error


def resolve_frieda_images(
    sample: dict[str, Any],
    image_root: Path,
) -> list[Path]:
    """Resolve FRIEDA image_urls relative to FRIEDA_test/image/."""
    image_urls = sample.get("image_urls")

    if not isinstance(image_urls, list) or not image_urls:
        question_ref = sample.get("question_ref", "unknown")
        raise ValueError(
            f"Sample {question_ref} does not contain a valid image_urls list."
        )

    image_paths: list[Path] = []

    for relative_path in image_urls:
        normalized_relative_path = str(relative_path).replace("\\", "/")
        image_path = image_root / Path(normalized_relative_path)
        validate_image(image_path)
        image_paths.append(image_path.resolve())

    return image_paths


# ============================================================
# 4. Prompt and multimodal message construction
# ============================================================


def load_existing_predictions(output_json: Path) -> list[dict[str, Any]]:
    """Load an existing prediction list for resume mode."""
    if not output_json.exists():
        return []

    with output_json.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError(
            f"Existing prediction file must contain a list:\n{output_json}"
        )

    return [record for record in data if isinstance(record, dict)]


def save_predictions(
    predictions: list[dict[str, Any]],
    output_json: Path,
) -> None:
    """Atomically save predictions through a temporary file."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_json.with_suffix(output_json.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False, indent=2)

    temporary_path.replace(output_json)


def completed_question_refs(
    predictions: list[dict[str, Any]],
) -> set[str]:
    """Return IDs that already have a non-empty raw response."""
    completed: set[str] = set()

    for record in predictions:
        question_ref = record.get("question_ref")
        raw_response = record.get("raw_response")

        if question_ref is not None and str(raw_response or "").strip():
            completed.add(str(question_ref))

    return completed


def replace_or_append_prediction(
    predictions: list[dict[str, Any]],
    new_record: dict[str, Any],
) -> None:
    """Replace a record with the same question_ref or append it."""
    new_id = str(new_record["question_ref"])

    for index, record in enumerate(predictions):
        if str(record.get("question_ref", "")) == new_id:
            predictions[index] = new_record
            return

    predictions.append(new_record)


# ============================================================
# 9. Full FRIEDA inference
# ============================================================

def build_prediction_record(
    *,
    sample: dict[str, Any],
    sample_index: int,
    image_paths: list[Path],
    raw_response: str,
    model_name: str,
    adapter_path: Optional[Path],
    max_new_tokens: int,
    inference_seconds: float,
) -> dict[str, Any]:
    """Create one self-contained prediction record."""
    question_ref = str(
        sample.get("question_ref", f"frieda_{sample_index}")
    )

    return {
        "question_ref": question_ref,
        "sample_index": sample_index,
        "question_text": str(sample.get("question_text", "")).strip(),
        "expected_answer": str(sample.get("expected_answer", "")).strip(),
        "answer_type": str(sample.get("answer_type", "textual")).strip(),
        "spatial_relationship": str(
            sample.get("spatial_relationship", "")
        ).strip(),
        "map_count": str(sample.get("map_count", "")).strip(),
        "domain": str(sample.get("domain", "")).strip(),
        "ability_level": str(sample.get("ability_level", "")).strip(),
        "ability_rationale": str(sample.get("ability_rationale", "")).strip(),
        "image_urls": list(sample.get("image_urls", [])),
        "resolved_image_paths": [str(path) for path in image_paths],
        "base_model_name": model_name,
        "adapter_path": (
            str(Path(adapter_path).expanduser().resolve())
            if adapter_path is not None
            else None
        ),
        "model_variant": "adapted" if adapter_path is not None else "baseline",
        "max_new_tokens": max_new_tokens,
        "raw_response": raw_response,
        "final_answer": extract_final_answer(raw_response),
        "inference_seconds": round(inference_seconds, 3),
        "generated_at": datetime.now().astimezone().isoformat(),
    }
