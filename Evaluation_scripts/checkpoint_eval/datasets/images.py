"""Resolve dataset image references; never infer scoring from image paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")


def image_paths(dataset: str, sample: Mapping[str, Any], root: Path) -> list[Path]:
    if dataset == "mapwise":
        country = str(sample["country"]).strip().lower()
        map_no = str(sample["map_no"]).strip()
        variant = str(sample.get("map_type") or "with_annotations")
        base = root / country / "images" / variant / map_no
        candidates = [base] if base.suffix else [base.with_suffix(ext) for ext in SUFFIXES]
    elif dataset == "mapverse":
        candidates = [root / str(sample["image_name"])]
    elif dataset == "frieda":
        candidates = [root / str(name).replace("\\", "/") for name in sample["image_urls"]]
        if not candidates:
            raise ValueError(f"FRIEDA sample {sample['sample_id']} has no images")
    elif dataset == "visqam":
        candidates = [root / str(sample["image_file_name"])]
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    paths = []
    for path in candidates:
        if path.is_file():
            paths.append(path.resolve())
        elif dataset != "mapwise":
            raise FileNotFoundError(path)
    if not paths:
        raise FileNotFoundError(f"No image found for sample {sample['sample_id']}; tried {candidates}")
    return paths
