"""Pinned prompts used for comparable checkpoint generations."""

from __future__ import annotations


def build_prompt(dataset: str, question: str, *, response_style: str = "legacy") -> str:
    if response_style not in {"legacy", "direct", "reasoning"}:
        raise ValueError(f"Unknown response_style: {response_style}")
    if response_style == "direct":
        instruction = "Answer directly without steps or explanation.\n\n"
    elif response_style == "reasoning":
        instruction = (
            "Show your reasoning before the final answer. Inspect the relevant map "
            "evidence and explain how it supports your conclusion. Start with "
            "'Reasoning:' and do not omit this section.\n\n"
        )
    else:
        instruction = ""
    if dataset == "frieda":
        if response_style != "legacy":
            return f"""This is a cartographic reasoning question from the FRIEDA dataset.

Use only the supplied map image or images. When multiple maps are supplied,
use all of them and identify the correspondence between their mapped features.

Question:
{question}

{instruction}At the end, provide the answer on a separate line using exactly this format:
Final answer: <answer>"""
        return f"""This is a cartographic reasoning question from the FRIEDA dataset.

Use only the supplied map image or images. Carefully inspect all relevant map
labels, legends, symbols, boundaries, directions, distances, scales, and
spatial relationships. When multiple maps are supplied, use all of them and
identify the correspondence between their mapped features.

Question:
{question}

Reason through the problem carefully. Analyze the map systematically and avoid repeating earlier observations.
Use no more than 15 reasoning steps.

At the end, provide the answer on a separate line using exactly this format:
Final answer: <answer>"""
    intro = (
        "This is a cartographic reasoning question from the MapWise dataset."
        if dataset == "mapwise" else "This is a cartographic reasoning question."
    )
    return f"""{intro}

Use only the supplied map image to answer the question. Carefully inspect the
map legend, labels, colors, boundaries, spatial relationships, and other
relevant visual information.

Question:
{question}

{instruction}Provide your answer on a separate line using exactly this format:
Final answer: <answer>"""
