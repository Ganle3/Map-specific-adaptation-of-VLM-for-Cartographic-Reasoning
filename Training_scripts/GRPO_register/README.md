# Qwen3-VL ViT register-token ablation

This is the minimal adaptation of Darcet et al., *Vision Transformers Need
Registers* (ICLR 2024) to Qwen3-VL. Four learned 1152-dimensional register
tokens are appended **after patch embedding**. The existing visual blocks
process `[image patches, registers]` jointly. Only patch rows are sent to
DeepStack mergers and the final visual merger; register rows are discarded.
The native image positions are unchanged. Registers have neutral (identity)
visual RoPE rather than an invented map location. No text projector, text
encoder, question-conditioning, or decoder relay is introduced.

The shared GRPO training/evaluation engine is reused. The register bank and
the loaded VLM LoRA adapter (ViT, mergers, language model) train together.
This is an **adaptation experiment**, not a literal reproduction of the paper's
from-scratch ViT pretraining. The `--num-relay-tokens` shared-engine argument
means *number of registers* here; the entry points default it to four.

Entry points:

- `train.py`: shared GRPO engine with `vision_register` policy kind.
- `evaluate.py`: shared answer-type-aware evaluator; step 0 is the unchanged
  input adapter, later steps load register plus LoRA checkpoints.
- `smoke_gradient.py`: real-image, one-token nonzero-advantage gradient test.

Only a single still image per question is supported. The test uses an
artificial positive advantage to check differentiability; it does not verify
that a real GRPO rollout batch will contain reward variance.

Reference: https://proceedings.iclr.cc/paper_files/paper/2024/file/0b408293619f725fd30162af057e531a-Paper-Conference.pdf
