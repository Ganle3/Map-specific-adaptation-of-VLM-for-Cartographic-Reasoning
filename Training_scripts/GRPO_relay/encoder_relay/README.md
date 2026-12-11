# Encoder relay (Qwen3-VL)

This scheme shares two 1152-dimensional relay tokens between the exact question
tokens and image patches inside the 27-block visual encoder. Blocks 4, 8, 12,
16, 20, and 24 first let relay read the same fixed projected question vectors,
then run `[updated relay, image]` with the same pretrained block. Text output
rows from the first pass are discarded, so there is no text-side layer-by-layer
encoding. Other blocks follow the original visual path. The relay has neutral
visual RoPE; question tokens use `(0, token_index)` axial positions. Visual
patch positions are untouched.

The 4096-to-1152 projector is orthogonally initialized. Original Qwen question
embeddings enter the decoder unchanged; there is no transpose write-back.
Relay tokens are removed before the visual merger and never enter the language
decoder. All existing ViT, merger/DeepStack, and language LoRA parameters are
trained jointly. The decoder's original causal attention still lets question
positions read preceding image positions during prefill.

`train.py` is the normal GRPO entry point, with `--adapter` pointing at an
existing all-component PEFT adapter. It uses separate initial learning rates:
relay `2e-3`, projector `1e-4`, adapter `5e-6`. `smoke_gradient.py` loads one
real sample and checks nonzero gradients, actual parameter updates, unchanged
decoder question input, image dependence on question tokens, and a two-token
decoder cache generation.

The implementation currently accepts exactly one still image and one prompt
per GRPO example. It deliberately errors on video or multi-image input. No
Euler submission is included here.
