#!/usr/bin/env python3
"""Shared GRPO training core for native Qwen3-VL relay embeddings."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
VLM_ROOT = THIS_DIR.parents[1]
THESIS_ROOT = VLM_ROOT.parent
for path in (THIS_DIR.parent, VLM_ROOT / "SparseVLM_eliminateCONTEXT"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from continuous_cache_qwen3vl import _content_inputs, _resize_to_pixel_cap
from data import build_cartographic_prompt, evaluate_answer, load_mapverse_questions
from rolling_sparse_qwen3vl import load_model

from utils import (build_adapter_only_prefill, clipped_language_grpo_loss,
                   completion_log_probs, decoder_hidden_size,
                   encode_global_image, encode_global_image_with_grad,
                   generate_from_relays, group_advantages,
                   off_policy_sequence_keep, qwen_lm)
from relay_module import RelayModule
from distributed_utils import gather_objects, initialize, sum_gradients, sum_int
from only_visual_relay.layout import build_prefill as build_only_visual_prefill
from Image_question_shared_relay.layout import build_prefill as build_shared_prefill
from Image_question_CoT_shared_relay.layout import build_prefill as build_cot_prefill
from Image_question_CoT_shared_relay.layout import RELAY_VISIBLE_SCOPES
from Image_question_CoT_shared_relay.dynamic_decode import (
    RELAY_LAYER_MODES, cot_relay_completion_log_probs, generate_with_cot_relay,
)
from encoder_relay.policy import EncoderRelay
from encoder_relay.layout import build_prefill as build_encoder_prefill
from GRPO_register.policy import VisionRegisters
from GRPO_register.layout import build_prefill as build_register_prefill


_RECOMPUTE_INPUT_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw")


def _build_scheme_prefill(model, tokenizer, source_inputs, global_features,
                          policy, policy_kind: str, *, with_grad: bool,
                          relay_layer_mode: str = "continuous",
                          relay_visible_scope: str = "image_question",
                          question_text: str | None = None):
    if policy_kind in {"encoder_relay", "vision_register"}:
        if isinstance(global_features, dict) and global_features.get("policy_kind") == policy_kind:
            return global_features, None
        if policy_kind == "encoder_relay" and question_text is None:
            raise ValueError("encoder_relay requires the exact question text")
        builder = (build_encoder_prefill if policy_kind == "encoder_relay"
                   else build_register_prefill)
        return builder(model, tokenizer, source_inputs, policy,
                       question_text, with_grad=with_grad)
    if policy_kind == "adapter_only":
        return build_adapter_only_prefill(source_inputs, global_features)
    builders = {
        "only_visual": build_only_visual_prefill,
        "image_question_shared": build_shared_prefill,
        "image_question_cot_shared": build_cot_prefill,
    }
    builder_kwargs = {"with_grad": with_grad}
    if policy_kind == "image_question_cot_shared":
        builder_kwargs["relay_visible_scope"] = relay_visible_scope
    augmented, attention = builders[policy_kind](
        model, tokenizer, source_inputs, global_features, policy, **builder_kwargs,
    )
    if policy_kind == "image_question_cot_shared":
        augmented["relay_layer_mode"] = relay_layer_mode
    return augmented, attention


def _generate_scheme(model, augmented: dict, **kwargs):
    if augmented["policy_kind"] == "image_question_cot_shared":
        return generate_with_cot_relay(model, **augmented, **kwargs)
    return generate_from_relays(model, **augmented, **kwargs)


def _current_log_probs(model, augmented: dict, completion_ids: torch.Tensor):
    if augmented["policy_kind"] == "image_question_cot_shared":
        return cot_relay_completion_log_probs(model, augmented, completion_ids)
    return completion_log_probs(model, augmented, completion_ids)


def _cache_recompute_inputs(source_inputs: dict, *, include_pixels: bool = False) -> dict:
    """Keep only the small frozen prompt tensors needed by policy recomputation.

    In particular, do not retain ``pixel_values`` for every question in an
    optimizer batch after its ViT features and rollouts have been produced.
    """
    missing = [key for key in _RECOMPUTE_INPUT_KEYS if key not in source_inputs]
    if missing:
        raise KeyError(f"Processor inputs are missing recomputation keys: {missing}")
    keys = _RECOMPUTE_INPUT_KEYS + (("pixel_values",) if include_pixels else ())
    return {
        key: source_inputs[key].detach().to("cpu", copy=True)
        for key in keys
    }


def _move_recompute_inputs(cached_inputs: dict, device) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in cached_inputs.items()}


def _move_visual_features(features, device):
    """Move the detached ViT/merger cache without changing its nested shape."""
    def move_group(value):
        tensors = (value,) if isinstance(value, torch.Tensor) else tuple(value)
        return tuple(tensor.detach().to(device, non_blocking=True) for tensor in tensors)

    return type(features)(
        pooler_output=move_group(features.pooler_output),
        deepstack_features=[move_group(level) for level in features.deepstack_features],
    )


def _eos_ids(tokenizer) -> set[int]:
    value = tokenizer.eos_token_id
    return set(map(int, value)) if isinstance(value, (list, tuple, set)) else {int(value)}


def generate_rollout(model, processor, policy, item, source_inputs, global_features,
                     max_new_tokens: int, rollout_id: int, policy_kind: str,
                     relay_layer_mode: str = "continuous",
                     relay_visible_scope: str = "image_question",
                     correctness_reward_mode: str = "binary") -> dict:
    """Sample language tokens; no gradient is retained during generation."""
    augmented, attention = _build_scheme_prefill(
        model, processor.tokenizer, source_inputs, global_features, policy,
        policy_kind, with_grad=False, relay_layer_mode=relay_layer_mode,
        relay_visible_scope=relay_visible_scope, question_text=item.question,
    )
    prefix_length = augmented["input_ids"].shape[1]
    with torch.no_grad():
        output = _generate_scheme(
            model, augmented,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
    completion = output.sequences[0, prefix_length:].detach()
    if completion.numel() != len(output.scores):
        raise RuntimeError("Generation scores do not align with sampled completion tokens")
    old_logps = torch.stack([
        torch.log_softmax(score[0].float(), dim=-1)[token]
        for score, token in zip(output.scores, completion)
    ]).detach().cpu()
    response = processor.tokenizer.decode(completion, skip_special_tokens=True)
    terminated = bool(completion.numel() and int(completion[-1]) in _eos_ids(processor.tokenizer))
    # Match mask_truncated_completions=True from the established GRPO runs.
    completion_mask = torch.ones(completion.numel(), dtype=torch.float32) if terminated else torch.zeros(
        completion.numel(), dtype=torch.float32
    )
    evaluation = evaluate_answer(
        response, item, correctness_reward_mode=correctness_reward_mode
    )
    result = {
        "rollout_id": rollout_id,
        "completion_ids": completion.cpu(),
        "old_logps": old_logps,
        "completion_mask": completion_mask,
        "response": response,
        "reward": float(evaluation["reward"]),
        "evaluation": evaluation,
        "terminated": terminated,
        "truncated": not terminated,
    }
    if attention is not None:
        weights = attention.detach().float().cpu()
        result.update({
            "prototype_attention_entropy": float(
                -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum(dim=-1).mean()
            ),
            "prototype_attention_max": float(weights.max(dim=-1).values.mean()),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", required=True,
                        choices=("none", "after_vision_end", "shared_dual_placement",
                                 "dynamic_cot_relay", "vision_encoder"))
    parser.add_argument("--policy-kind",
                        choices=("adapter_only", "only_visual", "image_question_shared",
                                 "image_question_cot_shared", "encoder_relay",
                                 "vision_register"),
                        required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--correctness-reward-mode",
        choices=("binary", "continuous"),
        default="binary",
        help=("binary preserves strict exact-match ablations; continuous uses "
              "answer-type-specific partial correctness for MapWise and MapVerse."),
    )
    parser.add_argument("--mapverse-root", type=Path, required=True)
    parser.add_argument("--mapwise-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-from-checkpoint", type=Path,
        help=("Resume policy, AdamW, scheduler and global counters from a native "
              "relay checkpoint .pt. Load --adapter from the checkpoint's sibling "
              "PEFT directory."),
    )
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int,
                        help="Optimizer-update budget. Overrides --epochs when set.")
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--questions-per-update", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--max-pixels", type=int, default=1_000_000)
    parser.add_argument("--num-relay-tokens", type=int, default=2)
    parser.add_argument("--relay-layer-mode", choices=RELAY_LAYER_MODES,
                        default="continuous",
                        help="Relay state transfer across four decoder layer segments.")
    parser.add_argument("--relay-visible-scope", choices=RELAY_VISIBLE_SCOPES,
                        default="image_question",
                        help="Prompt K/V visible to dynamic CoT relays; x_t remains unrestricted.")
    parser.add_argument("--relay-init", choices=("normal_0.02", "xavier_normal"),
                        default="normal_0.02",
                        help="Initialization used only for a newly created relay bank.")
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--projector-learning-rate", type=float, default=1e-4,
                        help="Encoder-relay bridge learning rate; relay tokens keep --learning-rate.")
    parser.add_argument("--train-adapter", action="store_true",
                        help="Update LoRA tensors selected by --adapter-train-scope.")
    parser.add_argument(
        "--adapter-train-scope", choices=("all", "merger_only"), default="all",
        help=("LoRA tensors admitted to the optimizer. merger_only trains the main "
              "visual merger and all DeepStack mergers while freezing ViT and language LoRA."),
    )
    parser.add_argument("--adapter-learning-rate", type=float, default=5e-6)
    parser.add_argument("--adapter-weight-decay", type=float, default=0.1)
    parser.add_argument("--expected-adapter-rank", type=int,
                        help="Fail early unless the loaded PEFT adapter has this global rank.")
    parser.add_argument("--max-grad-norm", type=float,
                        help="Optional global gradient clipping threshold.")
    parser.add_argument("--min-gradient-rms", type=float, default=1e-12,
                        help="Joint-mode failure threshold for numerically vanished group gradients.")
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--num-policy-updates", type=int, default=1,
                        help="Optimizer updates made from each freshly generated rollout batch.")
    parser.add_argument("--off-policy-mask-threshold", type=float,
                        help="Drop negative-advantage trajectories above this mean old/current KL.")
    parser.add_argument("--lr-scheduler-type", choices=("constant", "constant_then_cosine"),
                        default="constant")
    parser.add_argument("--decay-start-step", type=int)
    parser.add_argument("--decay-final-factor", type=float, default=0.6)
    parser.add_argument("--lr-extension-start-step", type=int,
                        help="Preserve the original cosine endpoint here, then continue decaying.")
    parser.add_argument("--lr-extension-final-factor", type=float,
                        help="Cosine endpoint at --max-steps after an LR extension.")
    parser.add_argument("--save-steps", type=int,
                        help="Save policy/optimizer/scheduler every N optimizer updates.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--eval-every-epochs", type=int, default=0,
                        help="Run greedy evaluation on the selected training questions every N epochs; 0 disables it.")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--no-load-in-4bit", action="store_false", dest="load_in_4bit")
    parser.set_defaults(load_in_4bit=True)
    args = parser.parse_args()
    rank, world_size = initialize()
    if args.group_size < 2 or args.questions_per_update < 1 or args.epochs < 1:
        parser.error("group-size must be >=2; questions-per-update and epochs must be positive")
    if args.questions_per_update < world_size or args.questions_per_update % world_size:
        parser.error("questions-per-update must be divisible by WORLD_SIZE")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.num_policy_updates < 1:
        parser.error("num-policy-updates must be positive")
    if args.save_steps is not None and args.save_steps < 1:
        parser.error("save-steps must be positive")
    if args.eval_every_epochs < 0:
        parser.error("eval-every-epochs must be non-negative")
    if world_size > 1 and args.eval_every_epochs:
        parser.error("Distributed jobs use the separate sharded evaluator; set eval-every-epochs=0")
    if args.off_policy_mask_threshold is not None and args.off_policy_mask_threshold <= 0:
        parser.error("off-policy-mask-threshold must be positive")
    if args.learning_rate <= 0 or args.projector_learning_rate <= 0 or args.adapter_learning_rate <= 0:
        parser.error("learning rates must be positive")
    if args.adapter_weight_decay < 0:
        parser.error("adapter-weight-decay must be non-negative")
    if args.expected_adapter_rank is not None and args.expected_adapter_rank < 1:
        parser.error("expected-adapter-rank must be positive")
    if args.max_grad_norm is not None and args.max_grad_norm <= 0:
        parser.error("max-grad-norm must be positive")
    if args.min_gradient_rms < 0:
        parser.error("min-gradient-rms must be non-negative")
    if args.train_adapter and args.policy_kind not in {
            "only_visual", "image_question_shared", "image_question_cot_shared",
            "encoder_relay", "vision_register"}:
        if args.policy_kind != "adapter_only":
            parser.error("unsupported adapter-training policy")
    if args.policy_kind == "adapter_only" and not args.train_adapter:
        parser.error("adapter_only requires --train-adapter")
    if not 0 < args.decay_final_factor <= 1:
        parser.error("decay-final-factor must be in (0, 1]")
    if args.lr_scheduler_type == "constant_then_cosine":
        if args.max_steps is None:
            parser.error("constant_then_cosine requires --max-steps")
        if args.decay_start_step is None or not 0 <= args.decay_start_step < args.max_steps:
            parser.error("constant_then_cosine requires 0 <= decay-start-step < max-steps")
    if (args.lr_extension_start_step is None) != (args.lr_extension_final_factor is None):
        parser.error("LR extension requires both --lr-extension-start-step and --lr-extension-final-factor")
    if args.lr_extension_start_step is not None:
        if args.lr_scheduler_type != "constant_then_cosine" or not (
                args.decay_start_step < args.lr_extension_start_step < args.max_steps):
            parser.error("LR extension requires decay-start-step < extension-start-step < max-steps")
        if not 0 < args.lr_extension_final_factor <= args.decay_final_factor:
            parser.error("LR extension final factor must be in (0, decay-final-factor]")
    if args.end_index is not None and args.end_index < args.start_index:
        parser.error("end-index must be >= start-index")
    if args.resume_from_checkpoint is not None:
        args.resume_from_checkpoint = args.resume_from_checkpoint.expanduser().resolve()
        if not args.resume_from_checkpoint.is_file():
            parser.error(f"resume checkpoint does not exist: {args.resume_from_checkpoint}")
        if args.resume_from_checkpoint.parent != args.output_dir.expanduser().resolve():
            parser.error("resume checkpoint must be directly inside --output-dir")
        expected_adapter = args.resume_from_checkpoint.with_suffix("")
        if args.train_adapter and not (expected_adapter / "adapter_config.json").is_file():
            parser.error(f"resume checkpoint adapter directory is missing: {expected_adapter}")
    expected_placement = {
        "adapter_only": "none",
        "only_visual": "after_vision_end",
        "image_question_shared": "shared_dual_placement",
        "image_question_cot_shared": "dynamic_cot_relay",
        "encoder_relay": "vision_encoder",
        "vision_register": "vision_encoder",
    }[args.policy_kind]
    if args.placement != expected_placement:
        parser.error(f"{args.policy_kind} requires --placement {expected_placement}")
    if args.policy_kind != "adapter_only" and args.num_relay_tokens < 1:
        parser.error("num-relay-tokens must be positive")
    if args.relay_layer_mode != "continuous":
        if args.policy_kind != "image_question_cot_shared" or args.num_relay_tokens != 4:
            parser.error("Layer-segment relay modes require scheme 3 and exactly four trainable tokens")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from_checkpoint is not None:
        expected_adapter = args.resume_from_checkpoint.with_suffix("").resolve()
        if args.adapter.expanduser().resolve() != expected_adapter:
            parser.error(
                "When resuming joint training, --adapter must be the PEFT directory "
                f"saved beside the checkpoint: {expected_adapter}"
            )
    model, processor = load_model(args.model, args.adapter, load_in_4bit=args.load_in_4bit)
    model.eval()
    loaded_adapter_rank = None
    loaded_adapter_alpha = None
    if hasattr(model, "peft_config"):
        peft_configs = list(model.peft_config.values())
        ranks = {int(config.r) for config in peft_configs}
        alphas = {int(config.lora_alpha) for config in peft_configs}
        if len(ranks) != 1 or len(alphas) != 1:
            raise RuntimeError(f"Expected one uniform PEFT rank/alpha, got {ranks}/{alphas}")
        loaded_adapter_rank = ranks.pop()
        loaded_adapter_alpha = alphas.pop()
    if (args.expected_adapter_rank is not None
            and loaded_adapter_rank != args.expected_adapter_rank):
        raise RuntimeError(
            f"Loaded adapter rank {loaded_adapter_rank} != requested "
            f"{args.expected_adapter_rank}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapter_parameters = []
    adapter_parameter_names = []
    if args.train_adapter:
        if not hasattr(model, "peft_config"):
            raise RuntimeError("--train-adapter requires a loaded PEFT adapter")
        for name, parameter in model.named_parameters():
            is_lora = any(marker in name for marker in (
                ".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B."
            ))
            is_merger = (".visual.merger." in name
                         or ".visual.deepstack_merger_list." in name)
            selected = is_lora and (
                args.adapter_train_scope == "all"
                or (args.adapter_train_scope == "merger_only" and is_merger)
            )
            if selected:
                parameter.requires_grad_(True)
                adapter_parameters.append(parameter)
                adapter_parameter_names.append(name)
        if not adapter_parameters:
            raise RuntimeError("Loaded PEFT model exposes no LoRA parameters")
        unexpected = [name for name, parameter in model.named_parameters()
                      if parameter.requires_grad and name not in set(adapter_parameter_names)]
        if unexpected:
            raise RuntimeError(f"Unexpected trainable backbone parameters: {unexpected[:10]}")
    device = model.get_input_embeddings().weight.device
    hidden_size = decoder_hidden_size(model)
    if args.policy_kind == "adapter_only":
        policy = None
    elif args.policy_kind == "encoder_relay":
        visual_width = int(qwen_lm(model).model.visual.config.hidden_size)
        policy = EncoderRelay(hidden_size, visual_width,
                              num_relays=args.num_relay_tokens).to(device)
    elif args.policy_kind == "vision_register":
        visual_width = int(qwen_lm(model).model.visual.config.hidden_size)
        policy = VisionRegisters(visual_width,
                                 num_registers=args.num_relay_tokens).to(device)
    else:
        policy = RelayModule(
            hidden_size, num_relays=args.num_relay_tokens,
            initialization=args.relay_init,
        ).to(device)
    optimizer_groups = []
    if policy is not None:
        optimizer_groups.append({"params": [policy.prototypes],
                                 "lr": args.learning_rate, "weight_decay": 0.0,
                                 "group_name": "relay"})
        if args.policy_kind == "encoder_relay":
            optimizer_groups.append({"params": [policy.projector.weight],
                                     "lr": args.projector_learning_rate, "weight_decay": 0.0,
                                     "group_name": "projector"})
    if adapter_parameters:
        optimizer_groups.append({
            "params": adapter_parameters,
            "lr": args.adapter_learning_rate,
            "weight_decay": args.adapter_weight_decay,
            "group_name": "adapter",
        })
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.0)
    optimized = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if policy is not None and not args.train_adapter and args.policy_kind not in {
            "encoder_relay", "vision_register"}:
        assert len(optimized) == 1 and optimized[0] is policy.prototypes
    registered = {id(parameter) for parameter in optimized}
    missing_adapter = [name for name, parameter in zip(adapter_parameter_names, adapter_parameters)
                       if id(parameter) not in registered]
    missing_relay = policy is not None and id(policy.prototypes) not in registered
    missing_projector = (args.policy_kind == "encoder_relay"
                         and id(policy.projector.weight) not in registered)
    if missing_adapter or missing_relay or missing_projector:
        raise RuntimeError(
            f"Optimizer membership failure: relay={not missing_relay}, projector={not missing_projector}, "
            f"missing_adapter={missing_adapter[:10]}"
        )
    trainable_parameter_count = sum(parameter.numel() for parameter in optimized)
    adapter_trainable_parameter_count = sum(parameter.numel() for parameter in adapter_parameters)
    initial_prototypes = (None if policy is None else policy.prototypes.detach().clone())
    if args.lr_scheduler_type == "constant_then_cosine":
        def lr_factor(update: int) -> float:
            if update <= args.decay_start_step:
                return 1.0
            original_end = args.lr_extension_start_step or args.max_steps
            if args.lr_extension_start_step is not None and update > original_end:
                progress = min(1.0, (update - original_end)
                               / (args.max_steps - original_end))
                return (args.lr_extension_final_factor
                        + 0.5 * (args.decay_final_factor - args.lr_extension_final_factor)
                        * (1.0 + math.cos(math.pi * progress)))
            progress = min(1.0, (update - args.decay_start_step)
                           / max(1, original_end - args.decay_start_step))
            return args.decay_final_factor + 0.5 * (1.0 - args.decay_final_factor) * (
                1.0 + math.cos(math.pi * progress)
            )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    resume_state = None
    if args.resume_from_checkpoint is not None:
        resume_state = torch.load(args.resume_from_checkpoint, map_location="cpu")
        if world_size > 1 and resume_state.get("distributed_world_size") != world_size:
            raise RuntimeError("Resume checkpoint WORLD_SIZE differs from this torchrun job")
        checkpoint_adapter_train_scope = resume_state.get("adapter_train_scope")
        if checkpoint_adapter_train_scope is None and resume_state.get("train_adapter"):
            # Legacy joint-training checkpoints predate adapter_train_scope.
            # At that time the only supported behavior trained every LoRA
            # tensor. Infer `all` only when the serialized parameter count
            # proves that it matches the currently constructed all-LoRA set.
            saved_adapter_count = resume_state.get("adapter_trainable_parameter_count")
            if saved_adapter_count != adapter_trainable_parameter_count:
                raise RuntimeError(
                    "Legacy resume checkpoint has no adapter_train_scope and its "
                    f"adapter parameter count ({saved_adapter_count}) does not match "
                    f"the current all-LoRA count ({adapter_trainable_parameter_count})"
                )
            checkpoint_adapter_train_scope = "all"
            print(
                "[RESUME] legacy checkpoint has no adapter_train_scope; "
                f"inferred all from {saved_adapter_count} serialized trainable adapter parameters",
                flush=True,
            )
        expected_metadata = {
            "placement": args.placement,
            "policy_kind": args.policy_kind,
            "num_relay_tokens": args.num_relay_tokens,
            "relay_layer_mode": args.relay_layer_mode,
            "relay_visible_scope": args.relay_visible_scope,
            "relay_initialization": args.relay_init,
            "train_adapter": args.train_adapter,
            "adapter_train_scope": args.adapter_train_scope,
            "adapter_rank": loaded_adapter_rank,
            "lr_scheduler_type": args.lr_scheduler_type,
            "decay_start_step": args.decay_start_step,
            "num_policy_updates": args.num_policy_updates,
            "correctness_reward_mode": args.correctness_reward_mode,
        }
        mismatches = {
            key: {"checkpoint": resume_state.get(key), "requested": value}
            for key, value in expected_metadata.items()
            if (checkpoint_adapter_train_scope if key == "adapter_train_scope"
                else resume_state.get(key, "continuous") if key == "relay_layer_mode"
                else resume_state.get(key, "image_question") if key == "relay_visible_scope"
                else resume_state.get(key, "binary") if key == "correctness_reward_mode"
                else resume_state.get(key)) != value
        }
        float_metadata = {
            "learning_rate": args.learning_rate,
            **({"projector_learning_rate": args.projector_learning_rate}
               if args.policy_kind == "encoder_relay" else {}),
            "adapter_learning_rate": args.adapter_learning_rate,
            "adapter_weight_decay": args.adapter_weight_decay,
            "decay_final_factor": args.decay_final_factor,
            "off_policy_mask_threshold": args.off_policy_mask_threshold,
        }
        mismatches.update({
            key: {"checkpoint": resume_state.get(key), "requested": value}
            for key, value in float_metadata.items()
            if resume_state.get(key) != value
        })
        saved_step = int(resume_state.get("step", -1))
        saved_extension_start = resume_state.get("lr_extension_start_step")
        saved_extension_final = resume_state.get("lr_extension_final_factor")
        saved_extension_target = resume_state.get("lr_extension_target_step")
        if saved_extension_start is None and args.lr_extension_start_step is not None:
            # The source checkpoint predates the extension. It must be exactly
            # at the original cosine endpoint to avoid a learning-rate jump.
            if saved_step != args.lr_extension_start_step:
                mismatches["lr_extension_start_step"] = {
                    "checkpoint": saved_step, "requested": args.lr_extension_start_step,
                }
        elif (saved_extension_start != args.lr_extension_start_step
              or saved_extension_final != args.lr_extension_final_factor
              or saved_extension_target != (
                  args.max_steps if args.lr_extension_start_step is not None else None)):
            mismatches["lr_extension"] = {
                "checkpoint": (saved_extension_start, saved_extension_final, saved_extension_target),
                "requested": (args.lr_extension_start_step, args.lr_extension_final_factor,
                              args.max_steps if args.lr_extension_start_step is not None else None),
            }
        if mismatches:
            raise RuntimeError(f"Resume configuration mismatch: {mismatches}")
        resume_step = int(resume_state.get("step", -1))
        if resume_step < 1:
            raise RuntimeError(f"Invalid resume step in {args.resume_from_checkpoint}: {resume_step}")
        if args.max_steps is not None and resume_step >= args.max_steps:
            raise RuntimeError(
                f"Resume step {resume_step} must be below max_steps={args.max_steps}"
            )
        if policy is not None:
            missing, unexpected = policy.load_state_dict(resume_state["policy"], strict=True)
            if missing or unexpected:
                raise RuntimeError(
                    f"Relay resume state mismatch: missing={missing}, unexpected={unexpected}"
                )
        elif resume_state.get("policy"):
            raise RuntimeError("Adapter-only resume checkpoint unexpectedly contains relay state")
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if scheduler.last_epoch != resume_step:
            raise RuntimeError(
                f"Scheduler last_epoch={scheduler.last_epoch} does not match "
                f"checkpoint step={resume_step}"
            )
        if args.lr_extension_start_step is not None:
            expected_factor = lr_factor(resume_step)
            for group_index, (group, base_lr) in enumerate(
                    zip(optimizer.param_groups, scheduler.base_lrs)):
                expected_lr = base_lr * expected_factor
                if not math.isclose(group["lr"], expected_lr, rel_tol=1e-4, abs_tol=1e-12):
                    raise RuntimeError(
                        f"LR extension would jump at step {resume_step}, group {group_index}: "
                        f"checkpoint LR={group['lr']}, expected LR={expected_lr}"
                    )
        initial_prototypes = (
            None if policy is None else
            resume_state.get("initial_prototypes", policy.prototypes.detach().cpu()).to(device)
        )
        if rank == 0:
            print(
            f"[RESUME] checkpoint={args.resume_from_checkpoint} "
            f"step={resume_step} epoch={int(resume_state.get('epoch', 0))} "
            f"scheduler_last_epoch={scheduler.last_epoch}",
            flush=True,
            )

    all_records = load_mapverse_questions(
        args.dataset,
        args.mapverse_root,
        mapwise_root=args.mapwise_root,
        limit=args.end_index,
        apply_mapwise_training_filter=True,
        log_filter_summary=(rank == 0),
    )
    records = list(enumerate(all_records[args.start_index - 1:args.end_index], start=args.start_index))
    if not records:
        parser.error("Selected dataset range is empty")

    def greedy_evaluate_selected(epoch_number: int, optimizer_step: int) -> dict:
        """Evaluate the live policy and live adapter without sampling."""
        rewards_by_index = {}
        correctness_by_index = {}
        strict_by_index = {}
        truncated = 0
        for dataset_index, item in records:
            with Image.open(item.image_path) as image_file:
                image = _resize_to_pixel_cap(image_file.convert("RGB"), args.max_pixels)
            source_inputs = _content_inputs(
                processor, [image], build_cartographic_prompt(item.question), device, args.max_pixels
            )
            with torch.inference_mode():
                global_features = (None if args.policy_kind in {"encoder_relay", "vision_register"}
                                   else encode_global_image(model, source_inputs))
                augmented, _ = _build_scheme_prefill(
                    model, processor.tokenizer, source_inputs, global_features,
                    policy, args.policy_kind, with_grad=False,
                    relay_layer_mode=args.relay_layer_mode,
                    relay_visible_scope=args.relay_visible_scope,
                    question_text=item.question,
                )
                prefix_length = augmented["input_ids"].shape[1]
                generated = _generate_scheme(
                    model, augmented, do_sample=False, num_beams=1,
                    max_new_tokens=args.max_new_tokens, use_cache=True,
                )
            completion = generated[0, prefix_length:]
            response = processor.tokenizer.decode(completion, skip_special_tokens=True)
            eos_ids = _eos_ids(processor.tokenizer)
            terminated = bool(completion.numel() and int(completion[-1]) in eos_ids)
            evaluation = evaluate_answer(
                response, item,
                correctness_reward_mode=args.correctness_reward_mode,
            )
            reward = float(evaluation["reward"])
            rewards_by_index[dataset_index] = reward
            correctness_by_index[dataset_index] = float(evaluation["correctness_reward"])
            strict_by_index[dataset_index] = int(evaluation["strict_exact_match"])
            truncated += int(not terminated)
            print(
                f"[EVAL epoch={epoch_number:03d} step={optimizer_step:05d}] "
                f"dataset_index={dataset_index} qa_id={item.sample_id} "
                f"reward={reward:.4f} correctness={correctness_by_index[dataset_index]:.4f} "
                f"strict_exact={strict_by_index[dataset_index]} terminated={terminated}",
                flush=True,
            )
            del source_inputs, global_features, augmented, generated, completion
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        metrics = {
            "eval/epoch": epoch_number,
            "eval/greedy_accuracy": sum(strict_by_index.values()) / len(strict_by_index),
            "eval/greedy_strict_exact_accuracy": sum(strict_by_index.values()) / len(strict_by_index),
            "eval/greedy_correct": sum(strict_by_index.values()),
            "eval/greedy_mean_correctness_reward": (
                sum(correctness_by_index.values()) / len(correctness_by_index)
            ),
            "eval/greedy_mean_total_reward": sum(rewards_by_index.values()) / len(rewards_by_index),
            "eval/greedy_truncated": truncated,
        }
        metrics.update({f"eval/greedy_reward_{index}": reward
                        for index, reward in rewards_by_index.items()})
        print(json.dumps({"step": optimizer_step, **metrics}, ensure_ascii=False), flush=True)
        return metrics

    wandb_run = None
    if rank == 0 and args.wandb_project and args.wandb_mode != "disabled":
        import wandb
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                               mode=args.wandb_mode, config=config)
    next_data_cursor = None
    def save_checkpoint(path: Path, *, step: int, epoch: int) -> None:
        local_rng = {
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (torch.cuda.get_rng_state_all()
                                   if torch.cuda.is_available() else None),
        }
        distributed_rng_states = gather_objects(local_rng, world_size)
        if rank != 0:
            dist.barrier()
            return
        # Save exactly the optimized policy state.  Lightweight policies store
        # only prototypes; the full Transformer block stores MHA, norms and FFN.
        policy_state = ({} if policy is None else {
            name: parameter.detach().cpu()
            for name, parameter in policy.named_parameters() if parameter.requires_grad
        })
        adapter_directory = None
        if args.train_adapter:
            adapter_directory = path.with_suffix("")
            adapter_directory.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_directory)
        payload = {
            "policy": policy_state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step,
            "generation_batch": generation_batch,
            "next_data_cursor": next_data_cursor,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (torch.cuda.get_rng_state_all()
                                   if torch.cuda.is_available() else None),
            "distributed_rng_states": distributed_rng_states,
            "distributed_world_size": world_size,
            "initial_prototypes": (None if initial_prototypes is None else
                                   initial_prototypes.detach().cpu()),
            "placement": args.placement, "policy_kind": args.policy_kind,
            "num_relay_tokens": args.num_relay_tokens,
            "relay_layer_mode": args.relay_layer_mode,
            "relay_visible_scope": args.relay_visible_scope,
            "relay_initialization": args.relay_init,
            "trainable_parameter_count": trainable_parameter_count,
            "train_adapter": args.train_adapter,
            "adapter_directory": None if adapter_directory is None else str(adapter_directory),
            "adapter_trainable_parameter_count": adapter_trainable_parameter_count,
            "adapter_trainable_tensor_count": len(adapter_parameters),
            "adapter_train_scope": args.adapter_train_scope,
            "adapter_rank": loaded_adapter_rank,
            "adapter_alpha": loaded_adapter_alpha,
            "adapter_learning_rate": args.adapter_learning_rate,
            "adapter_weight_decay": args.adapter_weight_decay,
            "learning_rate": args.learning_rate,
            "projector_learning_rate": (args.projector_learning_rate
                                        if args.policy_kind in {"encoder_relay", "vision_register"} else None),
            "lr_scheduler_type": args.lr_scheduler_type,
            "decay_start_step": args.decay_start_step,
            "decay_final_factor": args.decay_final_factor,
            "lr_extension_start_step": args.lr_extension_start_step,
            "lr_extension_final_factor": args.lr_extension_final_factor,
            "lr_extension_target_step": (args.max_steps if args.lr_extension_start_step is not None
                                          else None),
            "num_policy_updates": args.num_policy_updates,
            "off_policy_mask_threshold": args.off_policy_mask_threshold,
            "correctness_reward_mode": args.correctness_reward_mode,
        }
        # Write the small native state atomically so a transient filesystem
        # failure cannot replace a valid checkpoint with a partial .pt file.
        temporary = path.with_name(path.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        torch.save(payload, temporary)
        temporary.replace(path)
        if world_size > 1:
            dist.barrier()

    if resume_state is None:
        trace_path = args.output_dir / ("rollouts.jsonl" if world_size == 1
                                       else f"rollouts.rank{rank}.jsonl")
        step = 0
        epoch = 0
        generation_batch = 0
        save_checkpoint(args.output_dir / "checkpoint-0.pt", step=0, epoch=0)
        # Make rollout sampling independent of how many random values a policy
        # architecture consumed during its own parameter initialization.
        torch.manual_seed(args.seed + rank * 1_000_003)
        random.seed(args.seed + rank * 1_000_003)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + rank * 1_000_003)
        resume_first_start = None
    else:
        step = int(resume_state["step"])
        epoch = int(resume_state.get("epoch", 0))
        generation_batch = int(resume_state.get("generation_batch", 0))
        original_trace = args.output_dir / ("rollouts.jsonl" if world_size == 1
                                           else f"rollouts.rank{rank}.jsonl")
        original_trace_rows = []
        if original_trace.is_file():
            for line_number, line in enumerate(
                    original_trace.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    original_trace_rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    # A filesystem interruption can leave only the final JSONL
                    # record partially written. Complete preceding records are
                    # still sufficient to recover the next data cursor.
                    print(
                        f"[RESUME] ignoring malformed rollout trace line "
                        f"{line_number}: {error}",
                        flush=True,
                    )
        # Older checkpoints did not serialize generation_batch. Recover the
        # last pre-checkpoint identifier from the preserved rollout trace for
        # monotonic, readable logs; it does not affect optimization.
        if generation_batch == 0:
            for row in original_trace_rows:
                if int(row.get("optimizer_step_before_update", -1)) < step:
                    generation_batch = max(generation_batch, int(row.get("generation_batch", 0)))
        # New checkpoints store the next question-batch cursor directly.
        # For older checkpoints, recover it from the original rollout trace
        # when that trace continued beyond the saved optimizer step.
        resume_first_start = None
        saved_cursor = resume_state.get("next_data_cursor")
        if saved_cursor is not None:
            next_epoch = int(saved_cursor["epoch"])
            candidate_start = int(saved_cursor["batch_start"])
            if next_epoch < 1 or not 0 <= candidate_start <= len(records):
                raise RuntimeError(f"Invalid saved next_data_cursor: {saved_cursor}")
            epoch = next_epoch - 1
            resume_first_start = candidate_start
            if rank == 0:
                print(
                f"[RESUME] restored saved data cursor: epoch={next_epoch} "
                f"batch_start={candidate_start} generation_batch={generation_batch + 1}",
                flush=True,
                )
        else:
            next_rows = [
                row for row in original_trace_rows
                if int(row.get("optimizer_step_before_update", -1)) >= step
            ]
            if next_rows:
                next_generation = int(next_rows[0]["generation_batch"])
                next_group = [row for row in next_rows
                              if int(row["generation_batch"]) == next_generation]
                next_epoch = int(next_group[0]["epoch"])
                next_indices = list(dict.fromkeys(int(row["dataset_index"]) for row in next_group))
                candidate_records = list(records)
                random.Random(args.seed + next_epoch - 1).shuffle(candidate_records)
                for candidate_start in range(0, len(candidate_records), args.questions_per_update):
                    candidate_indices = [index for index, _ in
                                         candidate_records[candidate_start:candidate_start + args.questions_per_update]]
                    if candidate_indices == next_indices:
                        epoch = next_epoch - 1
                        resume_first_start = candidate_start
                        generation_batch = next_generation - 1
                        print(
                            f"[RESUME] recovered next data cursor: epoch={next_epoch} "
                            f"batch_start={candidate_start} generation_batch={next_generation}",
                            flush=True,
                        )
                        break
        trace_path = args.output_dir / (f"rollouts.resume-from-{step}.jsonl"
                                       if world_size == 1 else
                                       f"rollouts.rank{rank}.resume-from-{step}.jsonl")
        if resume_state.get("python_rng_state") is not None:
            per_rank_states = resume_state.get("distributed_rng_states")
            if world_size > 1 and (per_rank_states is None or len(per_rank_states) != world_size):
                raise RuntimeError("Distributed resume requires matching per-rank RNG states")
            saved_rng = per_rank_states[rank] if per_rank_states is not None else resume_state
            random.setstate(saved_rng["python_rng_state"])
            torch.set_rng_state(saved_rng["torch_rng_state"])
            if torch.cuda.is_available() and saved_rng.get("cuda_rng_state_all") is not None:
                torch.cuda.set_rng_state_all(saved_rng["cuda_rng_state_all"])
            if rank == 0:
                print("[RESUME] restored serialized Python/Torch RNG states", flush=True)
        else:
            # Legacy checkpoints cannot reproduce the exact next stochastic
            # rollout because they did not save RNG/cursor state. Avoid replaying
            # the initial stream and continue deterministically from a new seed.
            resume_seed = args.seed + step + rank * 1_000_003
            random.seed(resume_seed)
            torch.manual_seed(resume_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(resume_seed)
            print(
                f"[RESUME] legacy checkpoint has no RNG state; using seed={resume_seed}. "
                "Sampled rollouts form a deterministic continuation branch.",
                flush=True,
            )
    with trace_path.open("w", encoding="utf-8") as trace:
        while args.max_steps is None and epoch < args.epochs or (
                args.max_steps is not None and step < args.max_steps):
            epoch += 1
            epoch_records = list(records)
            random.Random(args.seed + epoch - 1).shuffle(epoch_records)
            first_start = resume_first_start if resume_first_start is not None else 0
            resume_first_start = None
            for start in range(first_start, len(epoch_records), args.questions_per_update):
                if args.max_steps is not None and step >= args.max_steps:
                    break
                next_data_cursor = (
                    {"epoch": epoch, "batch_start": start + args.questions_per_update}
                    if start + args.questions_per_update < len(epoch_records)
                    else {"epoch": epoch + 1, "batch_start": 0}
                )
                question_batch = epoch_records[start:start + args.questions_per_update]
                local_question_batch = question_batch[rank::world_size]
                prepared_groups = []
                generation_batch += 1
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                for dataset_index, item in local_question_batch:
                    with Image.open(item.image_path) as image_file:
                        image = _resize_to_pixel_cap(image_file.convert("RGB"), args.max_pixels)
                    source_inputs = _content_inputs(
                        processor, [image], build_cartographic_prompt(item.question), device, args.max_pixels
                    )
                    if args.policy_kind in {"encoder_relay", "vision_register"}:
                        with torch.no_grad():
                            global_features, _ = _build_scheme_prefill(
                                model, processor.tokenizer, source_inputs, None,
                                policy, args.policy_kind, with_grad=False,
                                question_text=item.question,
                            )
                    else:
                        global_features = encode_global_image(model, source_inputs)
                    group = []
                    log_rollout_progress = os.environ.get("GRPO_LOG_ROLLOUT_PROGRESS") == "1"
                    for rollout_id in range(args.group_size):
                        rollout_started = time.monotonic()
                        if log_rollout_progress:
                            print(
                                f"[ROLLOUT_START] rank={rank} batch={generation_batch} "
                                f"dataset_index={dataset_index} rollout={rollout_id}",
                                flush=True,
                            )
                        group.append(generate_rollout(
                            model, processor, policy, item, source_inputs, global_features,
                            args.max_new_tokens, rollout_id, args.policy_kind,
                            args.relay_layer_mode,
                            args.relay_visible_scope,
                            args.correctness_reward_mode,
                        ))
                        if log_rollout_progress:
                            print(
                                f"[ROLLOUT_DONE] rank={rank} batch={generation_batch} "
                                f"dataset_index={dataset_index} rollout={rollout_id} "
                                f"seconds={time.monotonic() - rollout_started:.1f}",
                                flush=True,
                            )
                    rewards = [row["reward"] for row in group]
                    advantages = group_advantages(rewards, device).detach().cpu()
                    # The eight questions form one logical optimizer batch, but
                    # their frozen image pixels/features do not need to occupy
                    # GPU memory together.  Cache the minimal state on CPU and
                    # move back exactly one question during current-policy
                    # recomputation below.
                    cached_source_inputs = _cache_recompute_inputs(
                        source_inputs, include_pixels=args.train_adapter,
                    )
                    cached_global_features = (None if args.policy_kind in {"encoder_relay", "vision_register"}
                                              else _move_visual_features(global_features, "cpu"))
                    cached_question_tokens = None
                    prepared_groups.append((dataset_index, item, cached_source_inputs,
                                            cached_global_features, cached_question_tokens,
                                            group, advantages))
                    payload = {
                        "rank": rank,
                        "generation_batch": generation_batch, "optimizer_step_before_update": step,
                        "dataset_index": dataset_index, "qa_id": item.sample_id,
                        "rewards": rewards, "advantages": advantages.tolist(),
                        "mean_correctness_reward": sum(
                            row["evaluation"]["correctness_reward"] for row in group
                        ) / len(group),
                        "strict_exact_count": sum(
                            row["evaluation"]["strict_exact_match"] for row in group
                        ),
                        "strict_incorrect_count": len(group) - sum(
                            row["evaluation"]["strict_exact_match"] for row in group
                        ),
                        # Backward-compatible names now explicitly mean strict
                        # exact counts, never sums of continuous rewards.
                        "correct_count": sum(
                            row["evaluation"]["strict_exact_match"] for row in group
                        ),
                        "incorrect_count": len(group) - sum(
                            row["evaluation"]["strict_exact_match"] for row in group
                        ),
                        "signal_group": len(set(rewards)) > 1,
                        "truncated_count": sum(row["truncated"] for row in group),
                    }
                    print(f"[REWARD {generation_batch:05d}] {json.dumps(payload, ensure_ascii=False)}", flush=True)
                    for row in group:
                        serializable = {key: value for key, value in row.items()
                                        if key not in ("completion_ids", "old_logps", "completion_mask")}
                        trace.write(json.dumps({"generation_batch": generation_batch,
                                                "optimizer_step_before_update": step,
                                                "epoch": epoch, "placement": args.placement,
                                                "dataset_index": dataset_index,
                                                "qa_id": item.sample_id, **serializable},
                                               ensure_ascii=False) + "\n")
                    trace.flush()
                    del source_inputs, global_features
                    del cached_source_inputs, cached_global_features, cached_question_tokens
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # Every worker owns a disjoint subset of questions.  Each
                # question's GRPO advantage still uses only its own rollouts.
                total_trajectories = len(question_batch) * args.group_size
                local_rows = [row for *_, group, _ in prepared_groups for row in group]
                # Gather only scalar diagnostics; the token tensors remain on
                # their owning worker for recomputation and backpropagation.
                rows = [row for shard in gather_objects([
                    {key: value for key, value in row.items()
                     if key in ("reward", "evaluation", "truncated",
                                "prototype_attention_entropy", "prototype_attention_max")}
                    for row in local_rows
                ], world_size) for row in shard]
                signal_questions = sum(gather_objects(sum(
                    len(set(row["reward"] for row in group)) > 1
                    for *_, group, _ in prepared_groups
                ), world_size))
                rewards = [row["reward"] for row in rows]
                for policy_update in range(1, args.num_policy_updates + 1):
                    if args.max_steps is not None and step >= args.max_steps:
                        break
                    optimizer.zero_grad(set_to_none=True)
                    losses, ratio_drifts, sequence_kls = [], [], []
                    active = masked_off_policy = zero_advantage = truncated_without_eos = 0
                    for _, item, cached_source_inputs, cached_global_features, cached_question_tokens, group, advantages in prepared_groups:
                        # Only one question's frozen visual cache is resident on
                        # the GPU while its trajectories are recomputed.
                        source_inputs = _move_recompute_inputs(cached_source_inputs, device)
                        global_features = (None if args.policy_kind in {"encoder_relay", "vision_register"} or args.train_adapter
                                           else _move_visual_features(cached_global_features, device))
                        question_tokens = (None if cached_question_tokens is None else
                                           cached_question_tokens.to(device, non_blocking=True))
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        for row, advantage in zip(group, advantages):
                            if not bool(row["completion_mask"].any()):
                                truncated_without_eos += 1
                                continue
                            # A uniform-reward GRPO group has exactly zero
                            # advantage and contributes identically zero policy
                            # gradient. Do not run an expensive Qwen recompute
                            # or call backward on such trajectories.
                            if float(advantage) == 0.0:
                                zero_advantage += 1
                                continue
                            # Be explicit because rollout generation runs under
                            # no_grad and older Euler torch/PEFT combinations
                            # have differed in their restoration of grad mode.
                            with torch.enable_grad():
                                if args.train_adapter and args.policy_kind not in {"encoder_relay", "vision_register"}:
                                    # The loaded adapter spans ViT, merger/deepstack merger,
                                    # and language modules. Detached rollout features are
                                    # valid for sampling, but current-policy recomputation
                                    # must rebuild them so visual LoRA receives gradients.
                                    global_features = encode_global_image_with_grad(
                                        model, source_inputs,
                                    )
                                augmented, _ = _build_scheme_prefill(
                                    model, processor.tokenizer, source_inputs,
                                    global_features, policy, args.policy_kind,
                                    with_grad=True,
                                    relay_layer_mode=args.relay_layer_mode,
                                    relay_visible_scope=args.relay_visible_scope,
                                    question_text=item.question,
                                )
                                current = _current_log_probs(
                                    model, augmented, row["completion_ids"]
                                )
                            if not current.requires_grad:
                                raise RuntimeError(
                                    "Current-policy log probabilities are detached despite a nonzero "
                                    f"advantage={float(advantage):.6g}; "
                                    f"grad_enabled={torch.is_grad_enabled()}, "
                                    f"relay_present={policy is not None}"
                                )
                            keep, mean_kl = off_policy_sequence_keep(
                                current, row["old_logps"], advantage,
                                row["completion_mask"], args.off_policy_mask_threshold,
                            )
                            sequence_kls.append(mean_kl)
                            ratio_drifts.append(float((
                                torch.exp(current.detach().cpu() - row["old_logps"]) - 1
                            ).abs().mean()))
                            if not keep:
                                masked_off_policy += 1
                                del current, augmented
                                continue
                            loss = clipped_language_grpo_loss(
                                current, row["old_logps"], advantage.to(device),
                                row["completion_mask"], args.clip_ratio,
                            )
                            (loss / total_trajectories).backward()
                            losses.append(float(loss.detach()))
                            active += 1
                            # Backward has consumed this trajectory's graph.
                            # Releasing the final references here prevents the
                            # next 500-token forward from overlapping it.
                            del loss, current, augmented
                        del source_inputs, global_features, question_tokens
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    global_active = sum_int(active, device, world_size)
                    if global_active == 0:
                        payload = {
                            "generation_batch": generation_batch,
                            "optimizer_step_unchanged": step,
                            "epoch": epoch,
                            "policy_update": policy_update,
                            "reason": "no_usable_nonzero_advantage_trajectories",
                            "zero_advantage_terminated": zero_advantage,
                            "truncated_without_eos": truncated_without_eos,
                            "off_policy_masked": masked_off_policy,
                        }
                        print(f"[SKIP_UPDATE {generation_batch:05d}.{policy_update}] "
                              f"{json.dumps(payload, ensure_ascii=False)}", flush=True)
                        # A second off-policy pass over the same empty signal
                        # cannot create a gradient; generate a fresh batch.
                        break
                    sum_gradients(optimized, world_size)
                    def named_gradient_stats(named_parameters) -> dict:
                        gradients = [(name, parameter.grad.float())
                                     for name, parameter in named_parameters
                                     if parameter.grad is not None]
                        total_elements = sum(gradient.numel() for _, gradient in gradients)
                        squared_norm = sum(float(gradient.norm()) ** 2
                                           for _, gradient in gradients)
                        norm = math.sqrt(squared_norm)
                        return {
                            "norm": norm,
                            "rms": norm / math.sqrt(max(1, total_elements)),
                            "max_abs": max((float(gradient.abs().max())
                                            for _, gradient in gradients), default=0.0),
                            "finite": all(bool(torch.isfinite(gradient).all())
                                          for _, gradient in gradients),
                            "gradient_tensor_count": len(gradients),
                            "nonzero_gradient_tensor_count": sum(
                                bool(gradient.count_nonzero()) for _, gradient in gradients
                            ),
                            "gradient_element_count": total_elements,
                        }

                    relay_named_parameters = ([] if policy is None else
                                              [("relay.prototypes", policy.prototypes)])
                    relay_gradient_stats = named_gradient_stats(relay_named_parameters)
                    projector_named_parameters = ([] if args.policy_kind != "encoder_relay" else
                                                  [("relay.projector.weight", policy.projector.weight)])
                    projector_gradient_stats = named_gradient_stats(projector_named_parameters)
                    adapter_named_parameters = list(zip(adapter_parameter_names,
                                                        adapter_parameters))
                    adapter_gradient_stats = named_gradient_stats(adapter_named_parameters)
                    visual_block_gradient_stats = named_gradient_stats([
                        (name, parameter) for name, parameter in adapter_named_parameters
                        if ".visual.blocks." in name
                    ])
                    merger_gradient_stats = named_gradient_stats([
                        (name, parameter) for name, parameter in adapter_named_parameters
                        if ".visual.merger." in name
                        or ".visual.deepstack_merger_list." in name
                    ])
                    language_gradient_stats = named_gradient_stats([
                        (name, parameter) for name, parameter in adapter_named_parameters
                        if ".language_model." in name
                    ])
                    all_gradient_stats = named_gradient_stats([
                        *relay_named_parameters, *projector_named_parameters,
                        *adapter_named_parameters
                    ])
                    gradient_norm = relay_gradient_stats["norm"]
                    adapter_gradient_norm = adapter_gradient_stats["norm"]
                    adapter_nonzero_gradient_tensors = sum(
                        parameter.grad is not None and bool(parameter.grad.count_nonzero())
                        for parameter in adapter_parameters
                    )
                    visual_adapter_gradient_tensors = sum(
                        ".visual." in name and parameter.grad is not None
                        and bool(parameter.grad.count_nonzero())
                        for name, parameter in zip(adapter_parameter_names, adapter_parameters)
                    )
                    language_adapter_gradient_tensors = sum(
                        ".language_model." in name and parameter.grad is not None
                        and bool(parameter.grad.count_nonzero())
                        for name, parameter in zip(adapter_parameter_names, adapter_parameters)
                    )
                    merger_adapter_gradient_tensors = sum(
                        (".visual.merger." in name or ".visual.deepstack_merger_list." in name)
                        and parameter.grad is not None and bool(parameter.grad.count_nonzero())
                        for name, parameter in zip(adapter_parameter_names, adapter_parameters)
                    )
                    expected_gradient_groups = {
                        "all": {
                            "visual": visual_adapter_gradient_tensors,
                            "merger": merger_adapter_gradient_tensors,
                            "language": language_adapter_gradient_tensors,
                        },
                        "merger_only": {
                            "merger": merger_adapter_gradient_tensors,
                        },
                    }[args.adapter_train_scope]
                    missing_gradient_groups = {
                        name: count for name, count in expected_gradient_groups.items()
                        if count == 0
                    }
                    if args.train_adapter and (
                            adapter_gradient_norm <= 0 or missing_gradient_groups):
                        raise RuntimeError(
                            f"Adapter gradient audit failed for scope={args.adapter_train_scope}: "
                            f"adapter_norm={adapter_gradient_norm}, "
                            f"missing={missing_gradient_groups}, "
                            f"observed={{'visual': {visual_adapter_gradient_tensors}, "
                            f"'merger': {merger_adapter_gradient_tensors}, "
                            f"'language': {language_adapter_gradient_tensors}}}"
                        )
                    if args.train_adapter:
                        audited_stats = {
                            "all": (
                                ("visual_block", visual_block_gradient_stats),
                                ("merger", merger_gradient_stats),
                                ("language", language_gradient_stats),
                            ),
                            "merger_only": (("merger", merger_gradient_stats),),
                        }[args.adapter_train_scope]
                        vanished = {name: stats["rms"] for name, stats in audited_stats
                                    if stats["rms"] <= args.min_gradient_rms}
                        if (policy is not None
                                and relay_gradient_stats["rms"] <= args.min_gradient_rms):
                            vanished["relay"] = relay_gradient_stats["rms"]
                        if (args.policy_kind == "encoder_relay" and
                                projector_gradient_stats["rms"] <= args.min_gradient_rms):
                            vanished["projector"] = projector_gradient_stats["rms"]
                        if vanished:
                            raise RuntimeError(
                                f"Numerically vanished gradient groups (threshold="
                                f"{args.min_gradient_rms}): {vanished}"
                            )
                    if not all_gradient_stats["finite"]:
                        raise FloatingPointError(
                            f"Non-finite joint gradients before optimizer step: {all_gradient_stats}"
                        )
                    pre_clip_global_norm = all_gradient_stats["norm"]
                    if args.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            optimized, args.max_grad_norm, error_if_nonfinite=True,
                        )
                    post_clip_gradient_stats = named_gradient_stats([
                        *relay_named_parameters, *projector_named_parameters,
                        *adapter_named_parameters
                    ])
                    policy_gradient_norm = math.sqrt(sum(
                        float(parameter.grad.float().norm()) ** 2
                        for parameter in optimized if parameter.grad is not None
                    ))
                    def gradient_rms(parameter_or_gradient) -> float:
                        gradient = (parameter_or_gradient.grad
                                    if isinstance(parameter_or_gradient, torch.nn.Parameter)
                                    else parameter_or_gradient)
                        if gradient is None:
                            return 0.0
                        return float(gradient.float().norm()) / math.sqrt(gradient.numel())

                    relay_gradient_metrics = {
                        "train/grad_rms_prototypes": (
                            0.0 if policy is None else gradient_rms(policy.prototypes)
                        ),
                    }
                    if args.policy_kind == "encoder_relay":
                        relay_gradient_metrics["train/grad_rms_projector"] = gradient_rms(
                            policy.projector.weight)
                    before = (None if policy is None else policy.prototypes.detach().clone())
                    group_lrs = {group.get("group_name", f"group_{index}"): float(group["lr"])
                                 for index, group in enumerate(optimizer.param_groups)}
                    lr_used = group_lrs.get("relay", 0.0)
                    projector_lr_used = group_lrs.get("projector", 0.0)
                    adapter_lr_used = group_lrs.get("adapter", 0.0)
                    gradient_payload = {
                        "generation_batch": generation_batch,
                        "optimizer_step_before_update": step,
                        "policy_update": policy_update,
                        "all_finite": all_gradient_stats["finite"],
                        "relay": relay_gradient_stats,
                        "projector": projector_gradient_stats,
                        "adapter_all": adapter_gradient_stats,
                        "visual_blocks": visual_block_gradient_stats,
                        "merger_and_deepstack": merger_gradient_stats,
                        "language": language_gradient_stats,
                        "pre_clip_global_norm": pre_clip_global_norm,
                        "post_clip_global_norm": post_clip_gradient_stats["norm"],
                        "clip_threshold": args.max_grad_norm,
                        "relay_lr": lr_used,
                        "projector_lr": projector_lr_used,
                        "adapter_lr": adapter_lr_used,
                    }
                    if rank == 0:
                        print(
                        f"[GRADIENT {generation_batch:05d}.{policy_update}] "
                        f"{json.dumps(gradient_payload, ensure_ascii=False)}",
                        flush=True,
                        )
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    diagnostic_shards = gather_objects({
                        "losses": losses,
                        "ratio_drifts": ratio_drifts,
                        "sequence_kls": sequence_kls,
                        "zero_advantage": zero_advantage,
                        "truncated_without_eos": truncated_without_eos,
                        "masked_off_policy": masked_off_policy,
                    }, world_size)
                    losses = [value for shard in diagnostic_shards for value in shard["losses"]]
                    ratio_drifts = [value for shard in diagnostic_shards
                                    for value in shard["ratio_drifts"]]
                    sequence_kls = [value for shard in diagnostic_shards
                                    for value in shard["sequence_kls"]]
                    zero_advantage = sum(shard["zero_advantage"] for shard in diagnostic_shards)
                    truncated_without_eos = sum(
                        shard["truncated_without_eos"] for shard in diagnostic_shards
                    )
                    masked_off_policy = sum(
                        shard["masked_off_policy"] for shard in diagnostic_shards
                    )
                    update_norm = (0.0 if policy is None else
                                   float((policy.prototypes.detach() - before).norm()))
                    metrics = {
                        "train/language_grpo_loss": sum(losses) / len(losses) if losses else 0.0,
                        "train/reward_mean": sum(rewards) / len(rewards),
                        "train/correctness_reward_mean": sum(
                            row["evaluation"]["correctness_reward"] for row in rows
                        ) / len(rows),
                        "train/strict_exact_match_accuracy": sum(
                            row["evaluation"]["strict_exact_match"] for row in rows
                        ) / len(rows),
                        "train/rollouts_correct": sum(
                            row["evaluation"]["strict_exact_match"] for row in rows
                        ),
                        "train/rollouts_incorrect": len(rows) - sum(
                            row["evaluation"]["strict_exact_match"] for row in rows
                        ),
                        "train/signal_question_fraction": signal_questions / len(question_batch),
                        "train/active_trajectories": global_active,
                        "train/zero_advantage_terminated": zero_advantage,
                        "train/truncated_without_eos": truncated_without_eos,
                        "train/off_policy_masked_trajectories": masked_off_policy,
                        "train/off_policy_mask_fraction": masked_off_policy / max(1, active + masked_off_policy),
                        "train/mean_sequence_forward_kl": sum(sequence_kls) / len(sequence_kls) if sequence_kls else 0.0,
                        "train/truncated_trajectories": sum(row["truncated"] for row in rows),
                        "train/prototype_gradient_norm": gradient_norm,
                        "train/prototype_gradient_rms": relay_gradient_stats["rms"],
                        "train/prototype_gradient_max_abs": relay_gradient_stats["max_abs"],
                        "train/projector_gradient_rms": projector_gradient_stats["rms"],
                        "train/projector_gradient_norm": projector_gradient_stats["norm"],
                        "train/adapter_gradient_norm": adapter_gradient_norm,
                        "train/adapter_gradient_rms": adapter_gradient_stats["rms"],
                        "train/adapter_gradient_max_abs": adapter_gradient_stats["max_abs"],
                        "train/visual_block_adapter_gradient_norm": visual_block_gradient_stats["norm"],
                        "train/visual_block_adapter_gradient_rms": visual_block_gradient_stats["rms"],
                        "train/visual_block_adapter_gradient_max_abs": visual_block_gradient_stats["max_abs"],
                        "train/merger_adapter_gradient_norm": merger_gradient_stats["norm"],
                        "train/merger_adapter_gradient_rms": merger_gradient_stats["rms"],
                        "train/merger_adapter_gradient_max_abs": merger_gradient_stats["max_abs"],
                        "train/language_adapter_gradient_norm": language_gradient_stats["norm"],
                        "train/language_adapter_gradient_rms": language_gradient_stats["rms"],
                        "train/language_adapter_gradient_max_abs": language_gradient_stats["max_abs"],
                        "train/gradients_all_finite": float(all_gradient_stats["finite"]),
                        "train/pre_clip_global_gradient_norm": pre_clip_global_norm,
                        "train/post_clip_global_gradient_norm": post_clip_gradient_stats["norm"],
                        "train/gradient_clip_threshold": (args.max_grad_norm
                                                          if args.max_grad_norm is not None else 0.0),
                        "train/relay_to_adapter_gradient_rms_ratio": (
                            relay_gradient_stats["rms"]
                            / max(adapter_gradient_stats["rms"], 1e-30)
                        ),
                        "train/visual_to_language_gradient_rms_ratio": (
                            visual_block_gradient_stats["rms"]
                            / max(language_gradient_stats["rms"], 1e-30)
                        ),
                        "train/adapter_nonzero_gradient_tensor_count": adapter_nonzero_gradient_tensors,
                        "train/visual_adapter_nonzero_gradient_tensor_count": visual_adapter_gradient_tensors,
                        "train/merger_adapter_nonzero_gradient_tensor_count": merger_adapter_gradient_tensors,
                        "train/language_adapter_nonzero_gradient_tensor_count": language_adapter_gradient_tensors,
                        "train/policy_gradient_norm": policy_gradient_norm,
                        "train/trainable_parameter_count": trainable_parameter_count,
                        "train/adapter_trainable_parameter_count": adapter_trainable_parameter_count,
                        "train/prototype_parameter_norm": (0.0 if policy is None else
                                                            float(policy.prototypes.detach().norm())),
                        "train/prototype_delta_from_init": (0.0 if policy is None else float(
                            (policy.prototypes.detach() - initial_prototypes).norm()
                        )),
                        "train/prototype_update_norm": update_norm,
                        "train/learning_rate": (adapter_lr_used if policy is None else lr_used),
                        "train/projector_learning_rate": projector_lr_used,
                        "train/adapter_learning_rate": adapter_lr_used,
                        "train/mean_abs_ratio_drift": sum(ratio_drifts) / len(ratio_drifts) if ratio_drifts else 0.0,
                        "train/policy_update_in_generation": policy_update,
                        "train/generation_batch": generation_batch,
                    }
                    attention_rows = [row for row in rows if "prototype_attention_entropy" in row]
                    if attention_rows:
                        metrics.update({
                            "train/cross_attention_entropy": sum(
                                row["prototype_attention_entropy"] for row in attention_rows
                            ) / len(attention_rows),
                            "train/cross_attention_max_weight": sum(
                                row["prototype_attention_max"] for row in attention_rows
                            ) / len(attention_rows),
                        })
                    metrics.update(relay_gradient_metrics)
                    if torch.cuda.is_available():
                        metrics.update({
                            "system/gpu_memory_allocated_gib":
                                torch.cuda.memory_allocated() / (1024 ** 3),
                            "system/gpu_peak_memory_allocated_gib":
                                torch.cuda.max_memory_allocated() / (1024 ** 3),
                            "system/gpu_peak_memory_reserved_gib":
                                torch.cuda.max_memory_reserved() / (1024 ** 3),
                        })
                    if rank == 0:
                        print(json.dumps({"step": step, "epoch": epoch, "placement": args.placement,
                                      "policy_kind": args.policy_kind,
                                      "dataset_indices": [entry[0] for entry in question_batch],
                                      **metrics}), flush=True)
                    if wandb_run:
                        wandb_run.log(metrics, step=step)
                    if args.save_steps and step % args.save_steps == 0:
                        save_checkpoint(args.output_dir / f"checkpoint-{step}.pt",
                                        step=step, epoch=epoch)
                del prepared_groups
            if args.save_every_epoch:
                save_checkpoint(args.output_dir / f"relay_epoch_{epoch:03d}.pt",
                                step=step, epoch=epoch)
            if args.eval_every_epochs and epoch % args.eval_every_epochs == 0:
                if rank == 0:
                    eval_metrics = greedy_evaluate_selected(epoch, step)
                    if wandb_run:
                        wandb_run.log(eval_metrics, step=step)
                if world_size > 1:
                    dist.barrier()
    final_checkpoint = args.output_dir / f"checkpoint-{step}.pt"
    if world_size > 1 or not final_checkpoint.exists():
        save_checkpoint(final_checkpoint, step=step, epoch=epoch)
    save_checkpoint(args.output_dir / "relay_final.pt", step=step, epoch=epoch)
    if wandb_run:
        wandb_run.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

