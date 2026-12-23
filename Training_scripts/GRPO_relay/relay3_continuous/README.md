# Relay3 with continuous GRPO rewards

`train.py` fixes the existing scheme-3 dynamic relay placement and selects
`--correctness-reward-mode continuous`. At each decoding step, the current
language embedding `x_t` is concatenated with `R` shared learned vectors before
the decoder. The relay vectors are temporary: they can read image and question
positions, and `x_t` can read their same-step states. The training replay uses
the same `[x_t, r_1, ..., r_R]` layout and attention mask. No new token IDs are
added to the tokenizer.

The reward path is `train_core.py` → `data.evaluate_answer()` →
`Evaluation_scripts/scoring/answer_type_rewards.score_training_record()`.
It supplies answer-type partial scores where defined. Binary questions remain
exact-match because their answer space is categorical. The GRPO loss itself and
the existing rollout truncation rule are unchanged.

## Local run

From the repository root:

```powershell
& .\VLM_adaptation\Training_scripts\GRPO_relay\relay3_continuous\run_local.ps1 `
  -NumRelayTokens 8 -RelayLearningRate 0.002 -AdapterLearningRate 0.000005 `
  -MaxSteps 4000 -WandbMode offline
```

The script defaults to MapWise filtered 1058, the local MapVerse checkpoint-2500
adapter, and `Training_outputs/GRPO_relay/relay3_continuous_rR`. Set `-Dataset`,
`-Adapter`, `-OutputDir`, or `-Python` to use other files. `-ExtraArgs` passes
additional arguments to `train_core.py`; use `-ShowCommand` to inspect the
complete invocation without starting training. `-RelayOnly` freezes the adapter
and updates only the relay bank. For joint training, relay and LoRA have separate
AdamW parameter groups and learning rates; both follow the same optional
scheduler factor. `-NumRelayTokens` maps to `--num-relay-tokens` and is recorded
in every checkpoint.

## Euler run

Submit `run_euler.sh` from an existing GPU sbatch allocation. Required
environment variables are `SOURCE_ADAPTER` and `RUN_DIR`. Set `CONTAINER_SIF`
to run in an Apptainer image; otherwise set `PYTHON_BIN` or use `python`.
`VLM_ROOT`, `TRAIN_DATASET`, `MAPWISE_IMAGES`, `MAPVERSE_IMAGES`, `MAPWISE_TEST`,
and `MAPVERSE_TEST` override the repository defaults. The main experiment
controls are `NUM_RELAY_TOKENS`, `RELAY_LEARNING_RATE`,
`ADAPTER_LEARNING_RATE`, `MAX_STEPS`, `RELAY_VISIBLE_SCOPE`, and `RELAY_ONLY=1`.
`RUN_EVALUATION=0` skips the two test evaluations. Keep `SOURCE_ADAPTER` fixed
across comparable runs; for resume, set it to the PEFT directory beside the
checkpoint and set `RESUME_CHECKPOINT` to its `.pt` file.

The script evaluates step 0 and the final step with the **continuous** scoring
mode. The generated `responses.jsonl` and answer-type summaries include both
continuous correctness and strict exact match.

### Two fresh rank-32, 6000-step jobs

These sbatch wrappers use `run_fresh_6000_euler.sh` and create separate adapters
with `initialize_lora_adapter.py` (LoRA A initialized, LoRA B zero; no source
weights). They train the Relay3 dynamic append policy with **eight** Xavier-initialized
relay vectors by default. `NUM_RELAY_TOKENS`, `RELAY_LEARNING_RATE`,
`ADAPTER_LEARNING_RATE`, and `ADAPTER_TRAIN_SCOPE` can be set via
`sbatch --export=ALL,...`.

- `Euler_results/VisionLoRA/debug50/jobs/train_relay3_mapverse8000_fresh_rank32_continuous_6000_1gpu_4090.sbatch`
  trains on `MapVerse_train_8000.json`.
- `Euler_results/VisionLoRA/debug50/jobs/train_relay3_mapwise2131_fresh_rank32_continuous_6000_1gpu_4090.sbatch`
  trains on `mapwise_grpo_train_2131.json`.

Each job saves every 500 steps, then runs `checkpoint_eval/infer.py` and
`checkpoint_eval/evaluate.py` for checkpoints 3000 and 6000 on MapWise test 400
and MapVerse test 2000. Training uses continuous rewards from `scoring`;
`checkpoint_eval` applies its own held-out evaluation protocol. Reports are
written under `RUN_DIR/checkpoint_eval/{mapwise,mapverse}/checkpoint-{3000,6000}`.

The default relay learning rate is `2e-3`, while the adapter learning rate is
`5e-6` (a 400:1 ratio). They are separate AdamW parameter groups. A larger
ratio alone does not prove that ability moved into relay tokens: compare the
trained checkpoint with relays disabled, and consider a matched
`ADAPTER_TRAIN_SCOPE=merger_only` run, which freezes language and ViT LoRA while
keeping visual merger LoRA trainable. `merger_only` changes the experimental
condition, so it is opt-in rather than part of the two default jobs.

## Analysis of visual and text interaction

Use matched data, seed, adapter, and rollout settings when comparing token
counts or learning rates. Useful controls are `-RelayOnly` (capacity confined
to the learned vectors), `-RelayVisibleScope image_only` (remove question
positions from the relay's prompt read), and the existing
`relay3_inference_ablation` variants (`relay_off`, `no_image_read`,
`no_current_x_read`, `static_relay`). The existing `relay3_visualization` and
`relay3_global_qk_analysis` scripts can inspect relay-to-image and
language-to-image attention for a trained checkpoint. A performance gain alone
does not establish that knowledge is stored in the relay vectors; paired
ablation and attention/state measurements are needed for that claim.
