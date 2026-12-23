#!/usr/bin/env bash
# Submit from an sbatch allocation with GPU resources; configuration is via env.
set -euo pipefail

repo="${VLM_ROOT:-$HOME/VLM_adaptation}"
train="$repo/Training_scripts/GRPO_relay/relay3_continuous/train.py"
evaluate="$repo/Training_scripts/GRPO_relay/Image_question_CoT_shared_relay/evaluate.py"
dataset="${TRAIN_DATASET:-$repo/Datasets/Processed_Mapwise/mapwise_filtered_1058.json}"
mapwise_test="${MAPWISE_TEST:-$repo/Datasets/Processed_Mapwise/Test/mapwise_grpo_test_400.json}"
mapverse_test="${MAPVERSE_TEST:-$repo/Datasets/Subset_MapVerse/scaling_1500/MapVerse_test_600_quality_screened.json}"
mapwise_images="${MAPWISE_IMAGES:-$repo/Datasets/mapwise-dataset}"
mapverse_images="${MAPVERSE_IMAGES:-$HOME/MapVerse/data/imgs}"
adapter="${SOURCE_ADAPTER:?Set SOURCE_ADAPTER to an existing PEFT adapter}"
output="${RUN_DIR:?Set RUN_DIR to a new output directory}"
num_relays="${NUM_RELAY_TOKENS:-2}"
relay_lr="${RELAY_LEARNING_RATE:-0.002}"
adapter_lr="${ADAPTER_LEARNING_RATE:-0.000005}"
max_steps="${MAX_STEPS:-4000}"
reward_scope="${RELAY_VISIBLE_SCOPE:-image_question}"
wandb_mode="${WANDB_MODE:-online}"
wandb_project="${WANDB_PROJECT:-MapQA-Relay-Continuous}"
run_name="${WANDB_RUN_NAME:-relay3-continuous-r${num_relays}-${SLURM_JOB_ID:-local}}"

for required in "$train" "$evaluate" "$dataset" "$adapter/adapter_config.json"; do
  test -f "$required" || { echo "Missing required file: $required" >&2; exit 2; }
done
test -d "$mapwise_images" && test -d "$mapverse_images" || {
  echo "MapWise or MapVerse image directory is missing" >&2; exit 2;
}

runner=("${PYTHON_BIN:-python}" -u)
if [[ -n "${CONTAINER_SIF:-}" ]]; then
  runner=(apptainer exec --nv --bind "$HOME:$HOME" --bind "${SCRATCH:?}:$SCRATCH" "$CONTAINER_SIF" python -u)
fi
mkdir -p "$output"
train_args=(
  --dataset "$dataset" --mapverse-root "$mapverse_images" --mapwise-root "$mapwise_images"
  --adapter "$adapter" --output-dir "$output"
  --num-relay-tokens "$num_relays" --learning-rate "$relay_lr"
  --adapter-learning-rate "$adapter_lr" --adapter-weight-decay "${ADAPTER_WEIGHT_DECAY:-0.1}"
  --relay-visible-scope "$reward_scope"
  --max-steps "$max_steps" --group-size "${GROUP_SIZE:-4}"
  --questions-per-update "${QUESTIONS_PER_UPDATE:-4}"
  --max-new-tokens "${MAX_NEW_TOKENS:-500}" --max-pixels "${MAX_PIXELS:-1000000}"
  --clip-ratio 0.2 --num-policy-updates 2 --off-policy-mask-threshold 0.02
  --save-steps "${SAVE_STEPS:-1000}" --seed "${SEED:-1234}"
  --wandb-project "$wandb_project" --wandb-run-name "$run_name" --wandb-mode "$wandb_mode"
)
if [[ "${RELAY_ONLY:-0}" == 1 ]]; then train_args+=(--relay-only); fi
if [[ -n "${EXPECTED_ADAPTER_RANK:-}" ]]; then
  train_args+=(--expected-adapter-rank "$EXPECTED_ADAPTER_RANK")
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  train_args+=(--resume-from-checkpoint "$RESUME_CHECKPOINT")
fi
echo "Training $run_name: R=$num_relays relay_lr=$relay_lr adapter_lr=$adapter_lr reward=continuous"
"${runner[@]}" "$train" "${train_args[@]}"

if [[ "${RUN_EVALUATION:-1}" == 1 ]]; then
  for test_dataset in "$mapwise_test" "$mapverse_test"; do
    test -f "$test_dataset" || { echo "Missing test dataset: $test_dataset" >&2; exit 2; }
  done
  common=(--mapverse-root "$mapverse_images" --mapwise-root "$mapwise_images"
          --adapter "$adapter" --run-dir "$output"
          --num-relay-tokens "$num_relays" --relay-layer-mode continuous
          --relay-visible-scope "$reward_scope" --correctness-reward-mode continuous
          --max-new-tokens "${MAX_NEW_TOKENS:-500}" --max-pixels "${MAX_PIXELS:-1000000}")
  "${runner[@]}" "$evaluate" --dataset "$mapwise_test" "${common[@]}" \
    --checkpoint-steps 0 "$max_steps" --output-subdir evaluation_mapwise_continuous
  "${runner[@]}" "$evaluate" --dataset "$mapverse_test" "${common[@]}" \
    --checkpoint-steps 0 "$max_steps" --output-subdir evaluation_mapverse_continuous
fi
