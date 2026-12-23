#!/usr/bin/env bash
# Shared body for the two fresh-rank32, one-GPU Relay3 sbatch jobs.
set -euo pipefail

REPO="$HOME/VLM_adaptation"
TRAIN="$REPO/Training_scripts/GRPO_relay/relay3_continuous/train.py"
INITIALIZE="$REPO/Training_scripts/GRPO_relay/initialize_lora_adapter.py"
INFER="$REPO/Evaluation_scripts/checkpoint_eval/infer.py"
SCORE="$REPO/Evaluation_scripts/checkpoint_eval/evaluate.py"
TRAIN_DATA="${TRAIN_DATA:?Set TRAIN_DATA in the sbatch wrapper}"
RUN_LABEL="${RUN_LABEL:?Set RUN_LABEL in the sbatch wrapper}"
MAPWISE_TEST="$REPO/Datasets/Processed_Mapwise/Test/mapwise_grpo_test_400.json"
MAPVERSE_TEST="$REPO/Datasets/Subset_MapVerse/Train_Test/MapVerse_test_2000.json"
MAPWISE_IMAGES="$REPO/Datasets/mapwise-dataset"
MAPVERSE_IMAGES="$HOME/MapVerse/data/imgs"
SIF="$SCRATCH/containers/ablationgrpo.sif"
MODEL="Qwen/Qwen3-VL-8B-Thinking"
NUM_RELAY_TOKENS="${NUM_RELAY_TOKENS:-8}"
RELAY_LEARNING_RATE="${RELAY_LEARNING_RATE:-0.002}"
ADAPTER_LEARNING_RATE="${ADAPTER_LEARNING_RATE:-0.000005}"
ADAPTER_TRAIN_SCOPE="${ADAPTER_TRAIN_SCOPE:-all}"
RUN_ID="relay3_${RUN_LABEL}_fresh_rank32_continuous_r${NUM_RELAY_TOKENS}_1gpu_${SLURM_JOB_ID}"
RUN_DIR="$SCRATCH/thesis/runs/$RUN_ID"
INIT_ADAPTER="$RUN_DIR/initial_adapter_rank32"

for required in "$TRAIN" "$INITIALIZE" "$INFER" "$SCORE" "$TRAIN_DATA" \
  "$MAPWISE_TEST" "$MAPVERSE_TEST" "$SIF"; do
  test -f "$required" || { echo "Missing required file: $required" >&2; exit 2; }
done
for images in "$MAPWISE_IMAGES" "$MAPVERSE_IMAGES"; do
  test -d "$images" || { echo "Missing image root: $images" >&2; exit 2; }
done
case "$NUM_RELAY_TOKENS" in
  ''|*[!0-9]*) echo "NUM_RELAY_TOKENS must be a positive integer" >&2; exit 2 ;;
  0) echo "NUM_RELAY_TOKENS must be positive" >&2; exit 2 ;;
esac
case "$ADAPTER_TRAIN_SCOPE" in
  all|merger_only) ;;
  *) echo "ADAPTER_TRAIN_SCOPE must be all or merger_only" >&2; exit 2 ;;
esac

mkdir -p "$RUN_DIR/wandb" "$SCRATCH/thesis/logs" \
  "$SCRATCH/thesis/cache/huggingface" "$SCRATCH/thesis/cache/tmp" \
  "$SCRATCH/thesis/cache/wandb" "$SCRATCH/thesis/cache/wandb-data"

CONTAINER=(
  apptainer exec --nv --bind "$SCRATCH:$SCRATCH" --bind "$HOME:$HOME"
  --env HF_HOME="$SCRATCH/thesis/cache/huggingface"
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
  --env TMPDIR="$SCRATCH/thesis/cache/tmp"
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  --env GRPO_LOG_ROLLOUT_PROGRESS=1
  --env WANDB_PROJECT=MapQA-Relay-Continuous
  --env WANDB_RUN_ID="$RUN_ID" --env WANDB_RESUME=never --env WANDB_MODE=online
  --env WANDB_DIR="$RUN_DIR/wandb"
  --env WANDB_CACHE_DIR="$SCRATCH/thesis/cache/wandb"
  --env WANDB_DATA_DIR="$SCRATCH/thesis/cache/wandb-data"
  "$SIF"
)

echo "RUN_ID=$RUN_ID"
echo "RUN_DIR=$RUN_DIR"
echo "TRAIN_DATA=$TRAIN_DATA"
echo "Fresh rank-32 LoRA; Relay3 dynamic append; R=$NUM_RELAY_TOKENS"
echo "Continuous reward; relay LR=$RELAY_LEARNING_RATE adapter LR=$ADAPTER_LEARNING_RATE scope=$ADAPTER_TRAIN_SCOPE"

srun "${CONTAINER[@]}" python -u "$INITIALIZE" \
  --model "$MODEL" --output "$INIT_ADAPTER" --rank 32 --seed 1234
test -f "$INIT_ADAPTER/fresh_initialization.json" || {
  echo "Fresh adapter manifest missing" >&2; exit 2;
}

srun "${CONTAINER[@]}" torchrun --standalone --nnodes=1 --nproc_per_node=1 "$TRAIN" \
  --dataset "$TRAIN_DATA" --mapverse-root "$MAPVERSE_IMAGES" \
  --mapwise-root "$MAPWISE_IMAGES" \
  --adapter "$INIT_ADAPTER" --expected-adapter-rank 32 --output-dir "$RUN_DIR" \
  --num-relay-tokens "$NUM_RELAY_TOKENS" --relay-visible-scope image_question \
  --relay-init xavier_normal \
  --max-steps 6000 --group-size 4 --questions-per-update 4 \
  --max-new-tokens 500 --max-pixels 1000000 \
  --learning-rate "$RELAY_LEARNING_RATE" \
  --adapter-learning-rate "$ADAPTER_LEARNING_RATE" --adapter-weight-decay 0.1 \
  --adapter-train-scope "$ADAPTER_TRAIN_SCOPE" \
  --clip-ratio 0.2 --num-policy-updates 2 --off-policy-mask-threshold 0.02 \
  --lr-scheduler-type constant_then_cosine --decay-start-step 3000 \
  --decay-final-factor 0.6 --save-steps 500 --seed 1234 \
  --wandb-project MapQA-Relay-Continuous --wandb-run-name "$RUN_ID" --wandb-mode online

for step in 3000 6000; do
  test -f "$RUN_DIR/checkpoint-${step}.pt" || {
    echo "Missing Relay3 checkpoint $step" >&2; exit 2;
  }
  test -f "$RUN_DIR/checkpoint-${step}/adapter_config.json" || {
    echo "Missing trained adapter at checkpoint $step" >&2; exit 2;
  }
done

# The checkpoint_eval protocol generates predictions separately from scoring.
# It uses each checkpoint's matching LoRA and Relay3 bank.
for dataset in mapwise mapverse; do
  if [[ "$dataset" == mapwise ]]; then
    gold="$MAPWISE_TEST"
    images="$MAPWISE_IMAGES"
  else
    gold="$MAPVERSE_TEST"
    images="$MAPVERSE_IMAGES"
  fi
  for step in 3000 6000; do
    checkpoint="$RUN_DIR/checkpoint-${step}.pt"
    output="$RUN_DIR/checkpoint_eval/$dataset/checkpoint-${step}"
    mkdir -p "$output"
    echo "EVALUATE $dataset checkpoint-$step"
    srun "${CONTAINER[@]}" python -u "$INFER" \
      --dataset "$dataset" --gold "$gold" --image-root "$images" \
      --model "$MODEL" --checkpoint "$checkpoint" \
      --backend-module checkpoint_eval.loaders.relay \
      --output "$output/predictions.jsonl" --max-new-tokens 10000 \
      --max-pixels 1000000 --thinking-mode auto --resume --fail-on-error
    srun "${CONTAINER[@]}" python -u "$SCORE" \
      --dataset "$dataset" --gold "$gold" \
      --predictions "$output/predictions.jsonl" --output "$output/report.json"
  done
done

echo "TRAIN AND FOUR CHECKPOINT EVALUATIONS COMPLETE RUN_DIR=$RUN_DIR"
