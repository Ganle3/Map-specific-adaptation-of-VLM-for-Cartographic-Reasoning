#!/bin/bash
# Submit on Euler after the code, data, image trees, and model weights are present:
#   sbatch --array=0-11%2 Evaluation_scripts/checkpoint_eval/jobs/original_models_three_datasets.sbatch
# Array index = model index * 3 + dataset index. Re-submit a failed index with --array=N.
# QWEN_THINKING, QWEN_INSTRUCT, MINISTRAL3, GEMMA4, and JUDGE may override model paths.
# Results are resumable, but a failed sample is never silently scored as wrong.
#SBATCH --account=es_ikg
#SBATCH --partition=gpupr.120
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=120:00:00
#SBATCH --job-name=original-vlm-eval
#SBATCH --array=0-11%2

set -euo pipefail

REPO="$HOME/VLM_adaptation"
SIF="$SCRATCH/containers/ablationgrpo.sif"
EVAL="$REPO/Evaluation_scripts/checkpoint_eval"
ROOT="${EVAL_OUTPUT_ROOT:-$SCRATCH/thesis/benchmarks/original_models_three_datasets}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
if [[ -n "$EVAL_LIMIT" ]]; then
  [[ "$EVAL_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "EVAL_LIMIT must be a positive integer" >&2; exit 2; }
  ROOT="$ROOT/smoke_$EVAL_LIMIT"
fi
MODEL_ROOT="$SCRATCH/thesis/models/mapwise_external_baselines"
JUDGE="${JUDGE:-$SCRATCH/models/Ministral-8B-Instruct-2410}"

INDEX="${SLURM_ARRAY_TASK_ID:?Submit this script with sbatch --array=0-11%2}"
(( INDEX >= 0 && INDEX < 12 )) || { echo "Array index must be 0..11" >&2; exit 2; }
MODEL_INDEX=$((INDEX / 3))
DATASET_INDEX=$((INDEX % 3))

MODELS=(
  "${QWEN_THINKING:-Qwen/Qwen3-VL-8B-Thinking}"
  "${QWEN_INSTRUCT:-Qwen/Qwen3-VL-8B-Instruct}"
  "${MINISTRAL3:-$MODEL_ROOT/Ministral-3-8B-Reasoning-2512}"
  "${GEMMA4:-$MODEL_ROOT/gemma-4-E4B-it}"
)
NAMES=(qwen3_vl_8b_thinking qwen3_vl_8b_instruct ministral_3_8b_reasoning gemma_4_e4b_it)
DATASETS=(mapwise mapverse frieda)
GOLDS=(
  "$REPO/Datasets/Processed_Mapwise/Test/mapwise_grpo_test_600.json"
  "$REPO/Datasets/Subset_MapVerse/Train_Test/MapVerse_test_2000.json"
  "$REPO/Datasets/Processed_FRIEDA/frieda_q_bank_500_ability_annotated.json"
)
IMAGES=(
  "$REPO/Datasets/mapwise-dataset"
  "$HOME/MapVerse/data/imgs"
  "$REPO/Datasets/FRIEDA/images"
)

MODEL="${MODELS[$MODEL_INDEX]}"
NAME="${NAMES[$MODEL_INDEX]}"
DATASET="${DATASETS[$DATASET_INDEX]}"
GOLD="${GOLDS[$DATASET_INDEX]}"
IMAGE_ROOT="${IMAGES[$DATASET_INDEX]}"
BACKEND="checkpoint_eval.loaders.adapter_only"
THINKING="auto"
TOKENS=2048
if (( MODEL_INDEX == 0 || MODEL_INDEX == 2 )); then TOKENS=10000; fi
if (( MODEL_INDEX == 2 )); then BACKEND="checkpoint_eval.loaders.ministral3"; fi
if (( MODEL_INDEX == 3 )); then THINKING="off"; fi

for path in "$SIF" "$EVAL/infer.py" "$EVAL/evaluate.py" "$GOLD" "$IMAGE_ROOT"; do
  test -e "$path" || { echo "Missing required path: $path" >&2; exit 2; }
done
if [[ "$MODEL" == /* ]]; then
  test -f "$MODEL/config.json" || { echo "Missing model weights: $MODEL" >&2; exit 2; }
fi
if [[ "$DATASET" == frieda ]]; then
  test -f "$JUDGE/config.json" || { echo "Missing FRIEDA judge: $JUDGE" >&2; exit 2; }
fi

OUT="$ROOT/$NAME/$DATASET"
mkdir -p "$OUT" "$SCRATCH/thesis/cache/huggingface" "$SCRATCH/thesis/cache/tmp"
CONTAINER=(apptainer exec --nv --bind "$SCRATCH:$SCRATCH" --bind "$HOME:$HOME"
  --env HF_HOME="$SCRATCH/thesis/cache/huggingface"
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
  --env TMPDIR="$SCRATCH/thesis/cache/tmp"
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$SIF")

echo "Model=$MODEL; dataset=$DATASET; max_new_tokens=$TOKENS; precision=BF16; backend=$BACKEND"
echo "Prediction=$OUT/predictions.jsonl; report=$OUT/report.json"

SLICE_ARGS=()
if [[ -n "$EVAL_LIMIT" ]]; then SLICE_ARGS+=(--limit "$EVAL_LIMIT"); fi
srun "${CONTAINER[@]}" python -u "$EVAL/infer.py" \
  --dataset "$DATASET" --gold "$GOLD" --image-root "$IMAGE_ROOT" \
  --model "$MODEL" --backend-module "$BACKEND" \
  --max-new-tokens "$TOKENS" --thinking-mode "$THINKING" --no-4bit \
  --output "$OUT/predictions.jsonl" --resume --fail-on-error "${SLICE_ARGS[@]}"

EVAL_ARGS=(--dataset "$DATASET" --gold "$GOLD"
  --predictions "$OUT/predictions.jsonl" --output "$OUT/report.json"
  "${SLICE_ARGS[@]}")
if [[ "$DATASET" == frieda ]]; then
  EVAL_ARGS+=(--judge-model "$JUDGE" --no-4bit)
fi
srun "${CONTAINER[@]}" python -u "$EVAL/evaluate.py" "${EVAL_ARGS[@]}"
echo "Complete: $OUT/report.json"
