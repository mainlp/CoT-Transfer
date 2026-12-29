#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/mmlu-pro}"
SELECTED_SUBJECTS="${SELECTED_SUBJECTS:-computer science}"
DECODE_MODE="${DECODE_MODE:-config}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-4}"
GPU_UTIL="${GPU_UTIL:-0.9}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
SAMPLE_PREFIX="${SAMPLE_PREFIX:-sample}"
START_SAMPLE_IDX="${START_SAMPLE_IDX:-1}"
END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

MODELS=(
  "Qwen/Qwen3-0.6B"
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-4B-Thinking-2507"
  "openai/gpt-oss-20b"
  "HuggingFaceTB/SmolLM3-3B"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
)

SUBJECT_LABEL="${SELECTED_SUBJECTS//,/-}"
SUBJECT_LABEL="${SUBJECT_LABEL// /_}"
SUBJECT_LABEL="${SUBJECT_LABEL//\//-}"

PREFIX_CACHING_FLAG="--enable-prefix-caching"
if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
  PREFIX_CACHING_FLAG="--no-enable-prefix-caching"
fi

if (( START_SAMPLE_IDX > END_SAMPLE_IDX )); then
  echo "Invalid range: START_SAMPLE_IDX=${START_SAMPLE_IDX} > END_SAMPLE_IDX=${END_SAMPLE_IDX}" >&2
  exit 1
fi

NUM_SAMPLES=$((END_SAMPLE_IDX - START_SAMPLE_IDX + 1))
SAMPLE_IDX_OFFSET=$((START_SAMPLE_IDX - 1))
if (( START_SAMPLE_IDX == END_SAMPLE_IDX )); then
  SAMPLE_RANGE_SUFFIX="${SAMPLE_PREFIX}${START_SAMPLE_IDX}"
else
  SAMPLE_RANGE_SUFFIX="${SAMPLE_PREFIX}${START_SAMPLE_IDX}to${END_SAMPLE_IDX}"
fi

for MODEL_NAME in "${MODELS[@]}"; do
  MODEL_LABEL="${MODEL_NAME##*/}"
  SOURCE_RESULTS_PATH="${SAVE_ROOT}/${MODEL_LABEL}/${MODEL_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}.json"
  OUTPUT_PATH="${SAVE_ROOT}/${MODEL_LABEL}/${MODEL_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}_force_answer_from_full_${SAMPLE_RANGE_SUFFIX}.json"

  if [[ ! -f "$SOURCE_RESULTS_PATH" ]]; then
    echo "skip model=${MODEL_LABEL}: missing source results file: $SOURCE_RESULTS_PATH" >&2
    continue
  fi

  if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$OUTPUT_PATH" ]]; then
    echo "skip existing output: ${OUTPUT_PATH}"
    continue
  fi

  echo "running model=${MODEL_LABEL} source=${SOURCE_RESULTS_PATH} num_samples=${NUM_SAMPLES} sample_idx_offset=${SAMPLE_IDX_OFFSET}"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/mmlu_vllm_force_answer_from_full.py" \
    --model "$MODEL_NAME" \
    --config "$CONFIG_PATH" \
    --decode-mode "$DECODE_MODE" \
    --gpu_util "$GPU_UTIL" \
    --max-tokens "$FORCE_ANSWER_MAX_TOKENS" \
    --num-samples "$NUM_SAMPLES" \
    --sample-idx-offset "$SAMPLE_IDX_OFFSET" \
    --source-results-path "$SOURCE_RESULTS_PATH" \
    --output-path "$OUTPUT_PATH" \
    "$PREFIX_CACHING_FLAG"
done

echo "completed all models force_answer_from_full"
