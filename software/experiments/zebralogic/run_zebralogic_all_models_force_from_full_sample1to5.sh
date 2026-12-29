#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
SPLIT="${SPLIT:-test}"
PRIVATE_SPLIT="${PRIVATE_SPLIT:-$SPLIT}"
SELECTED_SIZES="${SELECTED_SIZES:-medium,large}"
DECODE_MODE="${DECODE_MODE:-config}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-2048}"
SOURCE_FIELD="${SOURCE_FIELD:-model_output}"
SOURCE_FORMAT="${SOURCE_FORMAT:-auto}"
SOURCE_RESULTS_PATH_OVERRIDE="${SOURCE_RESULTS_PATH:-}"
SAMPLE_PREFIX="${SAMPLE_PREFIX:-sample}"
START_SAMPLE_IDX="${START_SAMPLE_IDX:-1}"
END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

build_size_tag() {
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "all"
    return
  fi
  echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]'
}

SIZE_TAG="$(build_size_tag)"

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

MODELS=(
  "Qwen/Qwen3-0.6B"
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-4B-Thinking-2507"
  "openai/gpt-oss-20b"
  "HuggingFaceTB/SmolLM3-3B"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
)

for MODEL_NAME in "${MODELS[@]}"; do
  MODEL_LABEL="${MODEL_NAME##*/}"
  RUN_DIR="$ROOT_DIR/runs/zebralogic/$MODEL_LABEL"
  mkdir -p "$RUN_DIR"

  if [[ -n "$SOURCE_RESULTS_PATH_OVERRIDE" ]]; then
    SOURCE_RESULTS_PATH="$SOURCE_RESULTS_PATH_OVERRIDE"
  else
    SOURCE_RESULTS_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_results.json"
    if [[ "$SELECTED_SIZES" != "all" ]]; then
      CANDIDATE_SOURCE="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_results_selected_sizes_${SIZE_TAG}.json"
      if [[ -f "$CANDIDATE_SOURCE" ]]; then
        SOURCE_RESULTS_PATH="$CANDIDATE_SOURCE"
      fi
    fi
  fi

  if [[ "$SELECTED_SIZES" == "all" ]]; then
    OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_${SAMPLE_RANGE_SUFFIX}.json"
    SUMMARY_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_${SAMPLE_RANGE_SUFFIX}_summary.txt"
  else
    OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_selected_sizes_${SIZE_TAG}_${SAMPLE_RANGE_SUFFIX}.json"
    SUMMARY_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_selected_sizes_${SIZE_TAG}_${SAMPLE_RANGE_SUFFIX}_summary.txt"
  fi

  if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$OUTPUT_PATH" ]]; then
    echo "skip existing output: ${OUTPUT_PATH}"
    continue
  fi

  echo "[force_from_full] model=$MODEL_NAME gpu=$GPU_ID source=$SOURCE_RESULTS_PATH num_samples=${NUM_SAMPLES} sample_idx_offset=${SAMPLE_IDX_OFFSET}"

  CMD=(
    "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/zebralogic_vllm_force_answer_from_full.py"
    --model "$MODEL_NAME"
    --config "$CONFIG_PATH"
    --decode-mode "$DECODE_MODE"
    --split "$SPLIT"
    --private_split "$PRIVATE_SPLIT"
    --selected_sizes "$SELECTED_SIZES"
    --force-answer-max-tokens "$FORCE_ANSWER_MAX_TOKENS"
    --source-results-path "$SOURCE_RESULTS_PATH"
    --source-field "$SOURCE_FIELD"
    --source-format "$SOURCE_FORMAT"
    --num-samples "$NUM_SAMPLES"
    --sample-idx-offset "$SAMPLE_IDX_OFFSET"
    --output-path "$OUTPUT_PATH"
    --summary-output-path "$SUMMARY_PATH"
  )

  if [[ "$MODEL_LABEL" == "gpt-oss-20b" ]]; then
    CMD+=(--reasoning_effort "$REASONING_EFFORT")
  fi

  CUDA_VISIBLE_DEVICES="$GPU_ID" "${CMD[@]}"
done

echo "completed all models force_answer_from_full"
