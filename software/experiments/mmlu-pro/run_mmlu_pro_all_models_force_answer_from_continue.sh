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
NUM_STEPS="${NUM_STEPS:-10}"
SKIP_EXISTING_OUTPUT="${SKIP_EXISTING_OUTPUT:-true}"
EXPECTED_EXPERIMENT_COUNT="${EXPECTED_EXPERIMENT_COUNT:-12}"
SOURCE_SAMPLE_SUFFIX="${SOURCE_SAMPLE_SUFFIX:-sample1to5}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

PROVIDER_LABELS=(
  "Qwen3-4B"
  "Qwen3-4B-Thinking-2507"
  "gpt-oss-20b"
)

RECEIVER_MODELS=(
  "Qwen/Qwen3-0.6B"
  "Qwen/Qwen3-1.7B"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "HuggingFaceTB/SmolLM3-3B"
)

SUBJECT_LABEL="${SELECTED_SUBJECTS//,/-}"
SUBJECT_LABEL="${SUBJECT_LABEL// /_}"
SUBJECT_LABEL="${SUBJECT_LABEL//\//-}"

PREFIX_CACHING_FLAG="--enable-prefix-caching"
if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
  PREFIX_CACHING_FLAG="--no-enable-prefix-caching"
fi

EXPECTED_FROM_GRID_COUNT=$((${#RECEIVER_MODELS[@]} * ${#PROVIDER_LABELS[@]}))
if [[ "$EXPECTED_EXPERIMENT_COUNT" -ne "$EXPECTED_FROM_GRID_COUNT" ]]; then
  echo "Configured EXPECTED_EXPERIMENT_COUNT=${EXPECTED_EXPERIMENT_COUNT}, but fixed task grid requires ${EXPECTED_FROM_GRID_COUNT}." >&2
  exit 1
fi

TASK_MODEL_NAMES=()
TASK_SOURCE_RESULTS_PATHS=()
TASK_SELF_FORCE_RESULTS_PATHS=()
TASK_OUTPUT_PATHS=()

for RECEIVER_MODEL_NAME in "${RECEIVER_MODELS[@]}"; do
  RECEIVER_LABEL="${RECEIVER_MODEL_NAME##*/}"
  RECEIVER_SELF_FORCE_RESULTS_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}_prefill_progressive${NUM_STEPS}_from_${RECEIVER_LABEL}_force_answer_${SOURCE_SAMPLE_SUFFIX}.json"

  if [[ ! -f "$RECEIVER_SELF_FORCE_RESULTS_PATH" ]]; then
    echo "Missing receiver self force-answer file: ${RECEIVER_SELF_FORCE_RESULTS_PATH}" >&2
    exit 1
  fi

  for PROVIDER_LABEL in "${PROVIDER_LABELS[@]}"; do
    SOURCE_RESULTS_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}_prefill_progressive${NUM_STEPS}_from_${PROVIDER_LABEL}_continue_${SOURCE_SAMPLE_SUFFIX}.json"
    if [[ ! -f "$SOURCE_RESULTS_PATH" ]]; then
      echo "Missing continue source file: ${SOURCE_RESULTS_PATH}" >&2
      exit 1
    fi

    OUTPUT_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}_prefill_progressive${NUM_STEPS}_from_${PROVIDER_LABEL}_force_answer_from_continue_${SOURCE_SAMPLE_SUFFIX}.json"

    TASK_MODEL_NAMES+=("$RECEIVER_MODEL_NAME")
    TASK_SOURCE_RESULTS_PATHS+=("$SOURCE_RESULTS_PATH")
    TASK_SELF_FORCE_RESULTS_PATHS+=("$RECEIVER_SELF_FORCE_RESULTS_PATH")
    TASK_OUTPUT_PATHS+=("$OUTPUT_PATH")
  done
done

if [[ ${#TASK_SOURCE_RESULTS_PATHS[@]} -ne "$EXPECTED_EXPERIMENT_COUNT" ]]; then
  echo "Expected ${EXPECTED_EXPERIMENT_COUNT} tasks, found ${#TASK_SOURCE_RESULTS_PATHS[@]}." >&2
  exit 1
fi

echo "Launching ${#TASK_SOURCE_RESULTS_PATHS[@]} MMLU-Pro force_answer_from_continue tasks on GPU ${GPU_ID}"
echo "Subjects=${SELECTED_SUBJECTS} num_steps=${NUM_STEPS} source_sample_suffix=${SOURCE_SAMPLE_SUFFIX}"
echo "Mode=one force-answer run per continue sample"

for task_idx in "${!TASK_SOURCE_RESULTS_PATHS[@]}"; do
  MODEL_NAME="${TASK_MODEL_NAMES[$task_idx]}"
  MODEL_LABEL="${MODEL_NAME##*/}"
  SOURCE_RESULTS_PATH="${TASK_SOURCE_RESULTS_PATHS[$task_idx]}"
  RECEIVER_SELF_FORCE_RESULTS_PATH="${TASK_SELF_FORCE_RESULTS_PATHS[$task_idx]}"
  OUTPUT_PATH="${TASK_OUTPUT_PATHS[$task_idx]}"

  if [[ "$SKIP_EXISTING_OUTPUT" == "true" && -f "$OUTPUT_PATH" ]]; then
    echo "skip existing output: ${OUTPUT_PATH}"
    continue
  fi

  echo "running receiver=${MODEL_LABEL} source=${SOURCE_RESULTS_PATH}"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/mmlu_vllm_force_answer_from_continue.py" \
    --model "$MODEL_NAME" \
    --config "$CONFIG_PATH" \
    --decode-mode "$DECODE_MODE" \
    --gpu_util "$GPU_UTIL" \
    --max-tokens "$FORCE_ANSWER_MAX_TOKENS" \
    --num-samples 1 \
    --sample-idx-offset 0 \
    --source-results-path "$SOURCE_RESULTS_PATH" \
    --receiver-self-force-results-path "$RECEIVER_SELF_FORCE_RESULTS_PATH" \
    --output-path "$OUTPUT_PATH" \
    "$PREFIX_CACHING_FLAG"
done

echo "Completed ${#TASK_SOURCE_RESULTS_PATHS[@]} force_answer_from_continue tasks"
