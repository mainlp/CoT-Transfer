#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/zebralogic}"
PRIVATE_SPLIT="${PRIVATE_SPLIT:-test}"
SELECTED_SIZES="${SELECTED_SIZES:-medium,large}"
DECODE_MODE="${DECODE_MODE:-config}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-2048}"
SOURCE_FIELD="${SOURCE_FIELD:-continued_reasoning}"
SOURCE_FORMAT="${SOURCE_FORMAT:-auto}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
SAMPLE_PREFIX="${SAMPLE_PREFIX:-sample}"
START_SAMPLE_IDX="${START_SAMPLE_IDX:-1}"
END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"
EXPECTED_EXPERIMENT_COUNT="${EXPECTED_EXPERIMENT_COUNT:-12}"
START_TASK_IDX="${START_TASK_IDX:-1}"
END_TASK_IDX="${END_TASK_IDX:-${EXPECTED_EXPERIMENT_COUNT}}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

build_size_tag() {
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "all"
    return
  fi
  echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]'
}

SIZE_TAG="$(build_size_tag)"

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

TASK_MODEL_NAMES=()
TASK_SOURCE_RESULTS_PATHS=()

for RECEIVER_MODEL_NAME in "${RECEIVER_MODELS[@]}"; do
  RECEIVER_LABEL="${RECEIVER_MODEL_NAME##*/}"
  for PROVIDER_LABEL in "${PROVIDER_LABELS[@]}"; do
    if [[ "$SELECTED_SIZES" == "all" ]]; then
      SOURCE_RESULTS_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_zebralogic_progressive_prefill_continue_from_${PROVIDER_LABEL}.json"
    else
      SOURCE_RESULTS_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_zebralogic_progressive_prefill_continue_from_${PROVIDER_LABEL}_selected_sizes_${SIZE_TAG}.json"
    fi
    if [[ ! -f "$SOURCE_RESULTS_PATH" ]]; then
      echo "skip task receiver=${RECEIVER_LABEL} provider=${PROVIDER_LABEL}: missing source results file: $SOURCE_RESULTS_PATH" >&2
      continue
    fi
    TASK_MODEL_NAMES+=("$RECEIVER_MODEL_NAME")
    TASK_SOURCE_RESULTS_PATHS+=("$SOURCE_RESULTS_PATH")
  done
done

EXPECTED_FROM_GRID_COUNT=$((${#RECEIVER_MODELS[@]} * ${#PROVIDER_LABELS[@]}))
if [[ "$EXPECTED_EXPERIMENT_COUNT" -ne "$EXPECTED_FROM_GRID_COUNT" ]]; then
  echo "Configured EXPECTED_EXPERIMENT_COUNT=${EXPECTED_EXPERIMENT_COUNT}, but fixed task grid requires ${EXPECTED_FROM_GRID_COUNT}." >&2
  exit 1
fi

if [[ ${#TASK_SOURCE_RESULTS_PATHS[@]} -ne "$EXPECTED_FROM_GRID_COUNT" ]]; then
  echo "Expected ${EXPECTED_EXPERIMENT_COUNT} continue-source experiments, but found ${#TASK_SOURCE_RESULTS_PATHS[@]}." >&2
  echo "Some fixed provider->receiver source files are missing." >&2
  exit 1
fi

echo "Discovered ${#TASK_SOURCE_RESULTS_PATHS[@]} continue-source experiments."

if (( START_TASK_IDX < 1 || END_TASK_IDX < START_TASK_IDX || END_TASK_IDX > ${#TASK_SOURCE_RESULTS_PATHS[@]} )); then
  echo "Invalid task range: START_TASK_IDX=${START_TASK_IDX}, END_TASK_IDX=${END_TASK_IDX}, total=${#TASK_SOURCE_RESULTS_PATHS[@]}." >&2
  exit 1
fi

echo "Running task range: ${START_TASK_IDX}-${END_TASK_IDX} (1-based, inclusive)."

for task_idx in "${!TASK_SOURCE_RESULTS_PATHS[@]}"; do
  task_num=$((task_idx + 1))
  if (( task_num < START_TASK_IDX || task_num > END_TASK_IDX )); then
    continue
  fi
  MODEL_NAME="${TASK_MODEL_NAMES[$task_idx]}"
  MODEL_LABEL="${MODEL_NAME##*/}"
  SOURCE_RESULTS_PATH="${TASK_SOURCE_RESULTS_PATHS[$task_idx]}"
    if [[ "$SELECTED_SIZES" == "all" ]]; then
      RECEIVER_FORCE_FULL_RESULTS_PATH="${SAVE_ROOT}/${MODEL_LABEL}/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_${SAMPLE_RANGE_SUFFIX}.json"
    else
      RECEIVER_FORCE_FULL_RESULTS_PATH="${SAVE_ROOT}/${MODEL_LABEL}/${MODEL_LABEL}_vllm_zebralogic_prefill_from_full_force_answer_selected_sizes_${SIZE_TAG}_${SAMPLE_RANGE_SUFFIX}.json"
    fi
    OUTPUT_PATH="${SOURCE_RESULTS_PATH%.json}"
    OUTPUT_PATH="${OUTPUT_PATH/_progressive_prefill_continue_/_progressive_prefill_force_answer_from_continue_}"
    if [[ "$OUTPUT_PATH" == *_continue ]]; then
      OUTPUT_PATH="${OUTPUT_PATH%_continue}_${SAMPLE_RANGE_SUFFIX}.json"
    else
      OUTPUT_PATH="${OUTPUT_PATH}_${SAMPLE_RANGE_SUFFIX}.json"
    fi
    SUMMARY_PATH="${OUTPUT_PATH%.json}_summary.txt"

    # The gpt-oss provider continue-source jobs were previously produced with
    # the provider format instead of the receiver continuation format.  Do not
    # silently skip those stale outputs under the default skip-existing mode.
    if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && "$SOURCE_RESULTS_PATH" != *"_from_gpt-oss-20b"* && -f "$OUTPUT_PATH" ]]; then
      echo "skip existing output: ${OUTPUT_PATH}"
      continue
    fi

    echo "[force_from_continue] model=${MODEL_LABEL} source=${SOURCE_RESULTS_PATH} num_samples=${NUM_SAMPLES} sample_idx_offset=${SAMPLE_IDX_OFFSET}"
    CMD=(
      "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/zebralogic_vllm_force_answer_from_continue.py"
      --model "$MODEL_NAME"
      --config "$CONFIG_PATH"
      --decode-mode "$DECODE_MODE"
      --private_split "$PRIVATE_SPLIT"
      --force-answer-max-tokens "$FORCE_ANSWER_MAX_TOKENS"
      --source-results-path "$SOURCE_RESULTS_PATH"
      --source-field "$SOURCE_FIELD"
      --source-format "$SOURCE_FORMAT"
      --num-samples "$NUM_SAMPLES"
      --sample-idx-offset "$SAMPLE_IDX_OFFSET"
      --receiver-force-full-results-path "$RECEIVER_FORCE_FULL_RESULTS_PATH"
      --output-path "$OUTPUT_PATH"
      --summary-output-path "$SUMMARY_PATH"
      "$PREFIX_CACHING_FLAG"
    )

    if [[ "$MODEL_LABEL" == "gpt-oss-20b" ]]; then
      CMD+=(--reasoning_effort "$REASONING_EFFORT")
    fi

    CUDA_VISIBLE_DEVICES="$GPU_ID" "${CMD[@]}"
done

echo "completed all models force_answer_from_continue"
