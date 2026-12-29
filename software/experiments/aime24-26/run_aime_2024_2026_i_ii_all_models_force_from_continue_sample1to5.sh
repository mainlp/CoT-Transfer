#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
source "$SCRIPT_DIR/progressive_prefill_common.sh"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/aime24-26}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-8}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
NUM_STEPS="${NUM_STEPS:-10}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
SAMPLE_PREFIX="${SAMPLE_PREFIX:-sample}"
START_SAMPLE_IDX="${START_SAMPLE_IDX:-1}"
END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
FORCE_ANSWER_NUM_SAMPLES="${FORCE_ANSWER_NUM_SAMPLES:-}"
SOURCE_SAMPLE_SUFFIX="${SOURCE_SAMPLE_SUFFIX:-}"
PRESERVE_SOURCE_SAMPLE_IDX="${PRESERVE_SOURCE_SAMPLE_IDX:-false}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"
AUTO_RUN_MISSING_CONTINUE="${AUTO_RUN_MISSING_CONTINUE:-true}"
EXPECTED_EXPERIMENT_COUNT="${EXPECTED_EXPERIMENT_COUNT:-12}"
TASK_INDICES="${TASK_INDICES:-}"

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

PREFIX_CACHING_FLAG="--enable-prefix-caching"
if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
  PREFIX_CACHING_FLAG="--no-enable-prefix-caching"
fi

if (( START_SAMPLE_IDX > END_SAMPLE_IDX )); then
  echo "Invalid range: START_SAMPLE_IDX=${START_SAMPLE_IDX} > END_SAMPLE_IDX=${END_SAMPLE_IDX}" >&2
  exit 1
fi

RANGE_NUM_SAMPLES=$((END_SAMPLE_IDX - START_SAMPLE_IDX + 1))
SAMPLE_IDX_OFFSET=$((START_SAMPLE_IDX - 1))
if [[ -z "$FORCE_ANSWER_NUM_SAMPLES" ]]; then
  FORCE_ANSWER_NUM_SAMPLES="$RANGE_NUM_SAMPLES"
fi
if [[ "$PRESERVE_SOURCE_SAMPLE_IDX" == "true" && "$FORCE_ANSWER_NUM_SAMPLES" != "1" ]]; then
  echo "PRESERVE_SOURCE_SAMPLE_IDX=true requires FORCE_ANSWER_NUM_SAMPLES=1" >&2
  exit 1
fi
if (( START_SAMPLE_IDX == END_SAMPLE_IDX )); then
  SAMPLE_RANGE_SUFFIX="${SAMPLE_PREFIX}${START_SAMPLE_IDX}"
else
  SAMPLE_RANGE_SUFFIX="${SAMPLE_PREFIX}${START_SAMPLE_IDX}to${END_SAMPLE_IDX}"
fi

PRESERVE_SOURCE_SAMPLE_IDX_FLAG="--no-preserve-source-sample-idx"
if [[ "$PRESERVE_SOURCE_SAMPLE_IDX" == "true" ]]; then
  PRESERVE_SOURCE_SAMPLE_IDX_FLAG="--preserve-source-sample-idx"
fi

should_run_task() {
  local task_num="$1"
  local normalized_indices
  if [[ -z "$TASK_INDICES" ]]; then
    return 0
  fi
  normalized_indices=",${TASK_INDICES// /},"
  [[ "$normalized_indices" == *",$task_num,"* ]]
}

TASK_MODEL_NAMES=()
TASK_SOURCE_RESULTS_PATHS=()
TASK_NUMBERS=()

get_model_name() {
  local model_label="$1"
  case "$model_label" in
    "Qwen3-0.6B") echo "Qwen/Qwen3-0.6B" ;;
    "Qwen3-1.7B") echo "Qwen/Qwen3-1.7B" ;;
    "Qwen3-4B") echo "Qwen/Qwen3-4B" ;;
    "Qwen3-4B-Thinking-2507") echo "Qwen/Qwen3-4B-Thinking-2507" ;;
    "gpt-oss-20b") echo "openai/gpt-oss-20b" ;;
    "SmolLM3-3B") echo "HuggingFaceTB/SmolLM3-3B" ;;
    "DeepSeek-R1-Distill-Llama-8B") echo "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" ;;
    *)
      echo "Unknown model label: $1" >&2
      exit 1
      ;;
  esac
}

append_task() {
  local task_num="$1"
  local receiver_model_label="$2"
  local provider_label="$3"
  local receiver_label="${receiver_model_label##*/}"
  local receiver_model_name
  local source_results_path

  receiver_model_name="$(get_model_name "$receiver_label")"

  if [[ -n "$SOURCE_SAMPLE_SUFFIX" ]]; then
    source_results_path="${SAVE_ROOT}/${receiver_label}/${receiver_label}_vllm_aime_2024_2026_i_ii_prefill_progressive${NUM_STEPS}_from_${provider_label}_continue_${SOURCE_SAMPLE_SUFFIX}.json"
  else
    source_results_path="${SAVE_ROOT}/${receiver_label}/${receiver_label}_vllm_aime_2024_2026_i_ii_prefill_progressive${NUM_STEPS}_from_${provider_label}_continue.json"
  fi

  if [[ ! -f "$source_results_path" ]]; then
    if [[ "$AUTO_RUN_MISSING_CONTINUE" == "true" ]]; then
      echo "missing source results file, auto-running continue first: receiver=${receiver_label} provider=${provider_label} path=$source_results_path" >&2
      CONTINUE_NUM_SAMPLES="$FORCE_ANSWER_NUM_SAMPLES" CONTINUE_SAMPLE_IDX_OFFSET="$SAMPLE_IDX_OFFSET" NUM_STEPS="$NUM_STEPS" run_progressive_prefill_continue "$provider_label" "$receiver_model_label"
    fi
  fi

  if [[ ! -f "$source_results_path" ]]; then
    echo "skip task receiver=${receiver_label} provider=${provider_label}: missing source results file: $source_results_path" >&2
    return 0
  fi

  TASK_NUMBERS+=("$task_num")
  TASK_MODEL_NAMES+=("$receiver_model_name")
  TASK_SOURCE_RESULTS_PATHS+=("$source_results_path")
}

TASK_PAIRS=(
  "gpt-oss-20b|Qwen3-0.6B"
  "gpt-oss-20b|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "Qwen3-4B-Thinking-2507|Qwen3-0.6B"
  "Qwen3-4B-Thinking-2507|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "gpt-oss-20b|Qwen3-1.7B"
  "gpt-oss-20b|HuggingFaceTB/SmolLM3-3B"
  "Qwen3-4B-Thinking-2507|Qwen3-1.7B"
  "Qwen3-4B-Thinking-2507|HuggingFaceTB/SmolLM3-3B"
  "Qwen3-4B|Qwen3-0.6B"
  "Qwen3-4B|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "Qwen3-4B|Qwen3-1.7B"
  "Qwen3-4B|HuggingFaceTB/SmolLM3-3B"
)

for task_idx in "${!TASK_PAIRS[@]}"; do
  task_num=$((task_idx + 1))
  if ! should_run_task "$task_num"; then
    continue
  fi
  pair="${TASK_PAIRS[$task_idx]}"
  provider_label="${pair%%|*}"
  receiver_model_label="${pair#*|}"
  append_task "$task_num" "$receiver_model_label" "$provider_label"
done

EXPECTED_FROM_GRID_COUNT=$((${#RECEIVER_MODELS[@]} * ${#PROVIDER_LABELS[@]}))
if [[ "$EXPECTED_EXPERIMENT_COUNT" -ne "$EXPECTED_FROM_GRID_COUNT" ]]; then
  echo "Configured EXPECTED_EXPERIMENT_COUNT=${EXPECTED_EXPERIMENT_COUNT}, but fixed task grid requires ${EXPECTED_FROM_GRID_COUNT}." >&2
  exit 1
fi

if [[ -z "$TASK_INDICES" ]]; then
  if [[ ${#TASK_SOURCE_RESULTS_PATHS[@]} -ne "$EXPECTED_FROM_GRID_COUNT" ]]; then
    echo "Expected ${EXPECTED_EXPERIMENT_COUNT} continue-source experiments, but found ${#TASK_SOURCE_RESULTS_PATHS[@]}." >&2
    echo "Some fixed provider->receiver source files are missing." >&2
    exit 1
  fi
else
  if [[ ${#TASK_SOURCE_RESULTS_PATHS[@]} -eq 0 ]]; then
    echo "No continue-source experiments found for selected task indices: ${TASK_INDICES}" >&2
    exit 1
  fi
fi

echo "Discovered ${#TASK_SOURCE_RESULTS_PATHS[@]} continue-source experiments."
if [[ -n "$TASK_INDICES" ]]; then
  echo "Running selected 1-based task indices: ${TASK_INDICES}"
fi

for task_idx in "${!TASK_SOURCE_RESULTS_PATHS[@]}"; do
  task_num="${TASK_NUMBERS[$task_idx]}"
  MODEL_NAME="${TASK_MODEL_NAMES[$task_idx]}"
  MODEL_LABEL="${MODEL_NAME##*/}"
  SOURCE_RESULTS_PATH="${TASK_SOURCE_RESULTS_PATHS[$task_idx]}"
    OUTPUT_PATH="${SOURCE_RESULTS_PATH%.json}"
    if [[ "$OUTPUT_PATH" == *_continue_${SAMPLE_RANGE_SUFFIX} ]]; then
      OUTPUT_PATH="${OUTPUT_PATH%_continue_${SAMPLE_RANGE_SUFFIX}}_force_answer_from_continue_${SAMPLE_RANGE_SUFFIX}.json"
    elif [[ "$OUTPUT_PATH" == *_continue ]]; then
      OUTPUT_PATH="${OUTPUT_PATH%_continue}_force_answer_from_continue_${SAMPLE_RANGE_SUFFIX}.json"
    else
      OUTPUT_PATH="${OUTPUT_PATH}_force_answer_from_continue_${SAMPLE_RANGE_SUFFIX}.json"
    fi

    if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$OUTPUT_PATH" ]]; then
      echo "skip existing output: ${OUTPUT_PATH}"
      continue
    fi

    echo "running model=${MODEL_LABEL} source=${SOURCE_RESULTS_PATH} force_answer_num_samples=${FORCE_ANSWER_NUM_SAMPLES} sample_idx_offset=${SAMPLE_IDX_OFFSET} preserve_source_sample_idx=${PRESERVE_SOURCE_SAMPLE_IDX}"
    CMD=(
      "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/aime_vllm_force_answer_from_continue.py"
      --model-name "$MODEL_NAME" \
      --config "$CONFIG_PATH" \
      --force-answer-max-tokens "$FORCE_ANSWER_MAX_TOKENS" \
      --num-samples "$FORCE_ANSWER_NUM_SAMPLES" \
      --sample-idx-offset "$SAMPLE_IDX_OFFSET" \
      --reasoning-effort "$REASONING_EFFORT" \
      --source-results-path "$SOURCE_RESULTS_PATH" \
      --output-path "$OUTPUT_PATH" \
      "$PREFIX_CACHING_FLAG" \
      "$PRESERVE_SOURCE_SAMPLE_IDX_FLAG"
    )
    if [[ "${DRY_RUN:-false}" == "true" ]]; then
      printf 'DRY_RUN CUDA_VISIBLE_DEVICES=%s' "$GPU_ID"
      printf ' %q' "${CMD[@]}"
      printf '\n'
      continue
    fi
    CUDA_VISIBLE_DEVICES="$GPU_ID" "${CMD[@]}"
done

echo "completed all models force_answer_from_continue"
