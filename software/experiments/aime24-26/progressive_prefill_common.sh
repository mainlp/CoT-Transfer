#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
DATASET_PATH="${DATASET_PATH:-$ROOT_DIR/data/aime_2024_2026_i_ii_unboxed_last.jsonl}"
NUM_STEPS="${NUM_STEPS:-10}"
INCLUDE_ZERO_STEP_FLAG="${INCLUDE_ZERO_STEP_FLAG:---include-zero-step}"
SKIP_MISSING_PREPARED_FLAG="${SKIP_MISSING_PREPARED_FLAG:---no-skip-missing-prepared-prefixes}"
PREPARED_PREFIX_MODE="${PREPARED_PREFIX_MODE:-standard}"
RESULT_NAME_TAG="${RESULT_NAME_TAG:-}"
CONTINUE_SCRIPT="${CONTINUE_SCRIPT:-$SCRIPT_DIR/aime_vllm_progressive_prefill_continue.py}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("$PYTHON_BIN")
  if [[ -n "${PYTHON_ARGS_STR:-}" ]]; then
    read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"
    PYTHON_CMD+=("${PYTHON_ARGS[@]}")
  fi
else
  PYTHON_CMD=(uv run python)
fi

get_dataset_label_for_results() {
  local dataset_path="$1"
  local label
  label="$(basename "$dataset_path")"
  label="${label%.jsonl}"
  label="${label%.json}"
  label="${label%_unboxed_last}"
  echo "$label"
}

normalize_model_label() {
  local label="$1"
  label="${label##*/}"
  echo "$label"
}

get_progressive_output_path() {
  local receiver_model_label="$1"
  local provider_model_label="$2"
  local receiver_label
  local provider_label
  local dataset_label
  receiver_label="$(normalize_model_label "$receiver_model_label")"
  provider_label="$(normalize_model_label "$provider_model_label")"
  dataset_label="$(get_dataset_label_for_results "$DATASET_PATH")"
  echo "$ROOT_DIR/runs/aime24-26/$receiver_label/${receiver_label}_vllm_${dataset_label}_prefill_progressive${NUM_STEPS}_from_${provider_label}${RESULT_NAME_TAG}_force_answer.json"
}

get_model_name() {
  local model_label
  model_label="$(normalize_model_label "$1")"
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

get_progressive_answer_script() {
  local receiver_model_label="$1"
  receiver_model_label="$(normalize_model_label "$receiver_model_label")"
  case "$receiver_model_label" in
    "gpt-oss-20b") echo "$SCRIPT_DIR/aime_vllm_progressive_prefill_answer_gpt_oss.py" ;;
    *) echo "$SCRIPT_DIR/aime_vllm_progressive_prefill_answer.py" ;;
  esac
}

get_source_format() {
  local model_label
  model_label="$(normalize_model_label "$1")"
  case "$model_label" in
    "gpt-oss-20b") echo "gpt-oss" ;;
    "Qwen3-0.6B"|"Qwen3-1.7B"|"Qwen3-4B"|"Qwen3-4B-Thinking-2507"|"SmolLM3-3B"|"DeepSeek-R1-Distill-Llama-8B")
      echo "deepseek"
      ;;
    *)
      echo "Unknown source format for model label: $1" >&2
      exit 1
      ;;
  esac
}

get_prepared_prefixes_path() {
  local provider_model_label="$1"
  local provider_label
  provider_label="$(normalize_model_label "$provider_model_label")"
  if [[ "$PREPARED_PREFIX_MODE" == "last_answer_mask" ]]; then
    echo "$ROOT_DIR/runs/aime24-26/$provider_label/${provider_label}_prepared_last_answer_mask_from_progressive10.json"
    return 0
  fi
  echo "$ROOT_DIR/runs/aime24-26/$provider_label/${provider_label}_prepared_progressive_prefixes${NUM_STEPS}_output.json"
}

get_full_results_path() {
  local model_label="$1"
  local normalized_label
  normalized_label="$(normalize_model_label "$model_label")"
  echo "$ROOT_DIR/runs/aime24-26/$normalized_label/${normalized_label}_vllm_aime_2024_2026_i_ii_full.json"
}

ensure_full_results() {
  local model_label="$1"
  local results_path
  results_path="$(get_full_results_path "$model_label")"
  if [[ ! -f "$results_path" ]]; then
    echo "Missing full results file for $model_label: $results_path" >&2
    exit 1
  fi
}

ensure_prepared_prefixes() {
  local provider_model_label="$1"
  local prepared_prefixes_path
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  if [[ ! -f "$prepared_prefixes_path" ]]; then
    echo "Missing prepared prefixes: $prepared_prefixes_path" >&2
    exit 1
  fi
}

run_prepare_progressive_prefixes() {
  local provider_model_label="$1"
  local provider_model_name
  local source_format
  local run_dir
  local source_results_path
  local prepared_prefixes_path
  local -a extra_args=()

  provider_model_label="$(normalize_model_label "$provider_model_label")"
  provider_model_name="$(get_model_name "$provider_model_label")"
  source_format="$(get_source_format "$provider_model_label")"
  run_dir="$ROOT_DIR/runs/aime24-26/$provider_model_label"
  source_results_path="${run_dir}/${provider_model_label}_vllm_aime_2024_2026_i_ii_full.json"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"

  if [[ "${PREPARE_SKIP_EXISTING:-1}" == "1" ]] && [[ -s "$prepared_prefixes_path" ]]; then
    echo "[prepare:skip] source=$provider_model_label existing=$prepared_prefixes_path"
    return 0
  fi

  if [[ "${PREPARE_INCLUDE_ZERO_STEP:-0}" == "1" ]]; then
    extra_args+=(--include-zero-step)
  fi

  echo "[prepare] source=$provider_model_label format=$source_format"
  "${PYTHON_CMD[@]}" "$SCRIPT_DIR/aime_prepare_progressive_prefixes.py" \
    --source-results-path "$source_results_path" \
    --source-field output \
    --source-format "$source_format" \
    --source-model-label "$provider_model_label" \
    --num-progressive-steps "$NUM_STEPS" \
    --fallback-model-name "$provider_model_name" \
    "${extra_args[@]}" \
    --output-path "$prepared_prefixes_path"
}

run_progressive_prefill_self() {
  local provider_model_label="$1"
  local gpu_id="${2:-${GPU_ID:-0}}"
  local num_samples="${NUM_SAMPLES:-1}"
  local sample_idx_offset="${SAMPLE_IDX_OFFSET:-0}"
  local provider_model_name
  local prepared_prefixes_path
  local output_path
  local answer_script

  provider_model_label="$(normalize_model_label "$provider_model_label")"
  provider_model_name="$(get_model_name "$provider_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  output_path="$(get_progressive_output_path "$provider_model_label" "$provider_model_label")"
  if [[ -n "${OUTPUT_PATH_OVERRIDE:-}" ]]; then
    output_path="$OUTPUT_PATH_OVERRIDE"
  fi
  answer_script="$(get_progressive_answer_script "$provider_model_label")"
  ensure_prepared_prefixes "$provider_model_label"

  echo "[answer:self] provider=$provider_model_label"
  CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$answer_script" \
    --model-name "$provider_model_name" \
    --config "$CONFIG_PATH" \
    --dataset-path "$DATASET_PATH" \
    --prepared-prefixes-path "$prepared_prefixes_path" \
    --source-model-label "$provider_model_label" \
    --num-progressive-steps "$NUM_STEPS" \
    --num-samples "$num_samples" \
    --sample-idx-offset "$sample_idx_offset" \
    "$INCLUDE_ZERO_STEP_FLAG" \
    "$SKIP_MISSING_PREPARED_FLAG" \
    --force-answer \
    --output-path "$output_path"
}

run_progressive_prefill_force_answer() {
  local provider_model_label="$1"
  local receiver_model_label="$2"
  local gpu_id="${3:-${GPU_ID:-0}}"
  local num_samples="${NUM_SAMPLES:-1}"
  local sample_idx_offset="${SAMPLE_IDX_OFFSET:-0}"
  local receiver_model_name
  local prepared_prefixes_path
  local output_path
  local answer_script

  receiver_model_label="$(normalize_model_label "$receiver_model_label")"
  provider_model_label="$(normalize_model_label "$provider_model_label")"
  receiver_model_name="$(get_model_name "$receiver_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  output_path="$(get_progressive_output_path "$receiver_model_label" "$provider_model_label")"
  if [[ -n "${OUTPUT_PATH_OVERRIDE:-}" ]]; then
    output_path="$OUTPUT_PATH_OVERRIDE"
  fi
  answer_script="$(get_progressive_answer_script "$receiver_model_label")"
  ensure_prepared_prefixes "$provider_model_label"

  echo "[answer:cross] receiver=$receiver_model_label provider=$provider_model_label"
  CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$answer_script" \
    --model-name "$receiver_model_name" \
    --config "$CONFIG_PATH" \
    --dataset-path "$DATASET_PATH" \
    --prepared-prefixes-path "$prepared_prefixes_path" \
    --source-model-label "$provider_model_label" \
    --num-progressive-steps "$NUM_STEPS" \
    --num-samples "$num_samples" \
    --sample-idx-offset "$sample_idx_offset" \
    "$INCLUDE_ZERO_STEP_FLAG" \
    "$SKIP_MISSING_PREPARED_FLAG" \
    --force-answer \
    --output-path "$output_path"
}

run_progressive_prefill_continue() {
  local provider_model_label="$1"
  local receiver_model_label="$2"
  local gpu_id="${3:-${GPU_ID:-0}}"
  local num_samples="${CONTINUE_NUM_SAMPLES:-1}"
  local sample_idx_offset="${CONTINUE_SAMPLE_IDX_OFFSET:-0}"
  local receiver_model_name
  local prepared_prefixes_path
  local step0_source_results_path
  local continue_step0_from_receiver_full="${CONTINUE_STEP0_FROM_RECEIVER_FULL:-true}"
  local -a continue_extra_args=()

  receiver_model_label="$(normalize_model_label "$receiver_model_label")"
  provider_model_label="$(normalize_model_label "$provider_model_label")"
  receiver_model_name="$(get_model_name "$receiver_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  ensure_prepared_prefixes "$provider_model_label"
  if [[ "$continue_step0_from_receiver_full" == "true" ]]; then
    ensure_full_results "$receiver_model_label"
    step0_source_results_path="$(get_full_results_path "$receiver_model_label")"
    continue_extra_args+=(--step0-source-results-path "$step0_source_results_path")
  fi
  if [[ -n "${CONTINUE_GPU_MEMORY_UTILIZATION:-}" ]]; then
    continue_extra_args+=(--gpu-memory-utilization "$CONTINUE_GPU_MEMORY_UTILIZATION")
  fi
  if [[ -n "${CONTINUE_TENSOR_PARALLEL_SIZE:-}" ]]; then
    continue_extra_args+=(--tensor-parallel-size "$CONTINUE_TENSOR_PARALLEL_SIZE")
  fi

  echo "[continue:cross] receiver=$receiver_model_label provider=$provider_model_label num_samples=$num_samples sample_idx_offset=$sample_idx_offset"
  CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$CONTINUE_SCRIPT" \
    --model-name "$receiver_model_name" \
    --config "$CONFIG_PATH" \
    --dataset-path "$DATASET_PATH" \
    --prepared-prefixes-path "$prepared_prefixes_path" \
    --source-model-label "$provider_model_label" \
    --num-progressive-steps "$NUM_STEPS" \
    --num-samples "$num_samples" \
    --sample-idx-offset "$sample_idx_offset" \
    --no-include-zero-step \
    "${continue_extra_args[@]}"
}
