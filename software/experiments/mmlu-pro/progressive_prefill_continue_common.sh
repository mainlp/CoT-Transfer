#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("$PYTHON_BIN")
else
  PYTHON_CMD=(uv run python)
fi

CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
PROMPT_FILE="${PROMPT_FILE:-$SCRIPT_DIR/prompt_lib/thinking_prompt.txt}"
SELECTED_SUBJECTS="${SELECTED_SUBJECTS:-computer science}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/mmlu-pro}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
GPU_UTIL="${GPU_UTIL:-0.9}"
DECODE_MODE="${DECODE_MODE:-sample}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
NUM_STEPS="${NUM_STEPS:-10}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SAMPLE_IDX_OFFSET="${SAMPLE_IDX_OFFSET:-0}"
CONTINUE_SCRIPT_NON_GPT="${CONTINUE_SCRIPT_NON_GPT:-$SCRIPT_DIR/mmlu_vllm_progressive_prefill_continue.py}"
CONTINUE_SCRIPT_GPT_OSS="${CONTINUE_SCRIPT_GPT_OSS:-$SCRIPT_DIR/mmlu_vllm_progressive_prefill_continue_gpt_oss.py}"

get_model_name() {
  case "$1" in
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

get_subject_label() {
  echo "${SELECTED_SUBJECTS// /_}"
}

get_prepared_prefixes_path() {
  local provider_model_label="$1"
  local subject_label
  subject_label="$(get_subject_label)"
  echo "$SAVE_ROOT/$provider_model_label/${provider_model_label}_prepared_progressive_prefixes${NUM_STEPS}_${subject_label}_output.json"
}

ensure_prepared_prefixes() {
  local provider_model_label="$1"
  local prepared_prefixes_path
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  if [[ ! -f "$prepared_prefixes_path" ]]; then
    echo "Missing prepared prefixes: $prepared_prefixes_path" >&2
    echo "Run $SCRIPT_DIR/run_prepare_progressive_prefixes_all.sh first." >&2
    exit 1
  fi
}

ensure_stop_results() {
  local receiver_model_label="$1"
  local stop_results_path
  stop_results_path="$(get_stop_at_think_end_then_force_answer_path "$receiver_model_label")"
  if [[ ! -f "$stop_results_path" ]]; then
    echo "Missing stop-at-think-end results: $stop_results_path" >&2
    exit 1
  fi
}

run_progressive_prefill_continue() {
  local provider_model_label="$1"
  local receiver_model_label="$2"
  local gpu_id="${3:-${GPU_ID:-0}}"
  local receiver_model_name
  local prepared_prefixes_path
  local prefix_caching_flag

  receiver_model_name="$(get_model_name "$receiver_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  
  ensure_prepared_prefixes "$provider_model_label"

  prefix_caching_flag="--enable-prefix-caching"
  if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
    prefix_caching_flag="--no-enable-prefix-caching"
  fi

  echo "[continue] receiver=$receiver_model_label provider=$provider_model_label subjects=$SELECTED_SUBJECTS"
  if [[ "$receiver_model_label" == "gpt-oss-20b" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$CONTINUE_SCRIPT_GPT_OSS" \
      --model "$receiver_model_name" \
      --prompt_file "$PROMPT_FILE" \
      --selected_subjects "$SELECTED_SUBJECTS" \
      --save_dir "$SAVE_ROOT" \
      --max_tokens "$MAX_TOKENS" \
      --gpu_util "$GPU_UTIL" \
      --prepared-prefixes-path "$prepared_prefixes_path" \
      --source-model-label "$provider_model_label" \
      --num-progressive-steps "$NUM_STEPS" \
      --num-samples "$NUM_SAMPLES" \
      --sample-idx-offset "$SAMPLE_IDX_OFFSET" \
      "$prefix_caching_flag"
  else
    CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$CONTINUE_SCRIPT_NON_GPT" \
      --model "$receiver_model_name" \
      --sampling-config "$CONFIG_PATH" \
      --prompt_file "$PROMPT_FILE" \
      --selected_subjects "$SELECTED_SUBJECTS" \
      --save_dir "$SAVE_ROOT" \
      --max_tokens "$MAX_TOKENS" \
      --gpu_util "$GPU_UTIL" \
      --decode-mode "$DECODE_MODE" \
      --prepared-prefixes-path "$prepared_prefixes_path" \
      --source-model-label "$provider_model_label" \
      --num-progressive-steps "$NUM_STEPS" \
      --num-samples "$NUM_SAMPLES" \
      --sample-idx-offset "$SAMPLE_IDX_OFFSET" \
      "$prefix_caching_flag"
  fi
}
