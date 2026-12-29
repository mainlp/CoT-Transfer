#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("$PYTHON_BIN")
else
  PYTHON_CMD=(uv run python)
fi

GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
PROMPT_FILE="${PROMPT_FILE:-$SCRIPT_DIR/prompt_lib/thinking_prompt.txt}"
SELECTED_SUBJECTS="${SELECTED_SUBJECTS:-computer science}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/mmlu-pro}"
MAX_TOKENS="${MAX_TOKENS:-4}"
GPU_UTIL="${GPU_UTIL:-0.9}"
DECODE_MODE="${DECODE_MODE:-sample}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
NUM_STEPS="${NUM_STEPS:-10}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
SAMPLE_IDX_OFFSET="${SAMPLE_IDX_OFFSET:-0}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"
INCLUDE_SELF_RECEIVER_TASKS="${INCLUDE_SELF_RECEIVER_TASKS:-true}"
INCLUDE_SELF_PROVIDER_TASKS="${INCLUDE_SELF_PROVIDER_TASKS:-true}"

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

run_progressive_prefill_force_answer() {
  local provider_model_label="$1"
  local receiver_model_label="$2"
  local receiver_model_name
  local prepared_prefixes_path
  local prefix_caching_flag
  local subject_label
  local sample_suffix
  local expected_output_path

  receiver_model_name="$(get_model_name "$receiver_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  ensure_prepared_prefixes "$provider_model_label"

  prefix_caching_flag="--enable-prefix-caching"
  if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
    prefix_caching_flag="--no-enable-prefix-caching"
  fi

  subject_label="$(get_subject_label)"
  sample_suffix="sample$((SAMPLE_IDX_OFFSET + 1))to$((SAMPLE_IDX_OFFSET + NUM_SAMPLES))"
  expected_output_path="$SAVE_ROOT/$receiver_model_label/${receiver_model_label}_vllm_mmlu_pro_${subject_label}_prefill_progressive${NUM_STEPS}_from_${provider_model_label}_force_answer_${sample_suffix}.json"
  if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$expected_output_path" ]]; then
    echo "skip existing output: $expected_output_path"
    return
  fi

  echo "[prefill-force-answer] receiver=$receiver_model_label provider=$provider_model_label num_samples=$NUM_SAMPLES sample_idx_offset=$SAMPLE_IDX_OFFSET"
  if [[ "$receiver_model_label" == "gpt-oss-20b" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU_ID" "${PYTHON_CMD[@]}" "$SCRIPT_DIR/mmlu_vllm_progressive_prefill_answer_gpt_oss.py" \
      --model "$receiver_model_name" \
      --prompt_file "$PROMPT_FILE" \
      --selected_subjects "$SELECTED_SUBJECTS" \
      --save_dir "$SAVE_ROOT" \
      --max_tokens "$MAX_TOKENS" \
      --gpu_util "$GPU_UTIL" \
      --reasoning_effort "$REASONING_EFFORT" \
      --prepared-prefixes-path "$prepared_prefixes_path" \
      --source-model-label "$provider_model_label" \
      --num-progressive-steps "$NUM_STEPS" \
      --num-samples "$NUM_SAMPLES" \
      --sample-idx-offset "$SAMPLE_IDX_OFFSET" \
      "$prefix_caching_flag"
  else
    CUDA_VISIBLE_DEVICES="$GPU_ID" "${PYTHON_CMD[@]}" "$SCRIPT_DIR/mmlu_vllm_progressive_prefill_answer.py" \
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

providers=("gpt-oss-20b" "Qwen3-4B" "Qwen3-4B-Thinking-2507")
receivers=("Qwen3-1.7B" "Qwen3-0.6B" "DeepSeek-R1-Distill-Llama-8B" "SmolLM3-3B")

task_count=0
for provider in "${providers[@]}"; do
  for receiver in "${receivers[@]}"; do
    task_count=$((task_count + 1))
    echo "[task ${task_count}] provider=$provider receiver=$receiver"
    run_progressive_prefill_force_answer "$provider" "$receiver"
  done
done

if [[ "$INCLUDE_SELF_PROVIDER_TASKS" == "true" ]]; then
  for provider in "${providers[@]}"; do
    task_count=$((task_count + 1))
    echo "[task ${task_count}] self provider=$provider receiver=$provider"
    run_progressive_prefill_force_answer "$provider" "$provider"
  done
fi

if [[ "$INCLUDE_SELF_RECEIVER_TASKS" == "true" ]]; then
  for receiver in "${receivers[@]}"; do
    task_count=$((task_count + 1))
    echo "[task ${task_count}] self provider=$receiver receiver=$receiver"
    run_progressive_prefill_force_answer "$receiver" "$receiver"
  done
fi

echo "Completed ${task_count} tasks (target12 cross + optional provider self + optional receiver self, progressive prefill force-answer sample runs)."
