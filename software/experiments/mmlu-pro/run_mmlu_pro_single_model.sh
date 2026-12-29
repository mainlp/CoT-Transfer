#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
PROMPT_FILE="${PROMPT_FILE:-$SCRIPT_DIR/prompt_lib/thinking_prompt.txt}"
SELECTED_SUBJECTS="${SELECTED_SUBJECTS:-computer science}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/mmlu-pro}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
GPU_UTIL="${GPU_UTIL:-0.9}"
DECODE_MODE="${DECODE_MODE:-config}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
RUN_MODE="${RUN_MODE:-full}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-4}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

if [[ -z "${MODEL_NAME:-}" ]]; then
  echo "MODEL_NAME is required"
  exit 1
fi

MODEL_LABEL="${MODEL_NAME##*/}"
SAVE_DIR="$SAVE_ROOT"
mkdir -p "$SAVE_DIR"

PREFIX_CACHING_FLAG="--enable-prefix-caching"
if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
  PREFIX_CACHING_FLAG="--no-enable-prefix-caching"
fi

if [[ "$MODEL_LABEL" == "gpt-oss-20b" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/mmlu_vllm_eval_gpt_oss.py" \
    --model "$MODEL_NAME" \
    --prompt_file "$PROMPT_FILE" \
    --selected_subjects "$SELECTED_SUBJECTS" \
    --save_dir "$SAVE_DIR" \
    --max_tokens "$MAX_TOKENS" \
    --gpu_util "$GPU_UTIL" \
    --reasoning_effort "$REASONING_EFFORT" \
    "$PREFIX_CACHING_FLAG"
else
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/mmlu_vllm_eval.py" \
    --model "$MODEL_NAME" \
    --config "$CONFIG_PATH" \
    --prompt_file "$PROMPT_FILE" \
    --selected_subjects "$SELECTED_SUBJECTS" \
    --save_dir "$SAVE_DIR" \
    --max_tokens "$MAX_TOKENS" \
    --gpu_util "$GPU_UTIL" \
    --decode-mode "$DECODE_MODE" \
    --run-mode "$RUN_MODE" \
    --force-answer-max-tokens "$FORCE_ANSWER_MAX_TOKENS" \
    "$PREFIX_CACHING_FLAG"
fi

echo "completed model=$MODEL_LABEL save_dir=$SAVE_DIR"
