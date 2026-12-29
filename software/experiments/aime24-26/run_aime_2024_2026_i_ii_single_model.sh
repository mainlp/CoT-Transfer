#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-uv}"
PYTHON_ARGS_STR="${PYTHON_ARGS_STR:-run python}"
GPU_ID="${GPU_ID:-0}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
DATASET_PATH="${DATASET_PATH:-$ROOT_DIR/data/aime_2024_2026_i_ii_unboxed_last.jsonl}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
RUN_MODE="${RUN_MODE:-full}"
FORCE_ANSWER_MAX_TOKENS="${FORCE_ANSWER_MAX_TOKENS:-8}"
FORCE_FROM_CONTINUE_NUM_SAMPLES="${FORCE_FROM_CONTINUE_NUM_SAMPLES:-1}"
FORCE_FROM_CONTINUE_SAMPLE_IDX_OFFSET="${FORCE_FROM_CONTINUE_SAMPLE_IDX_OFFSET:-0}"
OUTPUT_PATH_OVERRIDE="${OUTPUT_PATH_OVERRIDE:-}"
SOURCE_FORMAT="${SOURCE_FORMAT:-auto}"
SOURCE_FIELD="${SOURCE_FIELD:-output}"
SOURCE_CONTINUE_RESULTS_PATH="${SOURCE_CONTINUE_RESULTS_PATH:-}"
NUM_STEPS="${NUM_STEPS:-10}"

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

if [[ -z "${MODEL_NAME:-}" ]]; then
  echo "MODEL_NAME is required"
  exit 1
fi

MODEL_LABEL="${MODEL_NAME##*/}"
RUN_DIR="$ROOT_DIR/runs/aime24-26/$MODEL_LABEL"
mkdir -p "$RUN_DIR"

case "$RUN_MODE" in
  eval|full)
    OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_aime_2024_2026_i_ii_full.json"
    if [[ -n "$OUTPUT_PATH_OVERRIDE" ]]; then
      OUTPUT_PATH="$OUTPUT_PATH_OVERRIDE"
    fi
    if [[ "$MODEL_LABEL" == "gpt-oss-20b" ]]; then
      CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/aime_vllm_eval_gpt_oss.py" \
        --model-name "$MODEL_NAME" \
        --config "$CONFIG_PATH" \
        --reasoning-effort "$REASONING_EFFORT" \
        --dataset-path "$DATASET_PATH" \
        --output-path "$OUTPUT_PATH"
    else
      CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/aime_vllm_eval.py" \
        --model-name "$MODEL_NAME" \
        --config "$CONFIG_PATH" \
        --dataset-path "$DATASET_PATH" \
        --output-path "$OUTPUT_PATH"
    fi
    ;;
  force_answer_from_continue)
    if [[ -z "$SOURCE_CONTINUE_RESULTS_PATH" ]]; then
      SOURCE_CONTINUE_RESULTS_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_aime_2024_2026_i_ii_prefill_progressive${NUM_STEPS}_from_${MODEL_LABEL}_continue.json"
    fi
    OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_aime_2024_2026_i_ii_prefill_progressive${NUM_STEPS}_from_${MODEL_LABEL}_force_answer_from_continue.json"
    if [[ -n "$OUTPUT_PATH_OVERRIDE" ]]; then
      OUTPUT_PATH="$OUTPUT_PATH_OVERRIDE"
    fi
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" "$SCRIPT_DIR/aime_vllm_force_answer_from_continue.py" \
      --model-name "$MODEL_NAME" \
      --config "$CONFIG_PATH" \
      --force-answer-max-tokens "$FORCE_ANSWER_MAX_TOKENS" \
      --num-samples "$FORCE_FROM_CONTINUE_NUM_SAMPLES" \
      --sample-idx-offset "$FORCE_FROM_CONTINUE_SAMPLE_IDX_OFFSET" \
      --reasoning-effort "$REASONING_EFFORT" \
      --source-results-path "$SOURCE_CONTINUE_RESULTS_PATH" \
      --output-path "$OUTPUT_PATH"
    ;;
  *)
    echo "Unsupported RUN_MODE=$RUN_MODE. Use: full | eval | force_answer_from_continue" >&2
    exit 1
    ;;
esac

echo "completed model=$MODEL_LABEL run_mode=$RUN_MODE output=$OUTPUT_PATH"
