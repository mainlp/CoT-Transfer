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

read -r -a PYTHON_ARGS <<< "$PYTHON_ARGS_STR"

if [[ -z "${MODEL_NAME:-}" ]]; then
  echo "MODEL_NAME is required"
  exit 1
fi

MODEL_LABEL="${MODEL_NAME##*/}"
RUN_DIR="$ROOT_DIR/runs/zebralogic/$MODEL_LABEL"
mkdir -p "$RUN_DIR"
if [[ "$SELECTED_SIZES" == "all" ]]; then
  OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_results.json"
  SUMMARY_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_summary.txt"
else
  SIZE_TAG="$(echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]')"
  OUTPUT_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_results_selected_sizes_${SIZE_TAG}.json"
  SUMMARY_PATH="$RUN_DIR/${MODEL_LABEL}_vllm_zebralogic_eval_summary_selected_sizes_${SIZE_TAG}.txt"
fi

if [[ "$MODEL_LABEL" == "gpt-oss-20b" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" \
    "$SCRIPT_DIR/zebralogic_vllm_eval_gpt_oss.py" \
    --model "$MODEL_NAME" \
    --config "$CONFIG_PATH" \
    --decode-mode "$DECODE_MODE" \
    --reasoning_effort "$REASONING_EFFORT" \
    --split "$SPLIT" \
    --private_split "$PRIVATE_SPLIT" \
    --selected_sizes "$SELECTED_SIZES" \
    --output-path "$OUTPUT_PATH" \
    --summary-output-path "$SUMMARY_PATH"
else
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${PYTHON_ARGS[@]}" \
    "$SCRIPT_DIR/zebralogic_vllm_eval.py" \
    --model "$MODEL_NAME" \
    --config "$CONFIG_PATH" \
    --decode-mode "$DECODE_MODE" \
    --split "$SPLIT" \
    --private_split "$PRIVATE_SPLIT" \
    --selected_sizes "$SELECTED_SIZES" \
    --output-path "$OUTPUT_PATH" \
    --summary-output-path "$SUMMARY_PATH"
fi

echo "completed model=$MODEL_LABEL output=$OUTPUT_PATH"
