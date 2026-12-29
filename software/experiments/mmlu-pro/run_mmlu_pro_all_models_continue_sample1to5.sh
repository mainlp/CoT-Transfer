#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/progressive_prefill_continue_common.sh"

GPU_ID="${GPU_ID:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
SAMPLE_IDX_OFFSET="${SAMPLE_IDX_OFFSET:-0}"
SKIP_EXISTING_OUTPUT="${SKIP_EXISTING_OUTPUT:-true}"

if [[ "$NUM_SAMPLES" != "5" || "$SAMPLE_IDX_OFFSET" != "0" ]]; then
  echo "This script is intended for sample1to5 continue runs." >&2
  echo "Use NUM_SAMPLES=5 and SAMPLE_IDX_OFFSET=0." >&2
  exit 1
fi

TASKS=(
  "Qwen3-4B-Thinking-2507|Qwen3-0.6B"
  "Qwen3-4B-Thinking-2507|Qwen3-1.7B"
  "Qwen3-4B-Thinking-2507|SmolLM3-3B"
  "Qwen3-4B-Thinking-2507|DeepSeek-R1-Distill-Llama-8B"
  "Qwen3-4B|Qwen3-0.6B"
  "Qwen3-4B|Qwen3-1.7B"
  "Qwen3-4B|SmolLM3-3B"
  "Qwen3-4B|DeepSeek-R1-Distill-Llama-8B"
  "gpt-oss-20b|Qwen3-0.6B"
  "gpt-oss-20b|Qwen3-1.7B"
  "gpt-oss-20b|SmolLM3-3B"
  "gpt-oss-20b|DeepSeek-R1-Distill-Llama-8B"
)

SUBJECT_LABEL="${SELECTED_SUBJECTS//,/-}"
SUBJECT_LABEL="${SUBJECT_LABEL// /_}"
SUBJECT_LABEL="${SUBJECT_LABEL//\//-}"
SAMPLE_SUFFIX="sample1to5"

echo "Launching MMLU-Pro continue sample1to5 on GPU ${GPU_ID}"
echo "Subjects=$SELECTED_SUBJECTS num_steps=$NUM_STEPS save_root=$SAVE_ROOT"
echo "Task count: ${#TASKS[@]}"

for task in "${TASKS[@]}"; do
  IFS="|" read -r PROVIDER_LABEL RECEIVER_LABEL <<< "$task"
  OUTPUT_PATH="${SAVE_ROOT}/${RECEIVER_LABEL}/${RECEIVER_LABEL}_vllm_mmlu_pro_${SUBJECT_LABEL}_prefill_progressive${NUM_STEPS}_from_${PROVIDER_LABEL}_continue_${SAMPLE_SUFFIX}.json"
  if [[ "$SKIP_EXISTING_OUTPUT" == "true" && -f "$OUTPUT_PATH" ]]; then
    echo "skip existing output: ${OUTPUT_PATH}"
    continue
  fi

  run_progressive_prefill_continue "$PROVIDER_LABEL" "$RECEIVER_LABEL" "$GPU_ID"
done

echo "Completed continue sample1to5 tasks on GPU ${GPU_ID}"
