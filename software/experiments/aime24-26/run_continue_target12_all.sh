#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/progressive_prefill_common.sh"

GPU_ID="${GPU_ID:-0}"
CONTINUE_STEP0_FROM_RECEIVER_FULL="${CONTINUE_STEP0_FROM_RECEIVER_FULL:-true}"
CONTINUE_SCRIPT="${CONTINUE_SCRIPT:-$SCRIPT_DIR/aime_vllm_progressive_prefill_continue.py}"
TASK_INDICES="${TASK_INDICES:-}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"
CONTINUE_NUM_SAMPLES="${CONTINUE_NUM_SAMPLES:-1}"
CONTINUE_SAMPLE_IDX_OFFSET="${CONTINUE_SAMPLE_IDX_OFFSET:-0}"

TASK_PROVIDERS=()
TASK_RECEIVERS=()

should_run_task() {
  local task_num="$1"
  local normalized_indices
  if [[ -z "$TASK_INDICES" ]]; then
    return 0
  fi
  normalized_indices=",${TASK_INDICES// /},"
  [[ "$normalized_indices" == *",$task_num,"* ]]
}

register_task() {
  TASK_PROVIDERS+=("$1")
  TASK_RECEIVERS+=("$2")
}

TASK_PAIRS=(
  "gpt-oss-20b|Qwen3-0.6B"
  "gpt-oss-20b|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "gpt-oss-20b|Qwen3-1.7B"
  "gpt-oss-20b|HuggingFaceTB/SmolLM3-3B"
  "Qwen3-4B-Thinking-2507|Qwen3-0.6B"
  "Qwen3-4B-Thinking-2507|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "Qwen3-4B-Thinking-2507|Qwen3-1.7B"
  "Qwen3-4B-Thinking-2507|HuggingFaceTB/SmolLM3-3B"
  "Qwen3-4B|Qwen3-0.6B"
  "Qwen3-4B|deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
  "Qwen3-4B|Qwen3-1.7B"
  "Qwen3-4B|HuggingFaceTB/SmolLM3-3B"
)

for pair in "${TASK_PAIRS[@]}"; do
  provider="${pair%%|*}"
  receiver="${pair#*|}"
  register_task "$provider" "$receiver"
done

if (( CONTINUE_SAMPLE_IDX_OFFSET < 0 )); then
  echo "CONTINUE_SAMPLE_IDX_OFFSET must be >= 0" >&2
  exit 1
fi
if (( CONTINUE_NUM_SAMPLES <= 0 )); then
  echo "CONTINUE_NUM_SAMPLES must be a positive integer" >&2
  exit 1
fi
if (( CONTINUE_NUM_SAMPLES == 1 && CONTINUE_SAMPLE_IDX_OFFSET == 0 )); then
  SAMPLE_RANGE_SUFFIX="sample1"
else
  start_idx=$((CONTINUE_SAMPLE_IDX_OFFSET + 1))
  end_idx=$((CONTINUE_SAMPLE_IDX_OFFSET + CONTINUE_NUM_SAMPLES))
  if (( start_idx == end_idx )); then
    SAMPLE_RANGE_SUFFIX="sample${start_idx}"
  else
    SAMPLE_RANGE_SUFFIX="sample${start_idx}to${end_idx}"
  fi
fi

get_output_path_for() {
  local provider_label="$1"
  local receiver_model_name="$2"
  local receiver_label="${receiver_model_name##*/}"
  echo "$ROOT_DIR/runs/aime24-26/$receiver_label/${receiver_label}_vllm_aime_2024_2026_i_ii_prefill_progressive${NUM_STEPS}_from_${provider_label}_continue_${SAMPLE_RANGE_SUFFIX}.json"
}

run_task() {
  local task_idx="$1"
  local provider="${TASK_PROVIDERS[$task_idx]}"
  local receiver="${TASK_RECEIVERS[$task_idx]}"

  echo "[task $((task_idx + 1))/${#TASK_PROVIDERS[@]}] gpu=$GPU_ID provider=$provider receiver=$receiver"
  run_progressive_prefill_continue "$provider" "$receiver" "$GPU_ID"
}

print_task_plan() {
  local task_idx
  local display_idx=0
  echo "Planned ${#TASK_PROVIDERS[@]} continue experiments (step0 copied from receiver full):"
  for ((task_idx = 0; task_idx < ${#TASK_PROVIDERS[@]}; task_idx++)); do
    if ! should_run_task "$((task_idx + 1))"; then
      continue
    fi
    display_idx=$((display_idx + 1))
    echo "  ${display_idx}. provider=${TASK_PROVIDERS[$task_idx]} -> receiver=${TASK_RECEIVERS[$task_idx]} (task $((task_idx + 1)))"
  done
}

echo "Launching ${#TASK_PROVIDERS[@]} continue tasks sequentially on GPU ${GPU_ID}"
if [[ -n "$TASK_INDICES" ]]; then
  echo "Running selected 1-based task indices: ${TASK_INDICES}"
fi
print_task_plan
if [[ "${DRY_RUN:-false}" == "true" ]]; then
  echo "DRY_RUN=true; not launching tasks."
  exit 0
fi

for ((task_idx = 0; task_idx < ${#TASK_PROVIDERS[@]}; task_idx++)); do
  if ! should_run_task "$((task_idx + 1))"; then
    continue
  fi
  output_path="$(get_output_path_for "${TASK_PROVIDERS[$task_idx]}" "${TASK_RECEIVERS[$task_idx]}")"
  if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$output_path" ]]; then
    echo "Skip existing sample output: ${output_path}"
    continue
  fi
  run_task "$task_idx"
done

echo "Completed ${#TASK_PROVIDERS[@]} continue tasks on GPU ${GPU_ID}."
