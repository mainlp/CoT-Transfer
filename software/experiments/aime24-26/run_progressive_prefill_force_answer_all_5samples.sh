#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/progressive_prefill_common.sh"

GPU_ID="${GPU_ID:-0}"
SAMPLE_PREFIX="${SAMPLE_PREFIX:-sample}"
START_SAMPLE_IDX="${START_SAMPLE_IDX:-1}"
END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
SKIP_EXISTING_SAMPLE_OUTPUT="${SKIP_EXISTING_SAMPLE_OUTPUT:-true}"
TASK_INDICES="${TASK_INDICES:-}"

TASK_TYPES=()
TASK_PROVIDERS=()
TASK_RECEIVERS=()

register_cross_task() {
  TASK_TYPES+=("cross")
  TASK_PROVIDERS+=("$1")
  TASK_RECEIVERS+=("$2")
}

should_run_task() {
  local task_num="$1"
  local normalized_indices
  if [[ -z "$TASK_INDICES" ]]; then
    return 0
  fi
  normalized_indices=",${TASK_INDICES// /},"
  [[ "$normalized_indices" == *",$task_num,"* ]]
}

run_task() {
  local task_idx="$1"
  local output_path_override="$2"
  local task_type="${TASK_TYPES[$task_idx]}"
  local provider="${TASK_PROVIDERS[$task_idx]}"
  local receiver="${TASK_RECEIVERS[$task_idx]}"

  echo "[task $((task_idx + 1))/${#TASK_TYPES[@]}] gpu=$GPU_ID type=$task_type provider=$provider receiver=${receiver:-$provider}"
  case "$task_type" in
    cross)
      OUTPUT_PATH_OVERRIDE="$output_path_override" run_progressive_prefill_force_answer "$provider" "$receiver" "$GPU_ID"
      ;;
    *)
      echo "Unknown task type: $task_type" >&2
      exit 1
      ;;
  esac
}

get_task_base_output_path() {
  local task_idx="$1"
  local task_type="${TASK_TYPES[$task_idx]}"
  local provider="${TASK_PROVIDERS[$task_idx]}"
  local receiver="${TASK_RECEIVERS[$task_idx]}"

  case "$task_type" in
    cross)
      get_progressive_output_path "$receiver" "$provider"
      ;;
    *)
      echo "Unknown task type: $task_type" >&2
      exit 1
      ;;
  esac
}

append_sample_range_suffix() {
  local path="$1"
  local sample_range_suffix="$2"
  if [[ "$path" == *.json ]]; then
    echo "${path%.json}_${sample_range_suffix}.json"
  else
    echo "${path}_${sample_range_suffix}"
  fi
}

print_task_plan() {
  local task_idx
  local display_idx=0
  echo "Planned experiments (${#TASK_TYPES[@]} total):"
  for ((task_idx = 0; task_idx < ${#TASK_TYPES[@]}; task_idx++)); do
    if ! should_run_task "$((task_idx + 1))"; then
      continue
    fi
    display_idx=$((display_idx + 1))
    echo "  ${display_idx}. cross: provider=${TASK_PROVIDERS[$task_idx]} -> receiver=${TASK_RECEIVERS[$task_idx]} (task $((task_idx + 1)))"
  done
}

run_all_tasks() {
  local task_idx

  for ((task_idx = 0; task_idx < ${#TASK_TYPES[@]}; task_idx++)); do
    if ! should_run_task "$((task_idx + 1))"; then
      continue
    fi

    local base_output_path
    local output_path
    base_output_path="$(get_task_base_output_path "$task_idx")"
    output_path="$(append_sample_range_suffix "$base_output_path" "$SAMPLE_RANGE_SUFFIX")"

    if [[ "$SKIP_EXISTING_SAMPLE_OUTPUT" == "true" && -f "$output_path" ]]; then
      echo "Skip existing sample output: ${output_path}"
      continue
    fi

    echo "[samples] output=${output_path}"
    run_task "$task_idx" "$output_path"
  done
}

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

for pair in "${TASK_PAIRS[@]}"; do
  provider="${pair%%|*}"
  receiver="${pair#*|}"
  register_cross_task "$provider" "$receiver"
done

echo "Launching ${#TASK_TYPES[@]} force-answer tasks sequentially on GPU ${GPU_ID}"
echo "Sample range: ${SAMPLE_PREFIX}${START_SAMPLE_IDX}..${SAMPLE_PREFIX}${END_SAMPLE_IDX} (num_samples=${NUM_SAMPLES}, sample_idx_offset=${SAMPLE_IDX_OFFSET})"
if [[ -n "$TASK_INDICES" ]]; then
  echo "Running selected 1-based task indices: ${TASK_INDICES}"
fi
print_task_plan
run_all_tasks
