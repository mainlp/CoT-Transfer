#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("$PYTHON_BIN")
else
  PYTHON_CMD=(uv run python)
fi

check_python_env() {
  echo "Python command: ${PYTHON_CMD[*]}"
  if ! "${PYTHON_CMD[@]}" -c "import sys; print('Executable:', sys.executable); import torch; print('Torch:', torch.__version__)"; then
    echo "Python environment check failed: torch is not available in the selected interpreter." >&2
    echo "If PYTHON_BIN is set, verify it points to an env with torch/vllm installed." >&2
    echo "Or unset PYTHON_BIN to use the default: uv run python" >&2
    exit 1
  fi
}

GPU_ID="${GPU_ID:-0}"
GPU_IDS="${GPU_IDS:-}"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/sampling_params_by_model.json}"
SPLIT="${SPLIT:-test}"
PRIVATE_SPLIT="${PRIVATE_SPLIT:-$SPLIT}"
SELECTED_SIZES="${SELECTED_SIZES:-medium,large}"
SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/zebralogic}"
DECODE_MODE="${DECODE_MODE:-config}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
CONTINUE_MAX_TOKENS="${CONTINUE_MAX_TOKENS:-32768}"
CONTINUE_NUM_SAMPLES="${CONTINUE_NUM_SAMPLES:-1}"
CONTINUE_SAMPLE_IDX_OFFSET="${CONTINUE_SAMPLE_IDX_OFFSET:-0}"
NUM_STEPS="${NUM_STEPS:-10}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
CONTINUE_SCRIPT="${CONTINUE_SCRIPT:-$SCRIPT_DIR/zebralogic_vllm_progressive_prefill_continue.py}"

TASK_PROVIDERS=()
TASK_RECEIVERS=()

build_size_tag() {
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "all"
    return
  fi
  echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]'
}

SIZE_TAG="$(build_size_tag)"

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

get_prepared_prefixes_path() {
  local provider_model_label="$1"
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "$SAVE_ROOT/$provider_model_label/${provider_model_label}_prepared_progressive_prefixes${NUM_STEPS}_output.json"
    return
  fi
  echo "$SAVE_ROOT/$provider_model_label/${provider_model_label}_prepared_progressive_prefixes${NUM_STEPS}_selected_sizes_${SIZE_TAG}_output.json"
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

run_progressive_prefill_continue() {
  local provider_model_label="$1"
  local receiver_model_label="$2"
  local gpu_id="${3:-${GPU_ID:-0}}"
  local receiver_model_name
  local prepared_prefixes_path
  local receiver_run_dir
  local output_path
  local summary_path
  local prefix_caching_flag

  receiver_model_name="$(get_model_name "$receiver_model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$provider_model_label")"
  ensure_prepared_prefixes "$provider_model_label"

  receiver_run_dir="$SAVE_ROOT/$receiver_model_label"
  mkdir -p "$receiver_run_dir"
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    output_path="$receiver_run_dir/${receiver_model_label}_vllm_zebralogic_progressive_prefill_continue_from_${provider_model_label}.json"
    summary_path="$receiver_run_dir/${receiver_model_label}_vllm_zebralogic_progressive_prefill_continue_from_${provider_model_label}_summary.txt"
  else
    output_path="$receiver_run_dir/${receiver_model_label}_vllm_zebralogic_progressive_prefill_continue_from_${provider_model_label}_selected_sizes_${SIZE_TAG}.json"
    summary_path="$receiver_run_dir/${receiver_model_label}_vllm_zebralogic_progressive_prefill_continue_from_${provider_model_label}_selected_sizes_${SIZE_TAG}_summary.txt"
  fi

  prefix_caching_flag="--enable-prefix-caching"
  if [[ "$ENABLE_PREFIX_CACHING" == "false" ]]; then
    prefix_caching_flag="--no-enable-prefix-caching"
  fi

  echo "[continue] receiver=$receiver_model_label provider=$provider_model_label sizes=$SELECTED_SIZES"
  CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_CMD[@]}" "$CONTINUE_SCRIPT" \
    --model "$receiver_model_name" \
    --config "$CONFIG_PATH" \
    --decode-mode "$DECODE_MODE" \
    --split "$SPLIT" \
    --private_split "$PRIVATE_SPLIT" \
    --selected_sizes "$SELECTED_SIZES" \
    --continue-max-tokens "$CONTINUE_MAX_TOKENS" \
    --prepared-prefixes-path "$prepared_prefixes_path" \
    --source-model-label "$provider_model_label" \
    --num-progressive-steps "$NUM_STEPS" \
    --num-samples "$CONTINUE_NUM_SAMPLES" \
    --sample-idx-offset "$CONTINUE_SAMPLE_IDX_OFFSET" \
    --output-path "$output_path" \
    --summary-output-path "$summary_path" \
    --reasoning_effort "$REASONING_EFFORT" \
    "$prefix_caching_flag"
}

register_task() {
  TASK_PROVIDERS+=("$1")
  TASK_RECEIVERS+=("$2")
}

register_group1_tasks() {
  register_task "gpt-oss-20b" "DeepSeek-R1-Distill-Llama-8B"
  register_task "gpt-oss-20b" "Qwen3-0.6B"

  register_task "Qwen3-4B-Thinking-2507" "SmolLM3-3B"
  register_task "Qwen3-4B-Thinking-2507" "Qwen3-1.7B"

  register_task "Qwen3-4B" "DeepSeek-R1-Distill-Llama-8B"
  register_task "Qwen3-4B" "Qwen3-0.6B"
}

register_group2_tasks() {
  register_task "gpt-oss-20b" "SmolLM3-3B"
  register_task "gpt-oss-20b" "Qwen3-1.7B"

  register_task "Qwen3-4B-Thinking-2507" "DeepSeek-R1-Distill-Llama-8B"
  register_task "Qwen3-4B-Thinking-2507" "Qwen3-0.6B"

  register_task "Qwen3-4B" "SmolLM3-3B"
  register_task "Qwen3-4B" "Qwen3-1.7B"
}

run_task() {
  local task_idx="$1"
  local provider="${TASK_PROVIDERS[$task_idx]}"
  local receiver="${TASK_RECEIVERS[$task_idx]}"
  local gpu="$2"

  echo "[task $((task_idx + 1))/${#TASK_PROVIDERS[@]}] gpu=$gpu provider=$provider receiver=$receiver"
  run_progressive_prefill_continue "$provider" "$receiver" "$gpu"
}

print_task_plan() {
  local task_idx
  echo "Planned continue experiments (${#TASK_PROVIDERS[@]} total, selected_sizes=$SELECTED_SIZES):"
  for ((task_idx = 0; task_idx < ${#TASK_PROVIDERS[@]}; task_idx++)); do
    echo "  $((task_idx + 1)). provider=${TASK_PROVIDERS[$task_idx]} -> receiver=${TASK_RECEIVERS[$task_idx]}"
  done
}

run_all_tasks() {
  local -a gpu_list=("$@")
  local max_jobs="${#gpu_list[@]}"
  local running_jobs=0
  local task_idx
  for ((task_idx = 0; task_idx < ${#TASK_PROVIDERS[@]}; task_idx++)); do
    local gpu="${gpu_list[$((task_idx % ${#gpu_list[@]}))]}"
    run_task "$task_idx" "$gpu" &
    running_jobs=$((running_jobs + 1))
    if (( running_jobs >= max_jobs )); then
      wait -n
      running_jobs=$((running_jobs - 1))
    fi
  done
  wait
}

run_selected_tasks() {
  local task_ids_csv="$1"
  shift
  local -a gpu_list=("$@")
  local max_jobs="${#gpu_list[@]}"
  local running_jobs=0
  local cleaned_csv
  local task_id
  local task_idx
  local selection_idx=0

  cleaned_csv="$(echo "$task_ids_csv" | tr -d '[:space:]')"
  if [[ -z "$cleaned_csv" ]]; then
    echo "TASK_IDS is empty after trimming." >&2
    exit 1
  fi

  IFS=',' read -r -a task_id_list <<< "$cleaned_csv"
  for task_id in "${task_id_list[@]}"; do
    if [[ ! "$task_id" =~ ^[0-9]+$ ]]; then
      echo "Invalid TASK_IDS entry: $task_id" >&2
      exit 1
    fi
    if (( task_id < 1 || task_id > ${#TASK_PROVIDERS[@]} )); then
      echo "TASK_IDS entry out of range: $task_id (valid: 1-${#TASK_PROVIDERS[@]})" >&2
      exit 1
    fi
  done

  echo "Running selected task ids: $cleaned_csv"
  for task_id in "${task_id_list[@]}"; do
    task_idx=$((task_id - 1))
    local gpu="${gpu_list[$((selection_idx % ${#gpu_list[@]}))]}"
    run_task "$task_idx" "$gpu" &
    running_jobs=$((running_jobs + 1))
    if (( running_jobs >= max_jobs )); then
      wait -n
      running_jobs=$((running_jobs - 1))
    fi
    selection_idx=$((selection_idx + 1))
  done
  wait
}

TASK_GROUP="${TASK_GROUP:-all}" # all | 1 | 2
case "$TASK_GROUP" in
  all)
    register_group1_tasks
    register_group2_tasks
    ;;
  1)
    register_group1_tasks
    ;;
  2)
    register_group2_tasks
    ;;
  *)
    echo "Invalid TASK_GROUP=$TASK_GROUP (expected: all | 1 | 2)" >&2
    exit 1
    ;;
esac

echo "Launching ${#TASK_PROVIDERS[@]} Zebralogic continue tasks in parallel (max concurrency = number of GPUs)"
echo "sizes=$SELECTED_SIZES num_steps=$NUM_STEPS save_root=$SAVE_ROOT"
print_task_plan

GPU_ID_LIST_CSV="$GPU_IDS"
if [[ -z "$GPU_ID_LIST_CSV" ]]; then
  GPU_ID_LIST_CSV="$GPU_ID"
fi
IFS=',' read -r -a GPU_LIST <<< "${GPU_ID_LIST_CSV// /}"
if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
  echo "No valid GPU IDs found from GPU_IDS/GPU_ID." >&2
  exit 1
fi

echo "gpu_ids=${GPU_ID_LIST_CSV}"
check_python_env
if [[ -n "${TASK_IDS:-}" ]]; then
  run_selected_tasks "$TASK_IDS" "${GPU_LIST[@]}"
else
  run_all_tasks "${GPU_LIST[@]}"
fi
