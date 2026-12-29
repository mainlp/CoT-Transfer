#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_CMD=("$PYTHON_BIN")
else
  PYTHON_CMD=(uv run python)
fi

SAVE_ROOT="${SAVE_ROOT:-$ROOT_DIR/runs/zebralogic}"
NUM_STEPS="${NUM_STEPS:-10}"
SOURCE_FIELD="${SOURCE_FIELD:-model_output}"
SOURCE_FORMAT="${SOURCE_FORMAT:-auto}"
SELECTED_SIZES="${SELECTED_SIZES:-medium,large}"

MODELS=(
  "Qwen3-0.6B"
  "Qwen3-1.7B"
  "Qwen3-4B"
  "Qwen3-4B-Thinking-2507"
  "gpt-oss-20b"
  "SmolLM3-3B"
  "DeepSeek-R1-Distill-Llama-8B"
)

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

get_source_results_path() {
  local model_label="$1"
  local base_path="$SAVE_ROOT/$model_label/${model_label}_vllm_zebralogic_eval_results.json"
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "$base_path"
    return
  fi

  local size_tag
  size_tag="$(echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]')"
  local subset_path="$SAVE_ROOT/$model_label/${model_label}_vllm_zebralogic_eval_results_selected_sizes_${size_tag}.json"
  if [[ -f "$subset_path" ]]; then
    echo "$subset_path"
  else
    echo "$base_path"
  fi
}

get_prepared_prefixes_path() {
  local model_label="$1"
  if [[ "$SELECTED_SIZES" == "all" ]]; then
    echo "$SAVE_ROOT/$model_label/${model_label}_prepared_progressive_prefixes${NUM_STEPS}_output.json"
    return
  fi
  local size_tag
  size_tag="$(echo "$SELECTED_SIZES" | tr ',' '_' | tr -d ' ' | tr '*' 'x' | tr '[:upper:]' '[:lower:]')"
  echo "$SAVE_ROOT/$model_label/${model_label}_prepared_progressive_prefixes${NUM_STEPS}_selected_sizes_${size_tag}_output.json"
}

run_prepare() {
  local model_label="$1"
  local model_name
  local source_results_path
  local prepared_prefixes_path

  model_name="$(get_model_name "$model_label")"
  source_results_path="$(get_source_results_path "$model_label")"
  prepared_prefixes_path="$(get_prepared_prefixes_path "$model_label")"

  if [[ ! -f "$source_results_path" ]]; then
    echo "Missing source results: $source_results_path" >&2
    exit 1
  fi

  echo "[prepare] model=$model_label format=$SOURCE_FORMAT source_field=$SOURCE_FIELD"
  "${PYTHON_CMD[@]}" "$SCRIPT_DIR/prepare_progressive_prefixes.py" \
    --source-results-path "$source_results_path" \
    --source-tokenizer-name "$model_name" \
    --source-model-label "$model_label" \
    --source-field "$SOURCE_FIELD" \
    --source-format "$SOURCE_FORMAT" \
    --selected-sizes "$SELECTED_SIZES" \
    --num-progressive-steps "$NUM_STEPS" \
    --output-path "$prepared_prefixes_path"
}

echo "Preparing progressive prefixes for ${#MODELS[@]} Zebralogic models"
echo "num_steps=$NUM_STEPS save_root=$SAVE_ROOT source_field=$SOURCE_FIELD source_format=$SOURCE_FORMAT selected_sizes=$SELECTED_SIZES"

for model_label in "${MODELS[@]}"; do
  run_prepare "$model_label"
done
