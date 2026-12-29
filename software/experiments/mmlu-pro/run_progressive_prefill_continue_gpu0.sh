#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/progressive_prefill_continue_common.sh"

GPU_ID="${GPU_ID:-0}"

echo "Launching MMLU-Pro continue experiments on GPU ${GPU_ID}"
echo "Subjects=$SELECTED_SUBJECTS num_steps=$NUM_STEPS save_root=$SAVE_ROOT"
echo "Model pairs: 2"

run_progressive_prefill_continue "Qwen3-1.7B" "Qwen3-0.6B" "$GPU_ID"
run_progressive_prefill_continue "Qwen3-4B" "Qwen3-0.6B" "$GPU_ID"

echo "Completed GPU ${GPU_ID} tasks"
