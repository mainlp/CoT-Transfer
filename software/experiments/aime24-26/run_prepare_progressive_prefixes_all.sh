#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/progressive_prefill_common.sh"

prepare_one() {
  local model_label="$1"
  local include_zero_step="${2:-0}"

  PREPARE_INCLUDE_ZERO_STEP="$include_zero_step" run_prepare_progressive_prefixes "$model_label"
}

prepare_one "Qwen3-1.7B" 1
prepare_one "Qwen3-0.6B" 1
prepare_one "Qwen3-4B" 1
prepare_one "Qwen3-4B-Thinking-2507" 1
prepare_one "gpt-oss-20b" 1
prepare_one "SmolLM3-3B" 1
prepare_one "DeepSeek-R1-Distill-Llama-8B" 1
