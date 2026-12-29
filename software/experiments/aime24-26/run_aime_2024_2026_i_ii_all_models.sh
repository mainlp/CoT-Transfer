#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS=(
  "Qwen/Qwen3-0.6B"
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-4B-Thinking-2507"
  "openai/gpt-oss-20b"
  "HuggingFaceTB/SmolLM3-3B"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
)

for MODEL_NAME in "${MODELS[@]}"; do
  MODEL_NAME="$MODEL_NAME" RUN_MODE="full" bash "$SCRIPT_DIR/run_aime_2024_2026_i_ii_single_model.sh"
done
