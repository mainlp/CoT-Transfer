#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ID="${GPU_ID:-0}"

# Sequential by default so the standalone submission works on one GPU.
# Set GPU_ID to select the visible GPU; run separate model commands manually
# if parallel execution across several GPUs is desired.
models=(
  "Qwen/Qwen3-0.6B"
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-4B-Thinking-2507"
  "openai/gpt-oss-20b"
  "HuggingFaceTB/SmolLM3-3B"
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
)

for model in "${models[@]}"; do
  GPU_ID="$GPU_ID" MODEL_NAME="$model" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
done
