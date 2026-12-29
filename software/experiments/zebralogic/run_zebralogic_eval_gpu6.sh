#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID=6 MODEL_NAME="deepseek-ai/DeepSeek-R1-Distill-Llama-8B" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
