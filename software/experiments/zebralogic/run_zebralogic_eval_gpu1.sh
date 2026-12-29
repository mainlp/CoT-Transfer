#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID=1 MODEL_NAME="Qwen/Qwen3-0.6B" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
GPU_ID=1 MODEL_NAME="Qwen/Qwen3-1.7B" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
