#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID=3 MODEL_NAME="Qwen/Qwen3-4B-Thinking-2507" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
