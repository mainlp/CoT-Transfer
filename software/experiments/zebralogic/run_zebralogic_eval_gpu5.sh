#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID=5 MODEL_NAME="HuggingFaceTB/SmolLM3-3B" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
