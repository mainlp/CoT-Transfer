#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID=4 MODEL_NAME="openai/gpt-oss-20b" bash "$SCRIPT_DIR/run_zebralogic_single_model.sh"
