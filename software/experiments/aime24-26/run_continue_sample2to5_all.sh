#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONTINUE_NUM_SAMPLES="${CONTINUE_NUM_SAMPLES:-4}"
export CONTINUE_SAMPLE_IDX_OFFSET="${CONTINUE_SAMPLE_IDX_OFFSET:-1}"

echo "Running AIME continue samples 2-5 with vLLM n=${CONTINUE_NUM_SAMPLES}."
echo "Outputs will use the default non-overwriting suffix: _continue_sample2to5.json"

"$SCRIPT_DIR/run_continue_target12_all.sh"
