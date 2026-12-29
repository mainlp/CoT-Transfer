#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export START_SAMPLE_IDX="${START_SAMPLE_IDX:-2}"
export END_SAMPLE_IDX="${END_SAMPLE_IDX:-5}"
export SOURCE_SAMPLE_SUFFIX="${SOURCE_SAMPLE_SUFFIX:-sample2to5}"
export FORCE_ANSWER_NUM_SAMPLES="${FORCE_ANSWER_NUM_SAMPLES:-1}"
export PRESERVE_SOURCE_SAMPLE_IDX="${PRESERVE_SOURCE_SAMPLE_IDX:-true}"

echo "Running AIME force-answer from continue samples ${START_SAMPLE_IDX}-${END_SAMPLE_IDX}."
echo "Sources use suffix: _continue_${SOURCE_SAMPLE_SUFFIX}.json"
echo "Outputs use suffix: _force_answer_from_continue_sample${START_SAMPLE_IDX}to${END_SAMPLE_IDX}.json"

"$SCRIPT_DIR/run_aime_2024_2026_i_ii_all_models_force_from_continue_sample1to5.sh" "$@"
