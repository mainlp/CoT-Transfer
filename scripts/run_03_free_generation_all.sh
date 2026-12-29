#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo '=== AIME: free generation / continue sample1to5 ==='
CONTINUE_NUM_SAMPLES="${CONTINUE_NUM_SAMPLES:-5}" \
CONTINUE_SAMPLE_IDX_OFFSET="${CONTINUE_SAMPLE_IDX_OFFSET:-0}" \
bash "$ROOT_DIR/software/experiments/aime24-26/run_continue_target12_all.sh"
echo '=== AIME: force-answer from continue sample1to5 ==='
bash "$ROOT_DIR/software/experiments/aime24-26/run_aime_2024_2026_i_ii_all_models_force_from_continue_sample1to5.sh"

echo '=== MMLU-Pro: free generation / continue sample1to5 ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_mmlu_pro_all_models_continue_sample1to5.sh"
echo '=== MMLU-Pro: force-answer from continue sample1to5 ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_mmlu_pro_all_models_force_answer_from_continue.sh"

echo '=== ZebraLogic: free generation / continue ==='
CONTINUE_NUM_SAMPLES="${CONTINUE_NUM_SAMPLES:-5}" \
CONTINUE_SAMPLE_IDX_OFFSET="${CONTINUE_SAMPLE_IDX_OFFSET:-0}" \
bash "$ROOT_DIR/software/experiments/zebralogic/run_progressive_prefill_continue_all.sh"
echo '=== ZebraLogic: force-answer from continue sample1to5 ==='
bash "$ROOT_DIR/software/experiments/zebralogic/run_zebralogic_all_models_force_from_continue_sample1to5.sh"

echo 'Free-generation and force-answer-from-continue experiments completed.'
