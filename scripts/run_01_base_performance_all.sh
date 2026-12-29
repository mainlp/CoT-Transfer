#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo '=== AIME: base performance ==='
bash "$ROOT_DIR/software/experiments/aime24-26/run_aime_2024_2026_i_ii_all_models.sh"
echo '=== AIME: prepare progressive prefixes ==='
bash "$ROOT_DIR/software/experiments/aime24-26/run_prepare_progressive_prefixes_all.sh"

echo '=== MMLU-Pro: base performance ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_mmlu_pro_all_models.sh"
echo '=== MMLU-Pro: force answer from full trace ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_mmlu_pro_all_models_force_from_full_sample1to5.sh"
echo '=== MMLU-Pro: prepare progressive prefixes ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_prepare_progressive_prefixes_all.sh"

echo '=== ZebraLogic: base performance ==='
bash "$ROOT_DIR/software/experiments/zebralogic/run_zebralogic_all_models.sh"
echo '=== ZebraLogic: force answer from full trace ==='
bash "$ROOT_DIR/software/experiments/zebralogic/run_zebralogic_all_models_force_from_full_sample1to5.sh"
echo '=== ZebraLogic: prepare progressive prefixes ==='
bash "$ROOT_DIR/software/experiments/zebralogic/run_prepare_progressive_prefixes_all.sh"

echo 'Base performance, full-trace force-answer, and prefix preparation completed.'
