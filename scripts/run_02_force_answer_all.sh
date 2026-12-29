#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo '=== AIME: progressive force-answer ==='
bash "$ROOT_DIR/software/experiments/aime24-26/run_progressive_prefill_force_answer_all_5samples.sh"

echo '=== MMLU-Pro: progressive force-answer ==='
bash "$ROOT_DIR/software/experiments/mmlu-pro/run_progressive_prefill_force_answer_target12_5samples.sh"

echo '=== ZebraLogic: progressive force-answer ==='
bash "$ROOT_DIR/software/experiments/zebralogic/run_progressive_prefill_force_answer_target12_5samples.sh"

echo 'Progressive force-answer experiments completed.'
