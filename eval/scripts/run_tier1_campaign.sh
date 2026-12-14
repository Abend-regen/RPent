#!/usr/bin/env bash
# End-to-end Tier-1 Evaluation Campaign (Base -> RL checkpoint, 1 weight switch, 3,880 episodes).
# Launches sequentially in fast-to-slow env order:
#   liberopro (980) -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)
#
# Required env vars (or pass overrides):
#   BASE_MODEL=/path/to/Qwen3.8-27B
#   STAGE1_MODEL=/path/to/global_step_80/actor/hf_checkpoint
# Optional env vars:
#   RPENT_EVAL_WORKTREE   (default: repo root containing this script)
#   RPENT_EVAL_OUTPUT_ROOT (default: ./eval_runs)
#   RPENT_SGLANG_PYTHON   (default: python3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE="${RPENT_EVAL_WORKTREE:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
OUT_ROOT="${RPENT_EVAL_OUTPUT_ROOT:-./eval_runs}"
PY="${RPENT_SGLANG_PYTHON:-python3}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL=/path/to/Qwen3.8-27B}"
STAGE1_MODEL="${STAGE1_MODEL:?Set STAGE1_MODEL=/path/to/checkpoint/actor/hf_checkpoint}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 1/2: qwen3.8_27b_base ==="
"$PY" -u "$WORKTREE/eval/scripts/run_tier1_eval.py" \
  --model-tag qwen3.8_27b_base \
  --model-path "$BASE_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --output-root "$OUT_ROOT" \
  "$@"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 2/2: stage1_step80 ==="
"$PY" -u "$WORKTREE/eval/scripts/run_tier1_eval.py" \
  --model-tag stage1_step80 \
  --model-path "$STAGE1_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --draft-model-path "$BASE_MODEL" \
  --restart-sglang \
  --output-root "$OUT_ROOT" \
  "$@"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Generating Final Base vs Stage 1 Comparison ==="
"$PY" -u "$WORKTREE/eval/scripts/summarize_eval.py" \
  --runs \
    "qwen3.8_27b_base=$OUT_ROOT/qwen3.8_27b_base" \
    "stage1_step80=$OUT_ROOT/stage1_step80" \
  --tokenizer "$BASE_MODEL" \
  --out-json "$OUT_ROOT/tier1_base_vs_stage1_step80.json" \
  --out-md "$OUT_ROOT/tier1_base_vs_stage1_step80.md"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Finished! ==="
