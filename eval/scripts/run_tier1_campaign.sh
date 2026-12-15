#!/usr/bin/env bash
# End-to-end Tier-1 Evaluation Campaign (Base -> RL checkpoint, 1 weight switch, 3,880 episodes).
# Launches sequentially in fast-to-slow env order:
#   liberopro (980) -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)
#
# Required env vars (or pass overrides):
#   BASE_MODEL=/path/to/Qwen3.8-27B
#   RL_MODEL=/path/to/checkpoint/actor/hf_checkpoint   (alias: STAGE1_MODEL)
# Optional env vars:
#   RL_MODEL_TAG           (default: stage1_step70)
#   RPENT_EVAL_WORKTREE    (default: repo root containing this script)
#   RPENT_EVAL_OUTPUT_ROOT (default: ./eval_runs)
#   RPENT_SGLANG_PYTHON    (default: python3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE="${RPENT_EVAL_WORKTREE:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
OUT_ROOT="${RPENT_EVAL_OUTPUT_ROOT:-./eval_runs}"
PY="${RPENT_SGLANG_PYTHON:-python3}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL=/path/to/Qwen3.8-27B}"
RL_MODEL="${RL_MODEL:-${STAGE1_MODEL:?Set RL_MODEL (or STAGE1_MODEL)=/path/to/checkpoint/actor/hf_checkpoint}}"
RL_MODEL_TAG="${RL_MODEL_TAG:-stage1_step70}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 1/2: qwen3.8_27b_base ==="
"$PY" -u "$WORKTREE/eval/scripts/run_tier1_eval.py" \
  --model-tag qwen3.8_27b_base \
  --model-path "$BASE_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --output-root "$OUT_ROOT" \
  "$@"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 2/2: ${RL_MODEL_TAG} ==="
"$PY" -u "$WORKTREE/eval/scripts/run_tier1_eval.py" \
  --model-tag "$RL_MODEL_TAG" \
  --model-path "$RL_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --draft-model-path "$BASE_MODEL" \
  --restart-sglang \
  --output-root "$OUT_ROOT" \
  "$@"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Generating Final Base vs ${RL_MODEL_TAG} Comparison ==="
"$PY" -u "$WORKTREE/eval/scripts/summarize_eval.py" \
  --runs \
    "qwen3.8_27b_base=$OUT_ROOT/qwen3.8_27b_base" \
    "${RL_MODEL_TAG}=$OUT_ROOT/${RL_MODEL_TAG}" \
  --tokenizer "$BASE_MODEL" \
  --out-json "$OUT_ROOT/tier1_base_vs_${RL_MODEL_TAG}.json" \
  --out-md "$OUT_ROOT/tier1_base_vs_${RL_MODEL_TAG}.md"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Finished! ==="
