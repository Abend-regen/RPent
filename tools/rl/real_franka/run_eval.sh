#!/usr/bin/env bash
# Clean CLI runner for Real-Franka zero-shot evaluation (single right/left arm or dual-arm).
# Supports per-turn --max-response-tokens (default: 16384 for Base to avoid truncation, 8192 for Step120).
#
# Examples:
#   ./run_eval.sh --model step120 --arm right --reset --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model base --max-response-tokens 16384 --arm right --reset --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model step120 --arm dual --confirm --task "Hand over the cube from right hand to left hand."
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
SAM3_ENDPOINT="${RPENT_SAM3_ENDPOINT:-http://127.0.0.1:44879}"
CONFIG_DIR="${RPENT_RL_CONFIG_DIR:-${REPO_DIR}/robots/rl/configs}"
RUNS_DIR="${RPENT_RUNS_DIR:-${REPO_DIR}/runs/real_franka}"
BASE_URL_DEFAULT="${RPENT_VLM_BASE_URL:-http://127.0.0.1:30100/v1}"
STEP120_URL_DEFAULT="${RPENT_VLM_STEP120_URL:-http://127.0.0.1:30121/v1}"

MODEL_PRESET="step120"
MODEL_URL=""
MODEL_NAME=""
CONFIG_YAML=""
ARM_MODE="right"
TASK="Pick up the red cube and place it onto the white plate."
MAX_TURNS=40
MAX_RESPONSE_TOKENS=""
TEMPERATURE=""
CONFIRM_FLAG="--no-confirm"
DO_RESET=0
OUTPUT_DIR=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_eval.sh [options]

Model selection:
  --model <step120|base>          Preset model (default: step120)
                                    step120 -> $RPENT_VLM_STEP120_URL (Qwen3.8-27B-Step120, default 8192 tok/turn)
                                    base    -> $RPENT_VLM_BASE_URL    (Qwen3.8-27B-Base,    default 16384 tok/turn)
  --model-url <URL>               Custom OpenAI-compatible /v1 endpoint (overrides --model)
  --model-name <NAME>             Custom served-model-name (overrides --model)

Inference budgets:
  --max-response-tokens <N>       Turn-level max output tokens (alias: --max-tokens)
                                    Defaults: base=16384 (16k), step120=8192
  --max-turns <N>                 Max conversation turns (default: 40, aligned with RL)
  --temperature <T>               Sampling temperature override (default from YAML: 0.2)

Task & robot controls:
  --task "<PROMPT>"               English instruction (match tabletop object color/name for SAM3!)
  --arm <right|left|dual>         Single right arm / single left arm / dual arm (default: right)
  --config <YAML>                 Explicit RL or rig YAML path (overrides default per-arm YAML)
  --reset                         Open gripper(s) and reset robot to home before running
  --confirm                       Require interactive Enter confirmation before every move_to
  --no-confirm                    Autonomous motion (default; type s+Enter=success, f+Enter=stop)
  --output-dir <DIR>              Artifact directory (default: $RPENT_RUNS_DIR/eval_<model>_<arm>_<ts>)
  -h, --help                      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)                MODEL_PRESET="$2"; shift 2 ;;
    --model-url)            MODEL_URL="$2"; shift 2 ;;
    --model-name)           MODEL_NAME="$2"; shift 2 ;;
    --config)               CONFIG_YAML="$2"; shift 2 ;;
    --arm)                  ARM_MODE="$2"; shift 2 ;;
    --task)                 TASK="$2"; shift 2 ;;
    --max-turns)            MAX_TURNS="$2"; shift 2 ;;
    --max-response-tokens|--max-tokens)
                            MAX_RESPONSE_TOKENS="$2"; shift 2 ;;
    --temperature)          TEMPERATURE="$2"; shift 2 ;;
    --reset)                DO_RESET=1; shift ;;
    --confirm)              CONFIRM_FLAG=""; shift ;;
    --no-confirm)           CONFIRM_FLAG="--no-confirm"; shift ;;
    --output-dir)           OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help)              usage; exit 0 ;;
    *)                      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "${MODEL_PRESET}" in
  step120)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${STEP120_URL_DEFAULT}"
    [[ -z "${MODEL_NAME}" ]]          && MODEL_NAME="Qwen3.8-27B-Step120"
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
  base)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${BASE_URL_DEFAULT}"
    [[ -z "${MODEL_NAME}" ]]          && MODEL_NAME="Qwen3.8-27B-Base"
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="16384"
    ;;
  *)
    if [[ -z "${MODEL_URL}" || -z "${MODEL_NAME}" ]]; then
      echo "Unknown --model '${MODEL_PRESET}'. Choose step120/base or pass --model-url and --model-name." >&2
      exit 2
    fi
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
esac

MODE_ARGS=()
case "${ARM_MODE}" in
  right)
    RESET_ARG="right"
    MODE_ARGS=(--mode single --active-arm right)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_single.example.yaml"
    ;;
  left)
    RESET_ARG="left"
    MODE_ARGS=(--mode single --active-arm left)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_single.example.yaml"
    ;;
  dual)
    RESET_ARG="both"
    MODE_ARGS=(--mode dual)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_dual.example.yaml"
    ;;
  *)
    echo "Unknown --arm '${ARM_MODE}'. Choose right / left / dual." >&2
    exit 2
    ;;
esac

if [[ ! -f "${CONFIG_YAML}" ]]; then
  echo "[run_eval] Error: config YAML not found: ${CONFIG_YAML}" >&2
  exit 1
fi

# Pre-flight connectivity checks
if ! curl -sS --max-time 3 "http://${ENV_HOST}:${ENV_PORT}/call" \
    -H "Content-Type: application/json" \
    -d '{"method":"env.get_env_meta"}' 2>/dev/null | grep -q '"ok": true'; then
  echo "[run_eval] Error: hardware RPC http://${ENV_HOST}:${ENV_PORT} is down. Run start_env_server.sh first." >&2
  exit 1
fi

if ! curl -sS --max-time 5 "${MODEL_URL}/models" 2>/dev/null | grep -q "${MODEL_NAME}"; then
  echo "[run_eval] Error: VLM endpoint ${MODEL_URL} unreachable or missing model '${MODEL_NAME}'." >&2
  exit 1
fi

if [[ "${DO_RESET}" -eq 1 ]]; then
  "${SCRIPT_DIR}/reset_robot.sh" "${RESET_ARG}"
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  TS=$(date +"%Y%m%d_%H%M%S")
  OUTPUT_DIR="${RUNS_DIR}/eval_${MODEL_PRESET}_${ARM_MODE}_${TS}"
fi

CMD=(
  "${PYTHON_BIN}" -u tools/rl/run_real_franka.py
  --config "${CONFIG_YAML}"
  "${MODE_ARGS[@]}"
  --env-endpoint "http://${ENV_HOST}:${ENV_PORT}"
  --sam3-endpoint "${SAM3_ENDPOINT}"
  --model-url "${MODEL_URL}"
  --model-name "${MODEL_NAME}"
  --task "${TASK}"
  --max-turns "${MAX_TURNS}"
  --max-response-tokens "${MAX_RESPONSE_TOKENS}"
  --output-dir "${OUTPUT_DIR}"
)
[[ -n "${CONFIRM_FLAG}" ]] && CMD+=("${CONFIRM_FLAG}")
[[ -n "${TEMPERATURE}" ]]  && CMD+=(--temperature "${TEMPERATURE}")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "============================================================"
echo "  Repo dir            : ${REPO_DIR}"
echo "  Config YAML         : ${CONFIG_YAML}"
echo "  Arm mode            : ${ARM_MODE}"
echo "  Model endpoint      : ${MODEL_NAME} @ ${MODEL_URL}"
echo "  Max response tokens : ${MAX_RESPONSE_TOKENS} / turn"
echo "  Max turns           : ${MAX_TURNS}  (s+Enter=success, f+Enter=stop)"
echo "  Task                : ${TASK}"
echo "  Output dir          : ${OUTPUT_DIR}"
echo "============================================================"

cd "${REPO_DIR}"
exec env PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${CMD[@]}"
