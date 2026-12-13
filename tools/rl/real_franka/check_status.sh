#!/usr/bin/env bash
# Read-only health check for Real-Franka RPC, SAM3, VLM SGLang endpoints, and arm joint health.
# Never moves the physical robot.
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
SAM3_PORT="${RPENT_SAM3_PORT:-44879}"
BASE_PORT="${RPENT_VLM_BASE_PORT:-30100}"
STEP120_PORT="${RPENT_VLM_STEP120_PORT:-30121}"

echo "================ Real-Franka & VLM Service Check ================"

check_tcp() {
  local name="$1" port="$2"
  if ss -tln 2>/dev/null | grep -q ":${port} "; then
    echo "  [OK]   ${name} (port ${port} listening)"
  else
    echo "  [DOWN] ${name} (port ${port} NOT listening)"
  fi
}

check_tcp "SAM3 Segmentation Service " "${SAM3_PORT}"
check_tcp "Franka Hardware RPC Server" "${ENV_PORT}"

echo ""
echo "--- VLM OpenAI Endpoints (SGLang / SSH Tunnel) ---"
for item in "${BASE_PORT}:Qwen3.8-27B-Base" "${STEP120_PORT}:Qwen3.8-27B-Step120"; do
  port="${item%%:*}"
  expected="${item##*:}"
  resp=$(curl -sS --max-time 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null || true)
  if echo "${resp}" | grep -q "${expected}"; then
    echo "  [OK]   http://127.0.0.1:${port}/v1 -> ${expected}"
  elif echo "${resp}" | grep -q '"data"'; then
    echo "  [WARN] http://127.0.0.1:${port}/v1 reachable, but model != ${expected}"
  else
    echo "  [DOWN] http://127.0.0.1:${port}/v1 (expected ${expected})"
  fi
done

echo ""
echo "--- Arm Joint Health (read-only) ---"
if curl -sS --max-time 3 "http://${ENV_HOST}:${ENV_PORT}/call" \
    -H "Content-Type: application/json" \
    -d '{"method":"env.get_env_meta"}' 2>/dev/null | grep -q '"ok": true'; then
  PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" - "${ENV_HOST}" "${ENV_PORT}" <<'PY'
import sys
from rpent.utils.rpc.http_rpc import HttpRpcClient
from robots.dual_franka.env_client import DualFrankaEnvClient

host, port = sys.argv[1], sys.argv[2]
try:
    client = DualFrankaEnvClient(HttpRpcClient(f"http://{host}:{port}"), reset_on_connect=False)
    st = client.get_robot_state()
    for side in ("left", "right"):
        jh = st["joint_health"][side]
        gp = st[f"{side}_arm"]["gripper_position"]
        print(
            f"  [{side:5s}] status={jh['status']} drift_l2={jh['drift_l2']:.5f} "
            f"gripper={gp * 1000:.1f}mm errors={jh['native']['current_errors']}"
        )
except Exception as exc:
    msg = str(exc).splitlines()[0]
    print(f"  [WARN] Robot worker disconnected or reflex-halted; restart via start_env_server.sh ({msg})")
PY
else
  echo "  [SKIP] env_server on ${ENV_HOST}:${ENV_PORT} is not running"
fi
echo "================================================================="
