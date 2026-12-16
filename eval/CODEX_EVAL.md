# RPent 9-Environment Simulation Evaluation Guide for Codex Models (`gpt-6-astra` / `gpt-6.3-astra` · `rua-r1`)

> [简体中文版本](CODEX_EVAL.zh-CN.md) | [Main 9-Environment Simulation Standard (SGLang / Open-Weight Models)](README.md)

This guide explains how to evaluate OpenAI Codex subscription models (**`gpt-6-astra`** and **`gpt-6.3-astra`**) on the frozen **9-environment, 2,465-episode (2,464 valid) zero-leakage RPent `rua-r1` suite** using the unified `harness-v2-rl` single-tool workflow.

It uses the official **`codex app-server --stdio`** JSON-RPC 2.0 protocol with `dynamicTools` and `baseInstructions` — **no SGLang server**, **no token scraping**, **no unofficial proxy**, and **no extra Platform API billing** beyond an authenticated Codex subscription (`codex login`). Wire-payload audits verify **zero legacy `memory`/`guidance`/privileged-hint leakage**.

---

## 1. Locked Evaluation Protocol (Aligned with Base / Stage 1 / Stage 2)

Keep every parameter below unchanged for apples-to-apples comparisons against RPent Base and RL checkpoints:

| Parameter | Locked Value | Notes |
|---|---|---|
| **Git branch** | `rua-r1` | Strict `harness-v2-rl` single-tool workflow & 9-environment zero-leakage suite |
| **Target models** | `gpt-6-astra`, `gpt-6.3-astra` | Passed via `--model-name` |
| **Reasoning effort** | `xhigh` | Locked default (`--effort xhigh`) |
| **Single-turn output cap** | `8192` tokens | Locked default (`--max-output-tokens 8192`). Any turn whose `outputTokens` (including `reasoningOutputTokens`) exceeds `8192` immediately fails the episode (`success=false`, `error_kind="response_truncated"`, overriding even a same-turn success), matching Base/RL `max_tokens=8192` |
| **Turn budgets (`max_turns`)** | `40` (`libero`, `liberopro`, `metaworld`, `maniskill`, `robotwin`, `robolab`) · `50` (`robouniverse`) · `60` (`robodojo`) · `80` (`robopaint`) | Enforced automatically via `default_max_turns` (`request_limit` on exhaustion) |
| **Harness & compaction** | Codex native harness & default compaction | Native `272k` context window / `~258k` auto-compact; do not lower `--auto-compact-token-limit` unless explicitly ablating |
| **Prompt & tool protocol** | Verbatim RPent `system_prompt` (`baseInstructions`) + env tools (`dynamicTools`) | `StepToolGuard` enforces `rua-r1` single-tool protocol: `max_parallel_read_calls=1`, `max_actions_per_call=4`, `max_output_retries=1`, `include_jaw_mm=true`, `enforce_seen_views=false` |
| **Session isolation** | `ephemeral=true` + per-episode `CODEX_ROLLOUT_TRACE_ROOT` | Never pollutes interactive Codex history; saves native `codex_trace/` and lossless `schema_version: 3` `trajectory.json` directly compatible with `eval/scripts/summarize_eval.py` |

### Frozen 9-Environment Zero-Leakage Suite (2,465 Scheduled / 2,464 Valid Episodes / Model)

All nine JSONL manifests are versioned under `eval/benchmarks/tier1/` (SHA-256 & 0-leakage verified in `eval/benchmarks/tier1/manifest.json`; full details in [`eval/README.md`](README.md)):

| # | Environment (`--envs`) | Benchmark JSONL (`eval/benchmarks/tier1/`) | Episodes | `max_turns` | Default SimPool Config & Port | Anti-Leakage / Scope |
|---|---|---|---:|---:|---|---|
| 1 | `libero` | `libero_200.jsonl` | `200` | `40` | `simpool_liberopro.yaml` (`28561`) | Standard 4 suites (40 tasks × `seeds 40..44`) |
| 2 | `liberopro` | `liberopro_780.jsonl` | `780` | `40` | `simpool_liberopro.yaml` (`28561`) | 16 perturbation suites (156 valid tasks × `seeds 40..44`, 100% OOD; shares pool with `libero`) |
| 3 | `robolab` | `robolab_240.jsonl` | `240` | `40` | `simpool_robolab.yaml` (`28564`) | RoboLab-120 (64S/39M/17C) × `seeds 1000, 1001` |
| 4 | `robodojo` | `robodojo_270.jsonl` | `270` | `60` | `simpool_robodojo.yaml` (`28563`) | 54 settings × held-out official layouts **`seed=0, layout=20..24`** |
| 5 | `robouniverse` | `robouniverse_200.jsonl` | `200` | `50` | `simpool_robouniverse.yaml` (`28568`) | Stratified 100 Franka + 100 AgileX from `heldout500.csv` (100% OOD) |
| 6 | `robotwin` | `robotwin_250.jsonl` | `250` *(249 valid)* | `40` | `simpool_robotwin.yaml` (`28562`) | 50 tasks × 5 official `100000+` feasible seeds (`place_a2b_right-s100005` upstream invalid) |
| 7 | `metaworld` | `metaworld_275.jsonl` | `275` | `40` | `simpool_metaworld.yaml` (`28565`) | 45 ID × 5 unseen states (`mt1_seed=1000`) + 5 OOD unseen tasks × 10 seeds |
| 8 | `maniskill` | `maniskill_220.jsonl` | `220` | `40` | `simpool_maniskill.yaml` (`28567`) | All 22 tasks (20 single-arm + 2 dual-arm) × `seeds 1000..1009` |
| 9 | `robopaint` | `robopaint_30.jsonl` | `30` | `80` | `simpool_robopaint.yaml` (`28566` + reward `28569`) | Audited OOD 30 tasks (`robopaint-test-ood-30-v1`: 10 S1 + 10 S2 + 10 S3) |

---

## 2. Environment Setup (Hardware-Agnostic)

The evaluation splits cleanly into a **CPU-only Codex client** and a **GPU SimPool server**, which can run on the same GPU host (**Mode A**) or across two machines over SSH port forwarding (**Mode B**).

### 2.1 Client Side (Codex Driver Machine — CPU Only)

No GPU, `torch`, `sglang`, `openai_codex`, or `pydantic_ai` is required on the machine running `codex_rollout.py`.

1. **Install and sign in to Codex CLI**:
   ```bash
   codex --version
   codex login
   ```
   Verify access and remaining subscription quota:
   ```bash
   python3 -c '
   import asyncio, json, sys
   sys.path.insert(0, ".")
   from eval.scripts.codex_rollout import read_codex_rate_limits
   print(json.dumps(asyncio.run(read_codex_rate_limits()), indent=2))
   '
   ```
2. **Prepare Python `>= 3.11`** with `httpx` and `pydantic`:
   ```bash
   pip install httpx pydantic
   ```
   *(If your client uses an HTTP proxy to reach OpenAI, keep your proxy env vars active; `codex_rollout.py` automatically bypasses proxies for local `SimPool` calls.)*

### 2.2 Simulator Side (GPU Server)

Each simulator runs in its own isolated Python virtualenv supervised by `tools/rl/serve.py`.

#### Option 1 — Prebuilt Shared Bundle (Fastest)

```bash
RPENT_PUBLIC_ROOT=/path/to/shared_root \
RPENT_EVAL_STAGE=/dev/shm/rpent_eval \
ROBOPAINT_XORG_GPU=3 \
  bash eval/scripts/stage_eval_node.sh
```

#### Option 2 — From-Scratch Simulator Setup Checklist

Refer to [`robots/rl/README.md`](../robots/rl/README.md) for per-simulator installation notes:
1. **9 isolated venvs & services**: `sam3`, `libero`, `metaworld`, `maniskill`, `robopaint` + `robopaint-reward` (extract `robopaint-test-ood-30-v1.tar.gz` to `ROBOPAINT_DATASET_ROOT` and start headless Xorg on one non-Isaac GPU via `tools/rl/start_headless_xorg.sh`), `robotwin` (+ CuRobo), `robolab` (+ RoboUniverse), `robodojo`.
2. **Native GL/EGL/Vulkan**: keep simulator `LD_LIBRARY_PATH` on native host libraries (`/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64`); never prepend CUDA `compat/`.
3. **Offline Isaac Nucleus** (for air-gapped clusters): configure `/root/.nvidia-omniverse/config/omniverse.toml` pointing to local `isaac_nucleus/`.
4. **Adapt `simpool_<env>.yaml` to your GPUs**: copy `eval/configs/` to `./my_simpool_configs/`, run one SimPool at a time, **never co-locate Isaac Sim (`robolab`/`robodojo`/`robouniverse`) with `sam3` or Xorg on the same GPU**, and set `--concurrency <= workers`.

---

## 3. Running Evaluations

### 3.1 Quick 2-Episode Smoke Test (Run First)

```bash
python3 eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6-astra \
  --model-tag smoke_gpt6_astra \
  --effort xhigh \
  --max-output-tokens 8192 \
  --max-parallel-read-calls 1 \
  --envs libero \
  --config-dir /path/to/your_simpool_configs \
  --concurrency 2 \
  --limit 2 \
  --output-root ./eval_runs
```

### 3.2 Mode A — All-in-One on the GPU Host (Recommended for Full 9-Env Runs)

```bash
export RPENT_SERVE_PYTHON=/path/to/host_python_with_fastapi_uvicorn
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs

python3 -u eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6-astra \
  --model-tag gpt-6-astra_xhigh \
  --effort xhigh \
  --max-output-tokens 8192 \
  --max-parallel-read-calls 1 \
  --config-dir /path/to/your_simpool_configs \
  --concurrency <YOUR_CONCURRENCY> \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

*(For `gpt-6.3-astra`, replace `--model-name` and `--model-tag` accordingly; pass `--envs ...` to run any subset.)*

### 3.3 Mode B — Local Laptop/Mac Codex + Remote GPU SimPool (SSH Tunnel)

1. **On the GPU server**, start one simulator pool at a time:
   ```bash
   PYTHONPATH="$PWD" python3 -u tools/rl/serve.py \
     --config /path/to/your_simpool_configs/simpool_liberopro.yaml
   ```
2. **On your local machine**, forward that port via SSH:
   ```bash
   ssh -N -L 28561:127.0.0.1:28561 <gpu_server>
   ```
3. **On your local machine**, run that environment with `--remote-sim-url`:
   ```bash
   python3 -u eval/scripts/run_tier1_codex_eval.py \
     --model-name gpt-6-astra \
     --model-tag gpt-6-astra_xhigh \
     --effort xhigh \
     --max-output-tokens 8192 \
     --max-parallel-read-calls 1 \
     --envs libero \
     --remote-sim-url http://127.0.0.1:28561 \
     --concurrency <YOUR_CONCURRENCY> \
     --output-root ./eval_runs
   ```
   Repeat for the remaining 8 environments (`liberopro:28561`, `metaworld:28565`, `maniskill:28567`, `robopaint:28566`, `robotwin:28562`, `robolab:28564`, `robodojo:28563`, `robouniverse:28568`).

> **Resuming & Rate-Limit Safety**: `--resume` and `--max-rate-limit-pct 95` are enabled by default. Re-running the exact same command safely skips completed episodes (`episodes/*/trajectory.json`).

---

## 4. Generating Comparison Tables & Auditing Traces

```bash
python3 eval/scripts/summarize_eval.py \
  --runs \
    gpt-6-astra_xhigh="$RPENT_EVAL_OUTPUT_ROOT/gpt-6-astra_xhigh" \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/eval_9env_astra.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/eval_9env_astra.md"
```

### Diagnostic Artifacts Saved per Episode

Under `<output_root>/<model_tag>/<env>/episodes/<episode_key>/`:
- `trajectory.json` (`schema_version: 3`): lossless `full_messages`, exact `usage` (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`), `rollout_config`, and `outcome` (including `max_turn_output_tokens`, `turns_over_8192`, `per_turn_usage`, `non_robot_tool_calls_count`, and RoboPaint continuous `reward`).
- `codex_trace/`: native Codex rollout traces (`trace.jsonl` + payloads) via `CODEX_ROLLOUT_TRACE_ROOT`.
- `summary.json` (in `<env>/`): aggregate SR, `response_truncated` count, `infra_errors`, and before/after rate-limit usage.
