# RPent Tier-1 5-Environment Evaluation Guide for Codex Models (`gpt-6-astra` / `gpt-6.3-astra`)

> [简体中文版本](CODEX_EVAL.zh-CN.md) | [Main Tier-1 Evaluation Guide (SGLang / Open-Weight Models)](README.md)

This guide explains how to evaluate OpenAI Codex subscription models (**`gpt-6-astra`** and **`gpt-6.3-astra`**) on the exact same frozen 5-environment, 1,940-episode RPent Tier-1 benchmark suite using the RPent Harness v2 workflow (`view_env`, `segment`, `back_project`, `execute_actions`).

It uses the official, documented **`codex app-server --stdio`** JSON-RPC 2.0 protocol with `dynamicTools` and `baseInstructions` — **no SGLang server**, **no token scraping**, **no unofficial proxy**, and **no extra Platform API billing** beyond an authenticated Codex subscription (`codex login`).

---

## 1. Locked Evaluation Protocol (`gpt-6-astra` / `gpt-6.3-astra`)

Keep every parameter below unchanged for official apples-to-apples comparisons against RPent Base and RL checkpoints:

| Parameter | Locked Value | Notes |
|---|---|---|
| **Target models** | `gpt-6-astra`, `gpt-6.3-astra` | Passed via `--model-name` |
| **Reasoning effort** | `xhigh` | Locked default (`--effort xhigh`) |
| **Single-turn output cap** | `8192` tokens | Locked default (`--max-output-tokens 8192`). Any turn whose `outputTokens` (including `reasoningOutputTokens`) exceeds `8192` immediately terminates the episode as failure (`success=false`, `error_kind="response_truncated"`), matching Base/RL `max_tokens=8192` |
| **Turn budgets (`max_turns`)** | `40` (`liberopro`, `robotwin`, `robolab`) · `50` (`robouniverse`) · `60` (`robodojo`) | Enforced automatically via `default_max_turns` (`request_limit` on exhaustion) |
| **Harness & compaction** | Codex native harness & default compaction | Native `272k` context window / `~258k` auto-compact; do not lower `--auto-compact-token-limit` unless explicitly ablating |
| **Prompt & 4-tool protocol** | Verbatim RPent `system_prompt` (`baseInstructions`) + 4 RPent tools (`dynamicTools`) | Strict 3-tier `StepToolGuard` enforces `max_actions_per_call=4`, `max_parallel_read_calls=8`, `max_output_retries=1`, `include_jaw_mm=true`, and `33a11aa` `seen_views` rules |
| **Session isolation** | `ephemeral=true` + per-episode `CODEX_ROLLOUT_TRACE_ROOT` | Never pollutes your interactive Codex history; saves native `codex_trace/` and lossless `schema_version: 3` `trajectory.json` directly compatible with `eval/scripts/summarize_eval.py` |

### Frozen 5-Environment Tier-1 Suite (1,940 Episodes / Model)

All five JSONL manifests are versioned under `eval/benchmarks/tier1/` (verified 0 overlap with RL training splits in `eval/benchmarks/tier1/manifest.json`):

| Environment | Benchmark JSONL | Episodes | `max_turns` | Default SimPool Port |
|---|---|---:|---:|---:|
| **LIBERO-PRO** | `eval/benchmarks/tier1/liberopro_980.jsonl` | `980` | `40` | `28561` |
| **RoboTwin 2.0** | `eval/benchmarks/tier1/robotwin_250.jsonl` | `250` *(249 valid)* | `40` | `28562` |
| **RoboLab-120** | `eval/benchmarks/tier1/robolab_240.jsonl` | `240` | `40` | `28564` |
| **RoboDojo** | `eval/benchmarks/tier1/robodojo_270.jsonl` | `270` | `60` | `28563` |
| **RoboUniverse** | `eval/benchmarks/tier1/robouniverse_200.jsonl` | `200` | `50` | `28568` |

---

## 2. Environment Setup (Hardware-Agnostic)

The evaluation splits cleanly into two sides that can run **on the same GPU machine** (Mode A) or **across two machines over SSH port forwarding** (Mode B, e.g., `codex` on your laptop + SimPool on a GPU server):

### 2.1 Client Side (Codex Driver Machine — CPU Only)

No GPU, `torch`, `sglang`, `openai_codex`, or `pydantic_ai` is required on the machine running `codex_rollout.py`.

1. **Install and sign in to Codex CLI**:
   ```bash
   codex --version
   codex login
   ```
   Verify your subscription can access `gpt-6-astra` and `gpt-6.3-astra` and check remaining quota:
   ```bash
   python3 -c '
   import asyncio, json, sys
   sys.path.insert(0, ".")
   from eval.scripts.codex_rollout import read_codex_rate_limits
   print(json.dumps(asyncio.run(read_codex_rate_limits()), indent=2))
   '
   ```
2. **Prepare a lightweight Python `>= 3.11` environment** with `httpx` and `pydantic`:
   ```bash
   pip install httpx pydantic
   ```
   *(If running from a machine behind an HTTP proxy, keep your proxy env vars active so `codex` reaches OpenAI; `codex_rollout.py` automatically bypasses proxies for local `SimPool` calls via `trust_env=False` and `NO_PROXY=127.0.0.1,localhost`.)*

### 2.2 Simulator Side (GPU Server)

Each simulator runs in its own isolated Python virtualenv supervised by `tools/rl/serve.py`. Follow whichever path matches your environment:

#### Option 1 — Prebuilt Shared Bundle (Fastest)

If your team already maintains shared simulator venvs and assets under `$RPENT_PUBLIC_ROOT` (`envs/`, `assets/`, `models/sam3/sam3.pt`, `repos/`), stage them into node-local tmpfs once per boot:

```bash
RPENT_PUBLIC_ROOT=/path/to/shared_root \
RPENT_EVAL_STAGE=/dev/shm/rpent_eval \
  bash eval/scripts/stage_eval_node.sh
```

#### Option 2 — From-Scratch Simulator Setup Checklist

If provisioning a fresh GPU host from scratch, configure the following components (refer to [`robots/rl/README.md`](../robots/rl/README.md) for detailed simulator notes):

1. **Isolated Python environments**:
   - `sam3`: SAM3 perception server (`sam3.pt` checkpoint)
   - `libero`: LIBERO-PRO (`LIBERO_TYPE=pro`, MuJoCo EGL, `LIBERO_CONFIG_PATH`)
   - `robotwin`: RoboTwin 2.0 + SAPIEN/Vulkan + CuRobo (`ROBOTWIN_ASSETS_PATH`)
   - `robolab`: Isaac Sim 5.x + RoboLab (`requirements/rl-robolab.txt`) and RoboUniverse (`requirements/rl-robouniverse.txt`, `ROBOUNIVERSE_DATA_ROOT`, `ROBOUNIVERSE_RLINF_ROOT`, `RPENT_ROBOUNIVERSE_ASSET_CACHE`)
   - `robodojo`: Isaac Sim 5.x + RoboDojo (`requirements/robodojo-override.txt`, `ROBODOJO_ASSETS_ROOT`, `ROBODOJO_MESH_STORE_DIR`)
2. **Native graphics & Vulkan runtime**:
   - Keep simulator `LD_LIBRARY_PATH` on native host GL/Vulkan libraries (e.g. `/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64`). Never prepend CUDA forward-compat `compat/` paths into simulator workers.
   - Verify Vulkan/EGL works on every GPU you assign to `robotwin`, `robolab`, `robodojo`, or `robouniverse`.
3. **Offline Isaac Sim Nucleus alias** (required in air-gapped environments for `robolab` / `robodojo` / `robouniverse`):
   Create `/root/.nvidia-omniverse/config/omniverse.toml` pointing Nucleus S3 URLs to your local `isaac_nucleus/` directory (see `robots/rl/README.md` Pre-Flight Checklist).
4. **Adapt `simpool_<env>.yaml` to your GPUs**:
   Copy `eval/configs/` to a custom directory (e.g. `./my_simpool_configs/`) and edit only the paths, `gpus`, and `workers` in each `simpool_<env>.yaml` to match your hardware:
   - **One environment at a time**: run only one SimPool at a time to maximize VRAM headroom.
   - **Strict Isaac GPU isolation**: for `robolab`, `robodojo`, and `robouniverse`, **never co-locate Isaac Sim (CUDA MPS + Vulkan) with `sam3` or Xorg on the same GPU**. Put Isaac workers on dedicated GPU(s) and `sam3` on a separate GPU whenever you have `>= 2` GPUs.
   - **Sizing workers & concurrency**: scale `workers` to your per-GPU VRAM (lightweight EGL/SAPIEN pools fit many workers per GPU; Isaac Sim workers need several GiB each), and always set `--concurrency` on the Codex driver to `<= workers`.

---

## 3. Running Evaluations

### 3.1 Quick Smoke Test (Verify End-to-End First)

Always run a 2-episode smoke test before launching a full benchmark:

```bash
python3 eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6.3-astra \
  --model-tag smoke_gpt63_astra \
  --effort xhigh \
  --max-output-tokens 8192 \
  --envs liberopro \
  --config-dir /path/to/your_simpool_configs \
  --concurrency 2 \
  --limit 2 \
  --output-root ./eval_runs
```

### 3.2 Mode A — All-in-One on the GPU Host (Recommended for Full 5-Env Runs)

`run_tier1_codex_eval.py` automatically launches one SimPool at a time, runs `codex_rollout.py` with `--resume` (up to 4 sweeps for transient infra retries), writes per-env `eval_summary.{json,md}`, tears down the SimPool cleanly, and proceeds to the next environment.

```bash
export RPENT_SERVE_PYTHON=/path/to/host_python_with_fastapi_uvicorn
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs

# 1. Evaluate gpt-6-astra (all 5 Tier-1 envs, 1,940 episodes)
python3 -u eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6-astra \
  --model-tag gpt-6-astra_xhigh \
  --effort xhigh \
  --max-output-tokens 8192 \
  --config-dir /path/to/your_simpool_configs \
  --concurrency <YOUR_CONCURRENCY> \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"

# 2. Evaluate gpt-6.3-astra (all 5 Tier-1 envs, 1,940 episodes)
python3 -u eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6.3-astra \
  --model-tag gpt-6.3-astra_xhigh \
  --effort xhigh \
  --max-output-tokens 8192 \
  --config-dir /path/to/your_simpool_configs \
  --concurrency <YOUR_CONCURRENCY> \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

### 3.3 Mode B — Local Laptop/Mac Codex + Remote GPU SimPool (SSH Tunnel)

When `codex` is logged in on your local workstation while simulators run on a remote GPU server:

1. **On the GPU server**, start one simulator pool at a time:
   ```bash
   PYTHONPATH="$PWD" python3 -u tools/rl/serve.py \
     --config /path/to/your_simpool_configs/simpool_liberopro.yaml
   ```
2. **On your local machine**, forward that simulator port via SSH:
   ```bash
   ssh -N -L 28561:127.0.0.1:28561 <gpu_server>
   ```
3. **On your local machine**, run `run_tier1_codex_eval.py --remote-sim-url` (or `codex_rollout.py` directly):
   ```bash
   python3 -u eval/scripts/run_tier1_codex_eval.py \
     --model-name gpt-6.3-astra \
     --model-tag gpt-6.3-astra_xhigh \
     --effort xhigh \
     --max-output-tokens 8192 \
     --envs liberopro \
     --remote-sim-url http://127.0.0.1:28561 \
     --concurrency <YOUR_CONCURRENCY> \
     --output-root ./eval_runs
   ```
   Repeat for `robotwin` (`28562`), `robolab` (`28564`), `robodojo` (`28563`), and `robouniverse` (`28568`).

> **Resuming & Rate-Limit Safety**: Every run enables `--resume` by default. If interrupted or paused by `--max-rate-limit-pct` (default `95%` of the 7-day Codex window), simply re-run the exact same command later — completed episodes (`episodes/*/trajectory.json`) are skipped automatically.

---

## 4. Generating Comparison Tables & Auditing Traces

Generate a unified side-by-side Markdown + JSON report across `gpt-6-astra`, `gpt-6.3-astra`, and any Base/RL checkpoints:

```bash
python3 eval/scripts/summarize_eval.py \
  --runs \
    gpt-6-astra_xhigh="$RPENT_EVAL_OUTPUT_ROOT/gpt-6-astra_xhigh" \
    gpt-6.3-astra_xhigh="$RPENT_EVAL_OUTPUT_ROOT/gpt-6.3-astra_xhigh" \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/tier1_astra_comparison.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/tier1_astra_comparison.md"
```

### Diagnostic Artifacts Saved per Episode

Under `<output_root>/<model_tag>/<env>/episodes/<episode_key>/`:
- `trajectory.json` (`schema_version: 3`): lossless `full_messages`, `usage` (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`), `rollout_config`, and `outcome` (including `max_turn_output_tokens`, `turns_over_8192`, `per_turn_usage`, `non_robot_tool_calls_count`).
- `codex_trace/`: native Codex rollout traces (`trace.jsonl` + payloads) via `CODEX_ROLLOUT_TRACE_ROOT`, useful for auditing exact `functions.exec` JS code, image forwarding, and any protocol errors.
- `summary.json` (in `<env>/`): aggregate SR, `response_truncated` count, `infra_errors`, and `rate_limit_used_pct_before/after`.
