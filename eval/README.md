# RPent Tier-1 Multi-Environment Simulation Evaluation Suite

Reusable, deterministic, RL-aligned (**v2 unified**) simulation evaluation harness built on `RPent` (`rpent-harness-v2`), sharing identical sampling, dynamic history compaction (`10 / 4 / 4`), turn budgets, and tool-calling protocol semantics with `robots/rl/sft/rollout.py`, `tools/rl/run_real_franka.py`, and `tools/rl/run_real_arx.py`.

This guide enables any user with a released HuggingFace checkpoint (e.g., `Qwen3.8-27B` Base or any Stage 1 / Stage 2 / Stage 3 `actor/hf_checkpoint`) to reproduce the **exact same 5-environment, 1,940-episode Tier-1 benchmark suite** with zero ambiguity.

---

## 1. Directory Layout

All five frozen benchmark manifests (`*.jsonl`) and their SHA-256 verification metadata (`manifest.json`) are committed directly under `eval/benchmarks/tier1/`:

```text
eval/
├── README.md                                  # This guide (protocol, exact benchmarks/seeds, reproduction steps)
├── CODEX_EVAL.md                              # Codex subscription eval guide for gpt-6-astra / gpt-6.3-astra (EN)
├── CODEX_EVAL.zh-CN.md                        # Codex subscription eval guide for gpt-6-astra / gpt-6.3-astra (ZH)
├── EXPERIMENTS.md                             # Official v2 evaluation ledger (+ archived v1 runs)
├── benchmarks/tier1/
│   ├── build_tier1_benchmarks.py              # Deterministic generator + hard 0-train-overlap validator
│   ├── manifest.json                          # Full SHA-256 checksums, task/seed breakdowns, 0-overlap proofs
│   ├── liberopro_980.jsonl                    # 20 suites (196 valid tasks) x seeds 40..44 (980 eps)
│   ├── robotwin_250.jsonl                     # 50 tasks x 5 official 100000+ feasible seeds (250 eps, 249 valid)
│   ├── robolab_240.jsonl                      # RoboLab-120 (64S / 39M / 17C) x seeds 1000, 1001 (240 eps)
│   ├── robodojo_270.jsonl                     # 54 settings (42 official tasks, 5 dims) x seed=0 layout=0..4 (270 eps)
│   └── robouniverse_200.jsonl                 # 100 Franka + 100 AgileX stratified from heldout500.csv (200 eps)
├── configs/
│   ├── simpool_liberopro.yaml                 # GPUs [0,1,2,3] 128w + SAM3 [2,3]
│   ├── simpool_robotwin.yaml                  # GPUs [0,1,2,3] 80w + CuRobo [0..3] + SAM3 [2,3]
│   ├── simpool_robolab.yaml                   # Strict isolation: GPUs [0,1,2] 30w Isaac + GPU [3] SAM3
│   ├── simpool_robodojo.yaml                  # Strict isolation: GPUs [0,1,2] 27w Isaac + GPU [3] SAM3
│   └── simpool_robouniverse.yaml              # Strict isolation: GPUs [0,1,2] 42w Isaac + GPU [3] SAM3
└── scripts/
    ├── stage_eval_node.sh                     # Idempotent /dev/shm/rpent_eval staging (0 shared-FS reads)
    ├── start_sglang_tp4.sh                    # TP=4 SGLang (BF16 + FA3 + fast imgproc + NEXTN MTP + mamba=1.3)
    ├── run_tier1_eval.py                      # One-command sequential 5-env orchestrator with --resume (SGLang)
    ├── run_tier1_campaign.sh                  # Multi-model campaign wrapper (Base -> RL checkpoint)
    ├── codex_rollout.py                       # RPent Harness v2 rollout driver via official `codex app-server`
    ├── run_tier1_codex_eval.py                # One-command 5-env Codex orchestrator (no SGLang, local or SSH-tunneled)
    └── summarize_eval.py                      # Lossless full_messages metric & comparison table generator
```

---

## 2. Locked v2 Unified Evaluation Protocol

All simulation evaluations (`eval/scripts/run_tier1_eval.py`, `robots/rl/sft/rollout.py`) and real-robot evaluations (`tools/rl/run_real_franka.py`, `tools/rl/run_real_arx.py`) share one unified protocol aligned with `rpent-harness-v2` training and `Qwen3.8-27B/generation_config.json`:

### 2.1 Decoding & Sampling (Qwen3.8 Official Thinking Eval)

| Parameter | Value | Notes |
|---|---:|---|
| `temperature` | `1.0` | Official Qwen3.8 Thinking Mode setting |
| `top_p` | `0.95` | **Do not** use RL-exploration `top_p=1.0` (severely degrades eval SR) |
| `top_k` | `20` | **Do not** use RL-exploration `top_k=-1` |
| `seed` | `None` | Unseeded sampling (override optionally via `--seed`) |
| `thinking` | `True` | Reasoning enabled (`<think>...</think>`, `--reasoning-parser qwen3`) |
| `max_tokens` | `8192` | Per-turn completion budget (both Base and RL checkpoints) |
| `context_window` | `65536` | SGLang `--context-length 65536` |

### 2.2 Dynamic Context Compaction (`10 / 4 / 4`)

| Parameter | Value | Notes |
|---|---:|---|
| `context_management` | `dynamic` | Token-threshold batch compaction |
| `compaction_max_tokens` | `48000` | Triggered via exact Qwen3.8 HF tokenizer (`--compaction-tokenizer`) |
| `keep_messages` | `10` | Retain at least the 10 most recent logical messages |
| `keep_recent_images` | `4` | Retain images in the 4 most recent image-bearing messages |
| `keep_recent_thinking` | `4` | Retain `<think>` blocks in the 4 most recent assistant turns |
| `preserve_opening_images` | `True` | Always preserve `step=0` all-camera opening images |

### 2.3 Tool Workflow, Retries & Turn Budgets

| Parameter | Value | Notes |
|---|---:|---|
| `max_actions_per_call` | `4` | Max sequential actions in one `execute_actions` call |
| `max_parallel_read_calls` | `8` | Max concurrent `segment` / `back_project` calls in one turn (3-tier workflow) |
| `max_output_retries` | `1` | Episode-wide cumulative format retry budget in Eval (`0` in RL training) |
| `include_jaw_mm` | `True` | Exposes physical inner-pad jaw opening in mm where calibrated |
| `seen_views` policy | Relaxed on latest-step text `segment` | Latest-step text-only `segment(prompt=..., camera=...)` supports lazy frame capture; `segment(point=...)`, `back_project`, and historical steps remain strictly guarded |
| `max_turns` | `40` / `50` / `60` | `40`: LIBERO-PRO, RoboTwin, RoboLab; `50`: RoboUniverse; `60`: RoboDojo |
| Persistence | `--save-trajectory --resume` | Writes lossless `full_messages`, `usage`, `rollout_config`, and PNGs under `<output_root>/<model_tag>/<env>/` |

---

## 3. Exact Tier-1 Benchmark Suite (`1,940` Episodes / Model)

To guarantee apples-to-apples reproduction, **always evaluate directly against the five committed JSONL files in `eval/benchmarks/tier1/`**. Every file is deterministic, SHA-256 verified in `eval/benchmarks/tier1/manifest.json`, and hard-checked for **zero task/seed overlap** against all Stage 1 / Stage 2 / Stage 3 RL training splits.

### 3.1 Five-Environment Overview

| # | Environment | Embodiment | Benchmark File | SHA-256 (prefix) | Episodes | `max_turns` | Eval Concurrency | RL Overlap / OOD Status | Headline Metrics |
|---|---|---|---|:---:|---:|---:|---:|---|---|
| 1 | **LIBERO-PRO** | Single-arm Franka (MuJoCo EGL) | `liberopro_980.jsonl` | `238d4f237203` | **980** | `40` | `48` | `0` overlap vs train (`libero_10` 240 eps OOD) | Overall SR, Std 4-Suite SR, Pro 4-Dim SR, `libero_10` OOD SR |
| 2 | **RoboTwin 2.0** | Dual-arm Aloha-AgileX 6-DoF (SAPIEN + CuRobo) | `robotwin_250.jsonl` | `6dd0897c989a` | **250** *(249 valid)* | `40` | `48` | `0` overlap vs train (Stage 1 OOD; Stage 2/3 unseen seeds) | Overall SR (out of 249 valid) |
| 3 | **RoboLab-120** | Single-arm Franka DROID (Isaac Sim 5.0) | `robolab_240.jsonl` | `8007ad063f93` | **240** | `40` | `30` | `0` overlap vs train (unseen seeds `1000, 1001`) | Overall SR, Official Score (0–100), Simple/Moderate/Complex SR |
| 4 | **RoboDojo** | Dual-arm ARX-X5 6-DoF (Isaac Sim 5.0) | `robodojo_270.jsonl` | `837e3ce405a0` | **270** | `60` | `27` | **100% Zero-Shot OOD** (never trained in Stage 1/2/3) | Micro SR (270), Official 5-Dim Macro SR & Score (0–100) |
| 5 | **RoboUniverse** | Mixed: 100 Franka (1-arm) + 100 AgileX (2-arm) (Isaac Sim 5.1) | `robouniverse_200.jsonl` | `103c57e41d70` | **200** | `50` | `42` | `0` overlap vs train (`heldout500.csv`; Stage 1 OOD, Stage 2/3 unseen tasks) | Overall SR, Franka (100) SR, AgileX (100) SR, Per-Skill SR |
| **Total** | **5 Environments** | **Single + Dual Arm** | **`manifest.json`** | — | **1,940** *(1,939 valid)* | — | — | **0 train leakage verified** | — |

### 3.2 Exact Task Coverage & Seed Selection Rules

Below is the exact task list and seed construction rule encoded in `eval/benchmarks/tier1/build_tier1_benchmarks.py` for each environment:

#### 1) LIBERO-PRO (`liberopro_980.jsonl` — 980 episodes)
- **Suites (all 20 LIBERO-PRO suites)**:
  - 4 suite families: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`
  - 5 variants per family: base (`<family>`), task perturbation (`<family>_task`), spatial swap (`<family>_swap`), language perturbation (`<family>_lan`), object perturbation (`<family>_object`)
- **Valid tasks (`196` out of `200`)**:
  - Each suite defines 10 task IDs (`0..9`). Four upstream tasks contain zero initial states (`len(init_states) == 0`) and are skipped:
    - `libero_spatial_task`: tasks `3`, `7` (8 valid tasks → 40 eps)
    - `libero_10_task`: task `2` (9 valid tasks → 45 eps)
    - `libero_10_object`: task `4` (9 valid tasks → 45 eps)
  - Breakdown by perturbation: `base = 200` (Standard 4-Suite), `lan = 200`, `swap = 200`, `object = 195`, `task = 185` (`780` Pro episodes total).
  - Breakdown by family: `libero_spatial = 240`, `libero_object = 250`, `libero_goal = 250`, `libero_10 = 240` (`libero_10` is completely held out from RL training).
- **Seed selection**:
  - Deterministic **`seeds = [40, 41, 42, 43, 44]`** (`init_state_id = seed`, 5 init states per task).
  - RL training (`stage1_train.jsonl`, `stage23_train.jsonl`) only uses training seeds `< 40` and excludes `libero_10` → **0 overlap**.
  - Canonical ordering: `(seed, suite_order_0..19, task_id)`.

#### 2) RoboTwin 2.0 (`robotwin_250.jsonl` — 250 scheduled / 249 valid episodes)
- **Tasks**: All **50 official dual-arm tasks** in `robots/robotwin/eval/demo_randomized.json` (`task_config = "demo_randomized"`).
- **Seed selection**:
  - Each task uses its **5 official pre-verified feasible eval seeds (`seed >= 100000`, spanning `100000..100173`)** from `demo_randomized.json` (each paired with its official `task_language` prompt).
  - Ordered by interleaving seed rounds `0..4` across alphabetically sorted task names (`query_id = robotwin-<task_name>-s<seed>`).
  - RL training (`robotwin/train.jsonl`) only uses seeds `<= 1133` → **0 overlap**.
- **Known upstream infeasible episode**: `robotwin-place_a2b_right-s100005` fails upstream RoboTwin scene generation and is uniformly excluded across all models (effective denominator **`249`**).

#### 3) RoboLab-120 (`robolab_240.jsonl` — 240 episodes)
- **Tasks**: All **120 tasks** from `robots/robolab/task_catalog.json`:
  - `64` **simple** tasks (`128` eps)
  - `39` **moderate** tasks (`78` eps)
  - `17` **complex** tasks (`34` eps)
- **Seed selection**:
  - Deterministic **`seeds = [1000, 1001]`** (2 unseen seeds per task; `query_id = robolab-<task_name>-seed<seed>`).
  - RL training (`robolab/train.jsonl`) uses `seeds = 0..19` → **0 overlap**.
- **Scoring**: Reports binary `Overall SR` and RoboLab's official continuous `Score (0–100) = mean(progress_score) * 100`, plus per-difficulty breakdowns (`simple`, `moderate`, `complex`).

#### 4) RoboDojo (`robodojo_270.jsonl` — 270 episodes, 100% Zero-Shot OOD)
- **Tasks**: All **54 official `arx_x5` task settings** covering **42 official tasks across 5 capability dimensions** (exact match to upstream `summarize_result.py`):
  - **Generalization** (`12` base tasks + `12` paired `*_random` variants = `24` settings / `120` eps): `stack_bowls`, `push_T`, `pack_objects_into_box`, `fold_clothes`, `hang_mugs`, `sweep_blocks`, `pour_liquid_into_cup`, `make_toast`, `arrange_largest_number`, `sort_nesting_dolls_by_size`, `store_laptop_and_headphones`, `stack_blocks`
  - **Precision** (`8` tasks / `40` eps): `fasten_screws`, `plug_in_charger`, `insert_tubes`, `pour_balls_into_vase`, `play_Xylophone`, `deposit_coin`, `insert_key`, `build_tower`
  - **Long-Horizon** (`8` tasks / `40` eps): `put_bottles_into_dustbin`, `fill_pen_holder`, `classify_objects`, `play_tic_tac_toe`, `fill_egg_holder`, `organize_table`, `make_kong`, `play_stacking_toy`
  - **Memory** (`6` tasks / `30` eps): `cover_blocks`, `match_and_pick_from_conveyor`, `swap_blocks`, `swap_T`, `press_by_number`, `imitate_sorting_sequence`
  - **Open** (`8` tasks / `40` eps): `align_blocks`, `general_pickup`, `stack_blocks_by_language`, `solve_equation`, `classify_objects_by_language`, `pick_from_conveyor_by_image`, `store_tools_in_toolbox`, `pour_by_language`
- **Seed & layout selection**:
  - Fixed official deterministic layout files: **`seed = 0`, `layout = [0, 1, 2, 3, 4]`, `random = False`**, resolving `Assets/Eval_Layout/RoboDojo/arx_x5/0/<task_name>_<layout>.json` (`query_id = robodojo-<task_name>-s0-l<layout>`).
- **Zero-shot OOD**: RoboDojo is excluded from all Stage 1 / Stage 2 / Stage 3 RL training.
- **Scoring**: Reports Micro SR (`270` eps) and Official 5-Dimension Macro SR & Score (within `Generalization`, each base task `X` and its paired `X_random` are pooled into one official task before averaging across the 12 tasks; then the 5 dimension means are macro-averaged equally).

#### 5) RoboUniverse (`robouniverse_200.jsonl` — 200 episodes)
- **Source split**: Official 500-case held-out split `splits/heldout500.csv` (`200` Franka single-arm + `300` AgileX dual-arm), strictly disjoint from `robouniverse/train.jsonl` (**0 overlap**).
- **Stratified sampling & seed selection**:
  - Uses deterministic **Hamilton largest-remainder stratification by `original_category_id`** (`hamilton_stratified_sample` in `build_tier1_benchmarks.py`) with master **`SEED = 20261209`**:
    - **100 Franka single-arm cases** sampled with `seed = 20261210` (`SEED + 1`) across 9 skill categories: `actuate (11)`, `assemble (12)`, `clean (12)`, `composite (10)`, `deform (11)`, `open_close (11)`, `place (11)`, `reposition (11)`, `transfer_mix (11)`.
    - **100 AgileX dual-arm cases** sampled with `seed = 20261211` (`SEED + 2`) across 7 skill categories: `cooperative_assembly_disassembly (11)`, `cooperative_transport_reorient (12)`, `coordinated_transfer (11)`, `deformable_manipulation (15)`, `handover_regrasp (19)`, `stabilize_manipulate (22)`, `staged_coordination (10)`.
  - Cases are interleaved Franka/AgileX (`query_id = robouniverse-<robot>-<case>`) with `reuse_runtime = true`.

### 3.3 Verifying or Rebuilding the Benchmark Files

Verify the five committed JSONL checksums match `manifest.json` before running:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path

bench_dir = Path("eval/benchmarks/tier1")
manifest = json.loads((bench_dir / "manifest.json").read_text())
for env, info in manifest["benchmarks"].items():
    p = bench_dir / info["file"]
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == info["sha256"], f"{env} mismatch: {got} != {info['sha256']}"
    print(f"[OK] {env:14s} {info['count']:4d} eps  {info['file']}  sha256={got[:12]}")
PY
```

To regenerate and re-verify zero overlap against local RL training splits:

```bash
RPENT_DATA_ROOT=/path/to/data \
ROBODOJO_ASSETS_ROOT=/path/to/assets/robodojo \
ROBOUNIVERSE_DATA_ROOT=/path/to/assets/robouniverse/data \
  python3 eval/benchmarks/tier1/build_tier1_benchmarks.py
```

---

## 4. Hardware Topology & GPU Isolation Rules

The reference layout uses **one 8× 80 GB H100 node** in a **4 + 4 partition**:

- **GPUs `4, 5, 6, 7` — SGLang `TP=4` (`0.5.22+`)**:
  - `bfloat16`, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor (default — **never** pass `--disable-fast-image-processor`)
  - `--context-length 65536`, `--mem-fraction-static 0.85`, `--mamba-full-memory-ratio 1.3`, `--mamba-radix-cache-strategy extra_buffer`, `--max-running-requests 256`, `--cuda-graph-max-bs-decode 128`, `--chunked-prefill-size 16384`, `--max-prefill-tokens 32768`, `--schedule-conservativeness 0.2`
  - `--reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-cache-report`
  - `NEXTN` MTP (`steps=3, topk=1, draft_tokens=4`): Base uses its native MTP layer automatically; RL checkpoints with `mtp_num_hidden_layers=0` pass Base via `--draft-model-path` (optional; `--use-mtp off` also works with zero accuracy change).
  - `NCCL_NVLS_ENABLE=0` (prevents NVLS collective stalls on mixed-topology or single-host setups).
- **GPUs `0, 1, 2, 3` — One Simulator Pool at a Time (320 GiB dedicated VRAM)**:
  - **Strict Isaac Sim Isolation Rule**: On `robolab`, `robodojo`, and `robouniverse`, GPUs `[0, 1, 2]` run **pure Isaac Sim** (CUDA MPS + Vulkan, zero SAM3, zero Xorg) and GPU `[3]` runs **pure SAM3**. Mixing Isaac Sim with non-MPS PyTorch/SAM3 or Xorg on the same GPU can cause driver `VkResult: ERROR_DEVICE_LOST` / RM deadlocks.
  - Between environments, `run_tier1_eval.py` stops `serve.py`, all simulator/SAM3/CuRobo workers, and CUDA MPS daemons on GPUs `0..3`, cleans `/dev/shm/sem.carbonite-*`, and waits for GPUs `0..3` VRAM to drop back to `~0 MiB` without disturbing SGLang on GPUs `4..7`.
  - To customize GPU assignments (e.g., fewer GPUs or different paths), copy `eval/configs/simpool_*.yaml` into a custom directory and pass `--config-dir <DIR>` to `run_tier1_eval.py`.

---

## 5. Step-by-Step Reproduction Guide (External Checkpoint)

### 5.1 Option A (Recommended): One-Command 8×H100 Orchestrator (`run_tier1_eval.py`)

```bash
# 0. Checkout the exact unified evaluation branch
git clone --branch rpent-harness-v2 https://github.com/zhexuanxu/RPent.git
cd RPent

# 1. Stage simulator venvs, assets, and RPent into /dev/shm/rpent_eval (once per node boot)
#    Expected layout under $RPENT_PUBLIC_ROOT: envs/, assets/, repos/, models/sam3/sam3.pt
RPENT_PUBLIC_ROOT=/path/to/shared_root bash eval/scripts/stage_eval_node.sh

# 2. Set runtime paths
export SGLANG_ENV_SCRIPT=/path/to/sglang_env.sh         # optional: env activation script
export RPENT_SGLANG_PYTHON=/path/to/sglang_venv/bin/python
export RPENT_SERVE_PYTHON=/path/to/host_venv/bin/python # python running tools/rl/serve.py
export RPENT_EVAL_TOKENIZER=/path/to/Qwen3.8-27B        # exact HF tokenizer (also default MTP draft)
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs

# 3. Quick 2-episode smoke check (verifies SGLang, SimPool, SAM3, and trajectory saving)
"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag smoke_ckpt \
  --model-path /path/to/your_hf_checkpoint \
  --draft-model-path /path/to/Qwen3.8-27B \
  --envs liberopro --limit 2

# 4. Run the full 5-env Tier-1 suite (1,940 episodes) on your checkpoint
#    Built-in --resume skips completed episodes and automatically retries transient infra drops.
"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag my_rl_ckpt \
  --model-path /path/to/your_hf_checkpoint \
  --tokenizer /path/to/Qwen3.8-27B \
  --draft-model-path /path/to/Qwen3.8-27B \
  --restart-sglang

# 5. (Optional) Also run Qwen3.8-27B Base on the exact same 5 benchmarks
"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag qwen3.8_27b_base \
  --model-path /path/to/Qwen3.8-27B \
  --tokenizer /path/to/Qwen3.8-27B \
  --restart-sglang
```

To run a single environment only (e.g., `robotwin` or `robouniverse`), pass `--envs <name>` (choices: `liberopro`, `robotwin`, `robolab`, `robodojo`, `robouniverse`).

To run a full Base + RL two-model campaign end to end:

```bash
BASE_MODEL=/path/to/Qwen3.8-27B \
STAGE1_MODEL=/path/to/global_step_70/actor/hf_checkpoint \
  bash eval/scripts/run_tier1_campaign.sh
```

### 5.2 Option B (Decoupled / Custom Topology): Manual SGLang + SimPool + `robots.rl.rollout`

If you host SGLang and the simulator pools on separate machines or a different GPU layout (e.g., 4× A100/H100 for SGLang + a separate sim host), launch each service independently and invoke `python -m robots.rl.rollout` with the exact locked v2 flags below:

1. **Serve the checkpoint via SGLang** (on non-Hopper GPUs such as A100, set `ATTENTION_BACKEND="" MM_ATTENTION_BACKEND=""`):
   ```bash
   SGLANG_GPUS=4,5,6,7 \
   SGLANG_PYTHON_BIN=/path/to/sglang_venv/bin/python \
   DRAFT_MODEL_PATH=/path/to/Qwen3.8-27B \
     bash eval/scripts/start_sglang_tp4.sh \
       /path/to/your_hf_checkpoint my_rl_ckpt 30000
   ```
2. **Start one simulator pool** (e.g., `simpool_liberopro.yaml`, `simpool_robotwin.yaml`, `simpool_robolab.yaml`, `simpool_robodojo.yaml`, or `simpool_robouniverse.yaml`; adjust paths/GPUs in your copy as needed):
   ```bash
   PYTHONPATH="$PWD" "$RPENT_SERVE_PYTHON" -u tools/rl/serve.py \
     --config eval/configs/simpool_liberopro.yaml
   ```
3. **Run `robots.rl.rollout` against the matching benchmark JSONL** (set `--sim-url`, `--tasks-jsonl`, `--max-turns`, and `--concurrency` per the table in Section 3.1):
   ```bash
   # Per-env settings:
   #   liberopro    : port=28561, jsonl=liberopro_980.jsonl,    max-turns=40, concurrency=48
   #   robotwin     : port=28562, jsonl=robotwin_250.jsonl,     max-turns=40, concurrency=48
   #   robolab      : port=28564, jsonl=robolab_240.jsonl,      max-turns=40, concurrency=30
   #   robodojo     : port=28563, jsonl=robodojo_270.jsonl,     max-turns=60, concurrency=27
   #   robouniverse : port=28568, jsonl=robouniverse_200.jsonl, max-turns=50, concurrency=42
   PYTHONPATH="$PWD" "$RPENT_SGLANG_PYTHON" -u -m robots.rl.rollout \
     --model-url http://127.0.0.1:30000/v1 \
     --model-name my_rl_ckpt \
     --provider sglang \
     --sim-url http://127.0.0.1:28561 \
     --tasks-jsonl eval/benchmarks/tier1/liberopro_980.jsonl \
     --output-dir "$RPENT_EVAL_OUTPUT_ROOT/my_rl_ckpt/liberopro" \
     --concurrency 48 \
     --max-turns 40 \
     --temperature 1.0 \
     --top-p 0.95 \
     --top-k 20 \
     --max-tokens 8192 \
     --context-window 65536 \
     --max-actions-per-call 4 \
     --max-parallel-read-calls 8 \
     --max-output-retries 1 \
     --context-management dynamic \
     --compaction-max-tokens 48000 \
     --keep-messages 10 \
     --keep-recent-images 4 \
     --keep-recent-thinking 4 \
     --preserve-opening-images \
     --compaction-tokenizer /path/to/Qwen3.8-27B \
     --thinking \
     --include-jaw-mm \
     --save-trajectory \
     --resume \
     --request-timeout-s 900
   ```
   Re-running the exact same command with `--resume` safely skips already-completed episodes and retries only missing/infra-failed episodes.

---

## 6. Summarizing & Comparing Results (`summarize_eval.py`)

`run_tier1_eval.py` automatically writes `<env>/eval_summary.{json,md}` after each environment and `<model_tag>/tier1_summary.{json,md}` at the end. To generate a side-by-side multi-model comparison table at any time:

```bash
"$RPENT_SGLANG_PYTHON" eval/scripts/summarize_eval.py \
  --runs \
    qwen3.8_27b_base="$RPENT_EVAL_OUTPUT_ROOT/qwen3.8_27b_base" \
    my_rl_ckpt="$RPENT_EVAL_OUTPUT_ROOT/my_rl_ckpt" \
  --tokenizer /path/to/Qwen3.8-27B \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/tier1_comparison.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/tier1_comparison.md"
```

All efficiency, token, compaction, tool-ratio, and action-chunk metrics are computed exclusively from lossless `full_messages` (never from compacted history) and reported for **both `All` and `Success-Only`** episodes:

1. **Success Rate & Official Sub-metrics**:
   - **LIBERO-PRO**: Overall SR (`980`), Standard 4-Suite SR (`200`), Pro 4-Perturbation SR (`780`: `task / swap / lan / object`), `libero_10` OOD (`50` Std / `240` All)
   - **RoboTwin 2.0**: Overall SR (`249` valid episodes; `place_a2b_right-s100005` skipped)
   - **RoboLab-120**: Overall SR (`240`), Official Score (`0–100`), `Simple / Moderate / Complex` SR & Score
   - **RoboDojo**: Micro SR (`270`), Official 5-Dimension Macro SR & Score (`Generalization / Precision / Long-Horizon / Memory / Open`), Generalization base vs `*_random`
   - **RoboUniverse**: Overall SR (`200`), `Franka` (`100`) vs `AgileX` (`100`) SR, and all 16 per-skill family SRs
   - Plus failure attribution (`termination_reason` / `error_kind`)
2. **Turns & Tokens**: `avg_turns`, `median_turns`, `completion_tokens` (with offline Qwen3.8 tokenizer split into `thinking_tokens` vs `tool_call_tokens`), `avg_turn_tokens`, `prompt_tokens`, `cached_tokens`, and prefix cache hit rate.
3. **Compaction**: `avg_compactions`, compaction trigger rate (`>= 1`), `max_compactions`.
4. **Tool Mix & Action Chunk Granularity**: Turn-level ratios (`view_env`, `segment`/`back_project` + parallel measurement share, `execute_actions`, `invalid_or_no_tool`), call-level tool shares, `execute_actions` chunk length mean & `len=1/2/3/4` distribution, and all-turn action counts (`=0 / =1 / >1`).

---

## 7. Real-Robot Evaluation Parity

To deploy the same `rpent-harness-v2` checkpoints zero-shot onto physical robots under the identical `10 / 4 / 4` compaction and `T=1.0, top_p=0.95, top_k=20` protocol:

- **Single-arm & Dual-arm Franka FR3 / Panda + Robotiq 2F-85**: [`robots/rl/REAL_FRANKA_GUIDE.md`](../robots/rl/REAL_FRANKA_GUIDE.md) and [`tools/rl/real_franka/README.md`](../tools/rl/real_franka/README.md)
- **Single-arm & Dual-arm ARX5 (X5 2023)**: [`robots/rl/REAL_ARX_GUIDE.md`](../robots/rl/REAL_ARX_GUIDE.md) and [`tools/rl/real_arx/README.md`](../tools/rl/real_arx/README.md) ([中文指南](../tools/rl/real_arx/README.zh-CN.md))

---

## 8. Evaluating Codex Subscription Models (`gpt-6-astra` / `gpt-6.3-astra`)

To evaluate Codex-subscription models on the exact same 5-environment, 1,940-episode Tier-1 benchmark suite via the official `codex app-server --stdio` protocol (`effort=xhigh`, `8192` single-turn truncation aligned with Base, per-env `max_turns=40/50/60`, no SGLang required):

- **English Guide**: [`eval/CODEX_EVAL.md`](CODEX_EVAL.md)
- **中文评测指南**: [`eval/CODEX_EVAL.zh-CN.md`](CODEX_EVAL.zh-CN.md)
