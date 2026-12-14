# RPent Tier-1 Multi-Environment Simulation Evaluation Suite

Reusable, deterministic, RL-aligned (**v2 unified**) simulation evaluation harness built on `RPent` (`rpent-harness-v2`), sharing identical sampling, compaction, turn budgets, and protocol semantics with `robots/rl/sft/rollout.py` and `tools/rl/run_real_franka.py`.

## 1. Directory Layout

```text
eval/
├── README.md                                  # This guide
├── EXPERIMENTS.md                             # v2 official evaluation ledger (+ archived v1 runs)
├── benchmarks/tier1/
│   ├── build_tier1_benchmarks.py              # Deterministic generator + 0-overlap validator
│   ├── manifest.json                          # SHA-256 checksums, splits, 0-overlap proofs
│   ├── liberopro_980.jsonl                    # 20 suites (196 valid tasks) x seeds 40..44
│   ├── robotwin_250.jsonl                     # 50 tasks x 5 official 100000+ feasible seeds
│   ├── robolab_240.jsonl                      # RoboLab-120 (64S/39M/17C) x seeds 1000, 1001
│   ├── robodojo_270.jsonl                     # 54 settings (42 official tasks, 5 dims) x seed=0 layout=0..4
│   └── robouniverse_200.jsonl                 # 100 Franka + 100 AgileX stratified from heldout500.csv
├── configs/
│   ├── simpool_liberopro.yaml                 # GPUs [0,1,2,3] 128w + SAM3 [2,3]
│   ├── simpool_robotwin.yaml                  # GPUs [0,1,2,3] 80w + CuRobo [0..3] + SAM3 [2,3]
│   ├── simpool_robolab.yaml                   # Strict isolation: GPUs [0,1,2] 30w Isaac + GPU [3] SAM3
│   ├── simpool_robodojo.yaml                  # Strict isolation: GPUs [0,1,2] 27w Isaac + GPU [3] SAM3
│   └── simpool_robouniverse.yaml              # Strict isolation: GPUs [0,1,2] 42w Isaac + GPU [3] SAM3
└── scripts/
    ├── stage_eval_node.sh                     # Idempotent /dev/shm/rpent_eval staging (0 shared-FS reads)
    ├── start_sglang_tp4.sh                    # TP=4 SGLang (BF16 + FA3 + fast imgproc + NEXTN MTP + mamba=1.3 + NVLS=0)
    ├── run_tier1_eval.py                      # One-click sequential 5-env orchestrator with --resume
    ├── run_tier1_campaign.sh                  # Multi-model campaign wrapper (Base -> RL checkpoint)
    └── summarize_eval.py                      # Lossless full_messages metric & comparison table generator
```

## 2. Hardware Topology (Single 8×H100 Node, 4 + 4 Partition)

- **GPUs `4, 5, 6, 7`**: `TP=4` SGLang (`0.5.22+`), BF16, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor (no `--disable-fast-image-processor`), `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `NEXTN` MTP, `NCCL_NVLS_ENABLE=0`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, `--enable-cache-report`.
- **GPUs `0, 1, 2, 3`**: **One simulator pool at a time** (320 GiB dedicated VRAM).
  - **Strict Isaac Isolation Rule**: On `RoboLab`, `RoboDojo`, and `RoboUniverse`, GPUs `[0, 1, 2]` run **pure Isaac Sim** (zero SAM3, zero Xorg) and GPU `[3]` runs **pure SAM3**. Between environments, all simulator workers, CUDA MPS daemons, and `/dev/shm/sem.carbonite-*` semaphores are cleanly torn down before launching the next pool.
  - Use `--config-dir <DIR>` on `run_tier1_eval.py` if a node requires custom GPU-subset SimPool overrides.

## 3. Fixed Tier-1 Benchmarks (1,940 Episodes / Model)

All five JSONLs are exact subsets of the future full Tier-2 suite and are hard-verified to have **zero overlap** with RL training data:

| Env | File | Episodes | `max_turns` | Composition | Train-Overlap Check |
|---|---|---:|---:|---|---|
| LIBERO-PRO | `liberopro_980.jsonl` | 980 | 40 | 20 suites (196 valid tasks) × seeds `40..44` (200 Std Base + 780 Pro 4-dim) | 0 vs `stage1_train` & `stage23_train` |
| RoboTwin 2.0 | `robotwin_250.jsonl` | 250 | 40 | 50 tasks × 5 official `100000+` feasible seeds (`demo_randomized.json`) | 0 vs `robotwin/train.jsonl` (max seed 1133) |
| RoboLab-120 | `robolab_240.jsonl` | 240 | 40 | 120 tasks (64 simple / 39 moderate / 17 complex) × seeds `1000, 1001` | 0 vs `robolab/train.jsonl` (seeds `0..19`) |
| RoboDojo | `robodojo_270.jsonl` | 270 | 60 | 54 settings (42 official tasks, 5 dims) × `seed=0, layout=0..4` (`random=False`) | 100% zero-shot OOD (not in RL) |
| RoboUniverse | `robouniverse_200.jsonl` | 200 | 50 | 100 Franka + 100 AgileX stratified by `original_category_id` (`heldout500.csv`) | 0 vs `robouniverse/train.jsonl` |

Rebuild / re-verify benchmarks:
```bash
RPENT_DATA_ROOT=/path/to/data \
ROBODOJO_ASSETS_ROOT=/path/to/assets/robodojo \
ROBOUNIVERSE_DATA_ROOT=/path/to/assets/robouniverse/data \
  python3 eval/benchmarks/tier1/build_tier1_benchmarks.py
```

## 4. Locked v2 Unified Evaluation Protocol (`robots.rl.sft.rollout` & `tools/rl/run_real_franka.py`)

Aligned 1-to-1 with `rpent-harness-v2` RL training (`async_base.yaml`) and `Qwen3.8-27B/generation_config.json`:
- **Sampling**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None` (optional `--seed`), `max_tokens=8192`, `thinking=true`
- **Context & Compaction**: `context_window=65536`, `context_management=dynamic`, `compaction_max_tokens=48000`, `keep_messages=10`, `keep_recent_images=4`, `keep_recent_thinking=4`, `preserve_opening_images=true`, exact Qwen3.8 `--compaction-tokenizer` (CLI flags `--keep-messages` / `--keep-recent-images` / `--keep-recent-thinking` support overriding to `6/2/2` for legacy Stage 1 ckpts)
- **Tool Protocol & Turn Budgets**: `max_actions_per_call=4`, `max_parallel_read_calls=8`, `max_output_retries=1` (monotonic episode-wide), `include_jaw_mm=true`, `default_max_turns` (`40` standard/single-arm, `50` RoboUniverse & RealDualFranka, `60` RoboDojo, `80` RoboPaint)
- **Persistence**: `--save-trajectory` (lossless `full_messages` + `usage` + `rollout_config` + PNGs) + `--resume` to `$RPENT_EVAL_OUTPUT_ROOT/<model_tag>/<env_name>/`

## 5. Quick Start

```bash
# 1. Stage venvs, assets, and repo into /dev/shm/rpent_eval (once per node boot)
RPENT_PUBLIC_ROOT=/path/to/shared_root bash eval/scripts/stage_eval_node.sh

# 2. Configure environment paths
export SGLANG_ENV_SCRIPT=/path/to/sglang_env.sh
export RPENT_SGLANG_PYTHON=/path/to/sglang_venv/bin/python
export RPENT_EVAL_TOKENIZER=/path/to/Qwen3.8-27B
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs

# 3. Run 2-episode smoke verification
"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag smoke_base \
  --model-path /path/to/Qwen3.8-27B \
  --envs liberopro --limit 2

# 4. Run full 5-env Tier-1 suite for Base, then Stage 1 checkpoint
"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag qwen3.8_27b_base \
  --model-path /path/to/Qwen3.8-27B

"$RPENT_SGLANG_PYTHON" eval/scripts/run_tier1_eval.py \
  --model-tag stage1_step80 \
  --model-path /path/to/global_step_80/actor/hf_checkpoint \
  --draft-model-path /path/to/Qwen3.8-27B \
  --restart-sglang

# 5. Generate side-by-side comparison tables (JSON + Markdown)
"$RPENT_SGLANG_PYTHON" eval/scripts/summarize_eval.py \
  --runs \
    qwen3.8_27b_base="$RPENT_EVAL_OUTPUT_ROOT/qwen3.8_27b_base" \
    stage1_step80="$RPENT_EVAL_OUTPUT_ROOT/stage1_step80" \
  --tokenizer /path/to/Qwen3.8-27B \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/tier1_base_vs_stage1_step80.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/tier1_base_vs_stage1_step80.md"
```

## 6. Metrics Computed by `summarize_eval.py`

All efficiency, token, compaction, tool-ratio, and action-chunk metrics are computed exclusively from lossless `full_messages` and reported for **both `All` and `Success-Only`** trajectories:
1. **Success Rate & Official Sub-metrics**: Overall SR; LIBERO Standard 4-suite / Pro 4-perturbation / `libero_10` OOD; RoboLab `Simple/Moderate/Complex` + 0–100 `Score`; RoboDojo micro SR + official 5-dimension macro SR & Score; RoboUniverse `Franka` vs `AgileX` + skill families; failure attribution (`termination_reason` / `error_kind`).
2. **Turns & Tokens**: `avg_turns`, `completion_tokens` (plus offline Qwen3.8 tokenizer split into `thinking_tokens` vs `tool_call_tokens`), `avg_turn_tokens`, `prompt_tokens`, `cached_tokens` & cache hit rate.
3. **Compaction**: `avg_compactions`, compaction trigger rate (`>= 1`), `max_compactions`.
4. **Tool Mix & Action Chunk Granularity**: Turn-level ratios (`view_env` / `segment`&`back_project` + parallel measurement share / `execute_actions` / invalid or no-tool), call-level tool shares, `execute_actions` chunk length mean & `len=1/2/3/4` distribution, and all-turns action counts (`=0 / =1 / >1` & mean).
