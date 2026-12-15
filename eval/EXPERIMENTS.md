# Tier-1 Simulation Evaluation Experiment Ledger

> Dedicated 8×H100 eval nodes using identical 4+4 GPU layout (GPUs `4..7`: SGLang `TP=4` BF16 + FA3 + fast image processor + NEXTN MTP + `NCCL_NVLS_ENABLE=0`; GPUs `0..3`: single-env strict-isolation SimPool).
> Raw trajectories persisted under `$RPENT_EVAL_OUTPUT_ROOT/<model_tag>/<env_name>/` (excluded from git).
> Benchmark suite: `eval/benchmarks/tier1/` (`1,940` scheduled / `1,939` valid episodes per model; `0` train overlap verified — see [`eval/README.md`](README.md) for exact task lists, seed selection rules, and reproduction commands).

---

## v2 Official Evaluation Ledger (Unified Sim + Real + RL Protocol · `10 / 4 / 4`)

### Experiment Protocol (v2 Unified)

- **Engine**: `RPent` `rpent-harness-v2` (unified `robots/rl/sft/rollout.py`, `eval/scripts/run_tier1_eval.py`, `tools/rl/run_real_franka.py`, and `tools/rl/run_real_arx.py`)
- **Inference**: SGLang `0.5.22+`, `TP=4`, BF16, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor (default), `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, `--enable-cache-report`
- **Decoding & Context**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None`, `thinking=True`, `max_tokens=8192`, `context_window=65536`, `dynamic` compaction (`compaction_max_tokens=48000`, **`keep_messages=10`**, **`keep_recent_images=4`**, **`keep_recent_thinking=4`**, `preserve_opening_images=True`, exact Qwen3.8 HF tokenizer)
- **Tools & Turn Budgets**: `max_actions_per_call=4`, `max_parallel_read_calls=8`, `max_output_retries=1`, `include_jaw_mm=True`, relaxed `seen_views` on latest-step text-only `segment(prompt=..., camera=...)`; `max_turns`: `40` (`liberopro`, `robotwin`, `robolab`), `50` (`robouniverse`), `60` (`robodojo`)
- **SimPool Isolation**: `robolab` (`30w`), `robodojo` (`27w`), and `robouniverse` (`42w`) run strictly on GPUs `[0, 1, 2]` pure Isaac Sim + GPU `[3]` pure SAM3

### Run Registry (v2 Unified)

| Model Tag | Checkpoint | MTP Mode | Status |
|---|---|---|---|
| `qwen3.8_27b_base` | `Qwen3.8-27B` Base | Native `NEXTN` (1-layer) | Scheduled (v2 unified `10/4/4`) |
| `stage1_step70` | Stage 1 RL `global_step_70` (`actor/hf_checkpoint`) | `NEXTN` (Base draft model) | In progress (v2 unified `10/4/4`) |
| `stage2_step130` | Stage 2 RL `global_step_130` (`actor/hf_checkpoint`) | `NEXTN` (Base draft model) | Planned |
| `stage3_step150` | Stage 3 RL `global_step_150` (`actor/hf_checkpoint`) | `NEXTN` (Base draft model) | Planned |

### Completed Cell Log (v2 Unified)

*(Appended via `eval/scripts/summarize_eval.py` as each `<model_tag> × <env>` cell reaches 100% completion under the v2 unified `10 / 4 / 4` protocol.)*

---

## Archived (v1 — Legacy `top_p=1.0`, `top_k=-1`, `robouniverse max_turns=40`, Slow Image Processor, Pre-Unified Prompts)

> Archived for reference only. Replaced by the v2 unified protocol above to match `Qwen3.8-27B/generation_config.json`, fast image processing, `robouniverse max_turns=50`, and updated multi-env prompts / relaxed latest-step `seen_views`.

<details>
<summary>Show Archived v1 Results (Base 5/5 + Stage 1 Step 80 2/5)</summary>

### Archived v1 Protocol Differences vs v2 Unified
- Sampling: `top_p=1.0`, `top_k=-1` (vs v2 unified `top_p=0.95`, `top_k=20`)
- Turn limit: `robouniverse` used `max_turns=40` (vs v2 unified `50`)
- Serving & SimPool: SGLang ran with `--disable-fast-image-processor` and without explicit `fa3` flags; `robolab` ran at `36` workers (vs `30`)
- Prompts & validation: Pre-dated relaxed latest-step text `segment` `seen_views`, on-demand `observe` guidance, and RoboTwin/RoboDojo 6-DoF guidance

### Archived v1 Headline Summary

| Benchmark | Metric | `qwen3.8_27b_base` (v1) | `stage1_step80` (v1) | Delta |
|---|---|---:|---:|---:|
| LIBERO-PRO (980) | Overall SR | 15.41% (151/980) | 62.55% (613/980) | +47.14 pp |
| LIBERO-PRO | Standard 4-Suite SR (200) | 17.50% | 63.50% | +46.00 pp |
| LIBERO-PRO | Pro 4-Perturb SR (780) | 14.87% | 62.31% | +47.44 pp |
| LIBERO-PRO | - Pro: task / swap / lan / object | 15.14 / 16.50 / 15.50 / 12.31% | 61.62 / 59.00 / 64.50 / 64.10% | — |
| LIBERO-PRO | - libero_10 OOD (Std 50 / All 240) | 4.00% / 3.75% | 34.00% / 28.75% | +30.00 / +25.00 pp |
| RoboTwin 2.0 (249/250 OOD) | Overall SR | 24.50% (61/249) | 42.17% (105/249) | +17.67 pp |
| RoboLab-120 (240) | Overall SR / Official Score | 19.17% (46/240) / 28.42 | — (archived mid-run) | — |
| RoboLab-120 | - Simple / Moderate / Complex SR | 23.44% / 20.51% / 0.00% | — | — |
| RoboDojo (270 OOD) | Micro SR / 5-Dim Macro SR / Score | 4.44% (12/270) / 4.00% / 4.64 | — (archived mid-run) | — |
| RoboDojo | - Gen / Prec / LH / Mem / Open SR | 5.00 / 0.00 / 0.00 / 0.00 / 15.00% | — | — |
| RoboUniverse (200 OOD) | Overall SR (Franka / AgileX) | 13.00% (22.00% / 4.00%) | — | — |

### Archived v1 Efficiency & Attribution

| Model (v1) | Env | Completed | Avg Turns (All/Succ) | Comp Toks (All/Succ) | Turn Toks (All/Succ) | Prompt / Cache% | Compactions Avg / Trig% / Max | Key Failures |
|---|---|---|---:|---:|---:|---:|---:|---|
| `qwen3.8_27b_base` | `liberopro` | 980/980 | 18.31 / 15.85 | 35400 / 24212 | 1934 / 1528 | 507568 / 89.7% | 0.97 / 42.0% / 10 | `response_truncated=581`, `turn_limit=207` |
| `qwen3.8_27b_base` | `robotwin` | 249/250 | 20.49 / 12.05 | 31999 / 16341 | 1562 / 1356 | 583559 / 91.8% | 1.08 / 45.0% / 10 | `response_truncated=104`, `turn_limit=68` |
| `qwen3.8_27b_base` | `robolab` | 240/240 | 21.75 / 12.59 | 42297 / 21669 | 1945 / 1722 | 635348 / 91.4% | 1.39 / 53.3% / 8 | `response_truncated=114`, `turn_limit=70` |
| `qwen3.8_27b_base` | `robodojo` | 270/270 | 21.32 / 24.42 | 38102 / 27940 | 1787 / 1144 | 665906 / 90.1% | 2.05 / 39.6% / 13 | `response_truncated=184`, `turn_limit=48` |
| `qwen3.8_27b_base` | `robouniverse` | 200/200 | 16.21 / 14.08 | 31361 / 19747 | 1935 / 1403 | 453892 / 91.8% | 0.91 / 36.0% / 7 | `response_truncated=121`, `turn_limit=37` |
| `stage1_step80` | `liberopro` | 980/980 | 22.18 / 11.51 | 9356 / 3818 | 422 / 332 | 542710 / 92.8% | 0.44 / 40.1% / 2 | `response_truncated=0`, `proto_err=0`, `turn_limit=367` |
| `stage1_step80` | `robotwin` | 249/250 | 25.62 / 10.77 | 10434 / 4129 | 407 / 383 | 680129 / 93.1% | 0.60 / 49.0% / 3 | `response_truncated=0`, `proto_err=0`, `turn_limit=80`, `env_step_limit=64` |

</details>
