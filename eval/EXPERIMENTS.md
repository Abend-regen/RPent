# RUA-R1 9-Environment Simulation Evaluation Ledger

> Authoritative simulation evaluation ledger on `RPent` branch `rua-r1` (`harness-v2-rl` unified workflow).
> Dedicated 8×H100 evaluation nodes using 4+4 GPU layout (`TP=4` SGLang BF16 + FA3 + fast image processor + NEXTN MTP + `NCCL_NVLS_ENABLE=0`; 1 isolated SimPool at a time on 4 healthy GPUs).
> Benchmark suite: `eval/benchmarks/tier1/` (**9 environments, 2,465 scheduled / 2,464 valid episodes per model, zero-leakage verified** — see [`eval/README.md`](README.md)).

---

## Official Evaluation Protocol (`rua-r1` Unified Simulation Standard)

- **Workflow & Harness**: `RPent` `rua-r1` (`harness-v2-rl` strict alignment: `max_parallel_read_calls=1`, `max_actions_per_call=4`, `max_output_retries=1`, `enforce_seen_views=False`, `include_jaw_mm=True`)
- **Inference**: SGLang `0.5.22+`, `TP=4`, BF16, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor, `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, `NEXTN` MTP (Base draft for RL checkpoints)
- **Decoding & Context**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None`, `thinking=True`, `max_tokens=8192`, `context_window=65536`, `dynamic` compaction (`compaction_max_tokens=48000`, `keep_messages=6`, `keep_recent_images=2`, `keep_recent_thinking=2`, `preserve_opening_images=True`, exact Qwen3.8 HF tokenizer)
- **Turn Budgets**: `40` (`libero`, `liberopro`, `metaworld`, `maniskill`, `robotwin`, `robolab`), `50` (`robouniverse`), `60` (`robodojo`), `80` (`robopaint`)

---

## Model Registry

| Model Tag | Checkpoint | MTP Mode | Status |
|---|---|---|---|
| `qwen3.8_27b_base` | `Qwen3.8-27B` Base | Native `NEXTN` | Scheduled (9-env) |
| `stage1_step65` | Stage 1 RL `global_step_65` (`actor/hf_checkpoint`) | `NEXTN` (Base draft) | Scheduled (9-env) |
| `stage2_step120` | Stage 2 RL `global_step_120` (`actor/hf_checkpoint`) | `NEXTN` (Base draft) | Scheduled (9-env) |

---

## 9-Environment Headline Comparison Table

*(Populated via `eval/scripts/summarize_eval.py` once all 3 models × 9 environments = 27 cells complete.)*

| # | Benchmark | Metric | `qwen3.8_27b_base` | `stage1_step65` | `stage2_step120` | Delta (`S2 - Base`) |
|---|---|---|---:|---:|---:|---:|
| 1 | **LIBERO** (200) | Overall 4-Suite SR | — | — | — | — |
| 2 | **LIBERO-PRO** (780, OOD) | Overall Pro 4-Perturb SR | — | — | — | — |
| 3 | **RoboLab-120** (240) | Overall SR / Official Score | — | — | — | — |
| 4 | **RoboDojo** (270, l=20..24) | Micro SR / 5-Dim Macro SR (Score) | — | — | — | — |
| 5 | **RoboUniverse** (200, OOD) | Overall SR (Franka / AgileX) | — | — | — | — |
| 6 | **RoboTwin 2.0** (249 valid) | Overall SR | — | — | — | — |
| 7 | **MetaWorld MT50** (275) | MT50 Macro SR (ID 225 / OOD 50) | — | — | — | — |
| 8 | **ManiSkill** (220) | Overall SR (Single 200 / Dual 20) | — | — | — | — |
| 9 | **RoboPaint OOD** (30) | Mean Visual Score (Pass >=0.5) | — | — | — | — |
