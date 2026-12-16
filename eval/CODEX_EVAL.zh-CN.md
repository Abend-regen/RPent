# RPent 9 环境仿真 Codex 模型评测指南（`gpt-6-astra` / `gpt-6.3-astra` · `rua-r1`）

> [English Version](CODEX_EVAL.md) | [主评测总览（SGLang / 开源权重 9 环境标准）](README.md)

本文档面向评测与研发同学，说明如何直接使用 **Codex 订阅**（`codex login`）在 **`RPent` `rua-r1` 分支**（严格对齐 `harness-v2-rl` 单工具工作流）下，完成 **`gpt-6-astra`** 与 **`gpt-6.3-astra`** 在全部 **9 个零泄漏仿真环境（共 `2,465` 题 / `2,464` 有效题/模型）** 的标准化评测。

底层通过 OpenAI Codex CLI 官方内置的 **`codex app-server --stdio`**（JSON-RPC 2.0 + `dynamicTools` + `baseInstructions`）驱动——**不需要启动 SGLang**、**不抽取 token**、**不使用非官方反代**，且不产生额外的 OpenAI Platform API 费用。输入经字节级审计确认 **0 旧版 `memory`/`guidance`/特权信息泄漏**。

---

## 1. 锁定评测口径（与 Base / Stage 1 / Stage 2 严格对齐）

正式对比 Base / RL Checkpoint 时，请**不要修改**以下核心协议参数：

| 参数 | 锁定取值 | 说明 |
|---|---|---|
| **代码分支** | `rua-r1` | 严格对齐旧 `harness-v2-rl` 单工具工作流与 9 零泄漏题库 |
| **参评模型** | `gpt-6-astra`、`gpt-6.3-astra` | 通过 `--model-name` 指定 |
| **推理档位** | `xhigh` | 默认锁定 `--effort xhigh` |
| **单轮输出截断上限** | `8192` tokens | 默认锁定 `--max-output-tokens 8192`。任意单轮 `outputTokens`（含 `reasoningOutputTokens`）超过 `8192` 立即判该题失败（`success=false`、`error_kind="response_truncated"`，即使当轮动作碰巧完成任务也覆写判负）并中断，与 Base/RL 的 `max_tokens=8192` 严格对齐 |
| **最大轮次（`max_turns`）** | `40`（LIBERO / LIBERO-PRO / MetaWorld / ManiSkill / RoboTwin / RoboLab）· `50`（RoboUniverse）· `60`（RoboDojo）· `80`（RoboPaint） | 按环境自动强制生效，达上限立刻中断记 `request_limit` |
| **Harness 与上下文压缩** | 保留 Codex 原生 Harness 与默认压缩 | 保持 Astra 原生 `272k` 窗口 / `~258k` 自动压缩，不人为压低压缩阈值 |
| **Prompt 与工具协议** | 逐字注入 RPent `system_prompt`（`baseInstructions`）+ 环境工具 Schema（`dynamicTools`） | 客户端 `StepToolGuard` 严格执行 `rua-r1` 单工具协议：`max_parallel_read_calls=1`、`max_actions_per_call=4`、`max_output_retries=1`、`include_jaw_mm=true`、`enforce_seen_views=false` |
| **会话隔离与落盘** | `ephemeral=true` + 独立 `CODEX_ROLLOUT_TRACE_ROOT` | 不污染交互式 Codex 历史；每题落盘原生 `codex_trace/` 以及 100% 兼容 `eval/scripts/summarize_eval.py` 的无损 `trajectory.json`（`schema_version: 3`） |

### 冻结的 9 环境零泄漏固定题库（每模型 `2,465` 题 / `2,464` 有效题）

全部 9 份题库已版本化存放在 `eval/benchmarks/tier1/`（经 `manifest.json` SHA-256 与 0 训练泄漏硬校验，详情见 [`eval/README.md`](README.md)）：

| # | 环境 (`--envs`) | 题库文件 (`eval/benchmarks/tier1/`) | 题量 | `max_turns` | 默认 SimPool 配置与端口 | 零泄漏 / 构成说明 |
|---|---|---|---:|---:|---|---|
| 1 | `libero` | `libero_200.jsonl` | `200` | `40` | `simpool_liberopro.yaml` (`28561`) | 标准 4 套件 40 题 × `seeds 40..44` |
| 2 | `liberopro` | `liberopro_780.jsonl` | `780` | `40` | `simpool_liberopro.yaml` (`28561`) | 16 扰动套件 156 有效题 × `seeds 40..44`（100% OOD；与 `libero` 共用同一池连续跑） |
| 3 | `robolab` | `robolab_240.jsonl` | `240` | `40` | `simpool_robolab.yaml` (`28564`) | RoboLab-120（64S/39M/17C）× `seeds 1000, 1001` |
| 4 | `robodojo` | `robodojo_270.jsonl` | `270` | `60` | `simpool_robodojo.yaml` (`28563`) | 54 settings × 严格留出官方布局 **`seed=0, layout=20..24`** |
| 5 | `robouniverse` | `robouniverse_200.jsonl` | `200` | `50` | `simpool_robouniverse.yaml` (`28568`) | `heldout500.csv` 分层抽样 100 Franka + 100 AgileX（100% OOD） |
| 6 | `robotwin` | `robotwin_250.jsonl` | `250` *(249 有效)* | `40` | `simpool_robotwin.yaml` (`28562`) | 50 题 × 5 官方 `100000+` 可行 seeds（`place_a2b_right-s100005` 上游无效） |
| 7 | `metaworld` | `metaworld_275.jsonl` | `275` | `40` | `simpool_metaworld.yaml` (`28565`) | 45 ID × 5 未见状态 (`mt1_seed=1000`) + 5 OOD 未见任务 × 10 seeds |
| 8 | `maniskill` | `maniskill_220.jsonl` | `220` | `40` | `simpool_maniskill.yaml` (`28567`) | 全 22 题（20 单臂 + 2 双臂）× `seeds 1000..1009` |
| 9 | `robopaint` | `robopaint_30.jsonl` | `30` | `80` | `simpool_robopaint.yaml` (`28566` + reward `28569`) | 审计 OOD 30 题（`robopaint-test-ood-30-v1`：10 S1 + 10 S2 + 10 S3） |

---

## 2. 环境配置（与具体 GPU 型号/卡数解耦）

评测架构拆分为**客户端（Codex 驱动，纯 CPU）**和**服务端（SimPool 仿真池，GPU 节点）**，既可以**跑在同一台 GPU 机器上（模式 A）**，也可以**在自己电脑跑 Codex、通过 SSH 隧道连远端 GPU 服务器的 SimPool（模式 B）**。

### 2.1 客户端配置（运行 `codex_rollout.py` 的机器，无需 GPU）

客户端不需要安装 `torch`、`sglang`、`openai_codex` 或 `pydantic_ai`。

1. **安装并登录 Codex CLI**：
   ```bash
   codex --version
   codex login
   ```
   验证账号下可正常访问 `gpt-6-astra` / `gpt-6.3-astra` 并查看当前订阅配额：
   ```bash
   python3 -c '
   import asyncio, json, sys
   sys.path.insert(0, ".")
   from eval.scripts.codex_rollout import read_codex_rate_limits
   print(json.dumps(asyncio.run(read_codex_rate_limits()), indent=2))
   '
   ```
2. **准备轻量 Python `>= 3.11` 环境**（仅需 `httpx` 与 `pydantic`）：
   ```bash
   pip install httpx pydantic
   ```
   *(若客户端依赖代理访问 OpenAI，保持代理环境变量即可；`codex_rollout.py` 访问本地 SimPool 时会自动绕过代理。)*

### 2.2 服务端配置（运行仿真池的 GPU 机器）

各仿真器在独立 Python 虚拟环境中运行，由 `tools/rl/serve.py` 统一托管。按你的机器情况任选其一：

#### 方式一：团队已有共享盘预装包（最快）

若共享存储 `$RPENT_PUBLIC_ROOT` 下已备齐 `envs/`、`assets/`（含解压后的 `assets/robopaint/robopaint-test-ood-30-v1/`）、`models/sam3/sam3.pt` 与 `repos/`，每台机器开机后执行一次铺盘即可：

```bash
RPENT_PUBLIC_ROOT=/path/to/shared_root \
RPENT_EVAL_STAGE=/dev/shm/rpent_eval \
ROBOPAINT_XORG_GPU=3 \
  bash eval/scripts/stage_eval_node.sh
```

#### 方式二：从零搭建检查清单

若在全新 GPU 机器从零配置，请逐项配齐（各仿真器细节见 [`robots/rl/README.md`](../robots/rl/README.md)）：

1. **9 个隔离虚拟环境 + 感知/评分服务**：
   - `sam3`：SAM3 分割服务（`sam3.pt` 权重）
   - `libero`：LIBERO-PRO（`LIBERO_TYPE=pro`、MuJoCo EGL、`LIBERO_CONFIG_PATH`）
   - `metaworld`：MetaWorld + MuJoCo EGL（支持 `mt1_seed`）
   - `maniskill`：ManiSkill + SAPIEN/Vulkan（`MS_ASSET_DIR`）
   - `robopaint` + `robopaint-reward`：Unity AgentArk 运行时 + DINOv2/SigLIP 评分服务 + 解压 `robopaint-test-ood-30-v1.tar.gz` 到 `ROBOPAINT_DATASET_ROOT` + 在非 Isaac 单卡用 `tools/rl/start_headless_xorg.sh start <gpu> 100` 启动 headless Xorg
   - `robotwin`：RoboTwin 2.0 + SAPIEN/Vulkan + CuRobo（`ROBOTWIN_ASSETS_PATH`）
   - `robolab`：Isaac Sim 5.x + RoboLab 与 RoboUniverse（`ROBOUNIVERSE_DATA_ROOT` / `ROBOUNIVERSE_RLINF_ROOT` / `RPENT_ROBOUNIVERSE_ASSET_CACHE`）
   - `robodojo`：Isaac Sim 5.x + RoboDojo（`ROBODOJO_ASSETS_ROOT` / `ROBODOJO_MESH_STORE_DIR`）
2. **原生图形库与 Vulkan 校验**：
   - 仿真器进程的 `LD_LIBRARY_PATH` 必须指向宿主机原生 OpenGL/EGL/Vulkan 库（如 `/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64`），切勿混入 CUDA `compat/` 目录。
   - 确认分配给 `maniskill` / `robotwin` / `robolab` / `robodojo` / `robouniverse` 的每张 GPU 均可正常初始化 Vulkan/EGL。
3. **离线 Isaac Nucleus 别名**（无外网集群运行 `robolab` / `robodojo` / `robouniverse` 必配）：
   在节点本地配置 `/root/.nvidia-omniverse/config/omniverse.toml`，将 Nucleus S3 地址映射到本地 `isaac_nucleus/` 目录。
4. **按你机器的卡数和显存调整 `simpool_<env>.yaml`**：
   将 `eval/configs/` 复制一份到自己的配置目录（例如 `./my_simpool_configs/`），按实际路径、GPU 列表与显存容量修改 `gpus` 和 `workers`：
   - **一次只跑一个仿真池**：逐环境串联运行，最大化可用显存（`libero` 与 `liberopro` 自动复用同一个 LIBERO 池）。
   - **严格 Isaac 物理分卡隔离**：运行 `robolab`、`robodojo`、`robouniverse` 时，**严禁将 Isaac Sim（CUDA MPS + Vulkan）与 `sam3` 或 Xorg 放在同一张 GPU 上**；`robopaint` 的 Xorg 只开在非 Isaac 单卡上。
   - **并发设置原则**：根据每张卡的可用显存确定 `workers`，启动评测时将 `--concurrency` 设为 `<= workers` 即可。

---

## 3. 启动评测、断点续跑与汇总

### 3.1 2 题冒烟验证（首次启动必跑）

正式开跑前，先用 `--limit 2` 确认环境、网络、Codex 登录与落盘全部畅通：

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

### 3.2 模式 A：GPU 机单机全自动串联跑完 9 环境（推荐）

`run_tier1_codex_eval.py` 会自动依次启动单个 SimPool（`libero` → `liberopro` 复用同一池）→ 跑完该环境（内置 `--resume` 与最多 4 轮瞬态重试）→ 生成该环境 `eval_summary.{json,md}` → 干净停池并清理 MPS / Carbonite 信号量 → 自动切换下一个环境：

```bash
export RPENT_SERVE_PYTHON=/path/to/host_python_with_fastapi_uvicorn
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs

# 评测 gpt-6-astra（全部 9 环境 2,465 题；如需只测部分环境可加 --envs libero liberopro ...）
python3 -u eval/scripts/run_tier1_codex_eval.py \
  --model-name gpt-6-astra \
  --model-tag gpt-6-astra_xhigh \
  --effort xhigh \
  --max-output-tokens 8192 \
  --max-parallel-read-calls 1 \
  --config-dir /path/to/your_simpool_configs \
  --concurrency <你的并发数> \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

*(评测 `gpt-6.3-astra` 只需将 `--model-name` 和 `--model-tag` 替换为 `gpt-6.3-astra` / `gpt-6.3-astra_xhigh`。)*

### 3.3 模式 B：本机电脑跑 Codex + SSH 隧道连远端 GPU SimPool

若 Codex 登录在个人电脑/Mac 上，仿真池跑在远端 GPU 服务器上：

1. **在 GPU 服务器上**启动单个环境 SimPool：
   ```bash
   PYTHONPATH="$PWD" python3 -u tools/rl/serve.py \
     --config /path/to/your_simpool_configs/simpool_liberopro.yaml
   ```
2. **在本机**建立 SSH 端口转发：
   ```bash
   ssh -N -L 28561:127.0.0.1:28561 <gpu_server>
   ```
3. **在本机**使用 `--remote-sim-url` 启动该环境评测：
   ```bash
   python3 -u eval/scripts/run_tier1_codex_eval.py \
     --model-name gpt-6-astra \
     --model-tag gpt-6-astra_xhigh \
     --effort xhigh \
     --max-output-tokens 8192 \
     --max-parallel-read-calls 1 \
     --envs libero \
     --remote-sim-url http://127.0.0.1:28561 \
     --concurrency <你的并发数> \
     --output-root ./eval_runs
   ```
   其余 8 个环境同理替换 `--envs` 与对应端口（`liberopro:28561`、`metaworld:28565`、`maniskill:28567`、`robopaint:28566`、`robotwin:28562`、`robolab:28564`、`robodojo:28563`、`robouniverse:28568`）。

> **断点续跑与配额保护**：脚本默认开启 `--resume` 与 `--max-rate-limit-pct 95`（达到 7 天订阅配额 95% 自动停止派发新题）。无论中途断网、停机还是触发配额暂停，之后直接**原样重跑同一条命令**即可自动跳过已完成的 `trajectory.json`，只补跑未完成题目。

---

## 4. 指标汇总与复盘诊断

使用 `eval/scripts/summarize_eval.py` 一键生成 `gpt-6-astra` 与 Base / Stage 1 / Stage 2 等模型的并排 9 环境对比表（Markdown + JSON）：

```bash
python3 eval/scripts/summarize_eval.py \
  --runs \
    gpt-6-astra_xhigh="$RPENT_EVAL_OUTPUT_ROOT/gpt-6-astra_xhigh" \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/eval_9env_astra.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/eval_9env_astra.md"
```

### 每题落盘诊断信息（`<output_root>/<model_tag>/<env>/episodes/<episode_key>/`）

- `trajectory.json`（`schema_version: 3`）：无损完整对话 `full_messages`、精确 `usage`（`prompt_tokens` / `cached_tokens` / `completion_tokens` / `reasoning_tokens`）、`rollout_config` 与 `outcome`（含 `max_turn_output_tokens`、`turns_over_8192`、`per_turn_usage`、`non_robot_tool_calls_count`，以及 RoboPaint 连续视觉评分 `reward`）。
- `codex_trace/`：通过 `CODEX_ROLLOUT_TRACE_ROOT` 留存的 Codex 原生 trace（`trace.jsonl` 与载荷），用于复盘每轮 `functions.exec` 代码、传图情况与协议告警。
- `summary.json`（位于 `<env>/` 目录）：汇总完成数、SR、`response_truncated` 截断数、`infra_errors` 与评测前后订阅配额百分比。
