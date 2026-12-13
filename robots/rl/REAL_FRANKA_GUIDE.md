# Real Franka Panda / FR3 + Robotiq 2F-85 Zero-Shot RL Deployment Guide

This guide covers deploying a multi-environment RL-trained RPent VLM policy (specifically the `Qwen3.8-27B` Base, Stage 1 `global_step_60`, and Stage 2 `global_step_120` checkpoints under the `harness-v2-rl` workflow) **zero-shot** onto physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Research 3 / Panda robots equipped with Robotiq 2F-85 (or Franka Hand) parallel-jaw grippers and Intel RealSense D435i RGB-D cameras.

> **Ready-to-use scripts**: Sanitized, parameterized wrappers for SGLang TP=4 serving, RPC server lifecycle, safe gripper-first reset, health checks, and evaluation CLI live in [`tools/rl/real_franka/`](../../tools/rl/real_franka/README.md).

---

## 1. Architecture & 100% Sim-to-Real Contract Parity

`tools/rl/run_real_franka.py` and `robots/rl/envs/real_franka_rpc.py` bridge the RL-v2 `RLToolkit` directly onto RPent's battle-tested hardware RPC servers (`robots.franka.env_server` and `robots.dual_franka.env_server`, supporting both single-node and two-node Ray `RealWorldEnv` deployments):

| Layer | Single-Arm (`real_franka`) | Dual-Arm (`real_dual_franka`) | Simulation RL Counterpart |
| :--- | :--- | :--- | :--- |
| **General Frame** | Active arm `panda_link0` (`+X` forward, `+Y` left, `+Z` up) | **Midpoint of left & right `panda_link0`** (`+X` forward, `+Y` toward left arm, `+Z` up) | `robolab` / `libero` / `robotwin` / `robouniverse` |
| **RPC World Frame Bridge** | `panda_link0` (or `left_base` / `right_base` on a dual rig via `--mode single --active-arm left\|right`) | `DualFrankaEnvServer` internal `right_base` shifted by `-0.5 * T_right_from_left.xyz` (zero double-offset) | Exact centimetre parity (`Centimeters`) |
| **`F_T_EE` & Pad TCP** | Unwraps Franka Desk `F_T_EE` (`[0, 0, 0.1034 m, Rz(-45°)]`) to `panda_link8`, then applies dynamic inner-pad midpoint (`0.145..0.165 m`) | Same per arm; wrist eye-on-hand YAMLs auto-bind to `O_T_EE` or `link8` | Exact match with RoboLab DROID + ManiSkill |
| **Soft-Impedance & `q7` Safety** | Single-pass 6-DoF Slerp `move_pose` (`<= 1.5 cm / 0.055 rad` per step, `>= 80 ms` pacing), `rot_tol=0.15 rad`, commanded pitch-hold, and FR3 `q7` (`±2.8973 rad`) 180° parallel-jaw symmetry folding | Same per arm; idle arm untouched | Eliminates soft-impedance stall & `joint_velocity_violation` |
| **Cameras (all RGB-D)** | `third_person` (eye-on-base) + `wrist` (eye-on-hand), with `47.5°` oblique top-slab 3D debiasing + RealSense `0xFFFF` metre-depth guard | `overview` (eye-on-base) + `left_wrist` + `right_wrist` (eye-on-hand) | Uncropped `640×480` → `512×384` (`192` tok/img) |
| **Tools & Workflow** | `view_env`, `segment` (SAM3), `back_project` (MAD `3.5σ` + 1px erosion via `real_robot_filter()`), `execute_actions` (`max_actions=4`, single tool call/turn) | Same with `arm: "left" \| "right"` — **no `finish` tool** | Exact `harness-v2-rl` 4-tool RL schema (`max_turns=40`) |
| **SGLang Parsing & Budgets** | Supports OpenAI `tool_calls` (`--tool-call-parser qwen3_coder`) **and** raw `<think>` + `<tool_call><function=...>` fallback; CLI `--max-response-tokens` (`16384` Base / `8192` RL ckpt), `600s` HTTP timeout | Same | 100% `Qwen35ToolCallParser` parity |

---

## 2. Starting the Services

### 2.1 Serve Base & 120-Step Checkpoint via SGLang (GPU Server)

On an 8× 80 GB H100/A800 server, serve both `Qwen3.8-27B-Base` and `Qwen3.8-27B-Step120` side-by-side at **TP=4** with **`--context-length 98304`** (96k ensures a full 48k compacted history + 16k per-turn Base response never hits context-length rejection):

```bash
# GPUs 0-3 -> Port 30100: Qwen3.8-27B-Base
SGLANG_PYTHON_BIN=/opt/venv/reason/bin/python \
  bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --model-path /path/to/Qwen3.8-27B \
  --model-name Qwen3.8-27B-Base \
  --gpus 0,1,2,3 --port 30100 --dist-port 31100

# GPUs 4-7 -> Port 30121: Qwen3.8-27B-Step120 (actor/hf_checkpoint)
SGLANG_PYTHON_BIN=/opt/venv/reason/bin/python \
  bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --model-path /path/to/Qwen3.8-27B-Step120 \
  --model-name Qwen3.8-27B-Step120 \
  --gpus 4,5,6,7 --port 30121 --dist-port 31121
```

If SGLang runs on a remote cluster behind a jump host, forward both ports directly from the robot control PC (authorize the robot PC's `~/.ssh/id_ed25519.pub` on the GPU server / jump host so no laptop relay is needed):

```bash
nohup ssh -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -N -L 127.0.0.1:30100:127.0.0.1:30100 \
     -L 127.0.0.1:30121:127.0.0.1:30121 <GPU_HOST> \
  > /tmp/vlm_tunnel.log 2>&1 < /dev/null &
```

### 2.2 Start SAM3 & Hardware RPC Server (Robot Control PC)

1. **SAM3 Server** (on local GPU or LAN):
   ```bash
   export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
   python -m rpent.robots.components.sam3_server \
     --transport http --host 127.0.0.1 --port 44879 --cuda-device 0
   ```
2. **Hardware RPC `env_server`** (reuses your existing `rig.yaml` directly; always keep `1 kHz` FCI control on the wired control NIC):
   ```bash
   export RPENT_PYTHON_BIN=/path/to/.venv-dual-franka-real/bin/python
   export RPENT_RIG_YAML=/path/to/verified_rig.yaml
   bash tools/rl/real_franka/start_env_server.sh
   bash tools/rl/real_franka/check_status.sh
   ```
   *(For a native single-arm rig, set `RPENT_ENV_SERVER_MODULE=robots.franka.env_server`.)*

---

## 3. Calibration & Read-Only Live Verification

Before allowing any physical motion, verify SE(3) transforms, `F_T_EE` + Robotiq TCP round-trip, dual-arm midpoint coordinates, and live RGB-D depth streams (connects with `reset_on_connect=False`, **zero robot motion**):

```bash
# Offline + live read-only RPC check (dual-arm midpoint frame):
python3 tools/rl/verify_real_franka_calib.py \
  --config /path/to/verified_rig.yaml \
  --mode dual \
  --live-env-endpoint http://127.0.0.1:18081

# Read-only first-turn VLM + SAM3 planning check (stops automatically before execute_actions):
python3 tools/rl/run_real_franka.py \
  --config /path/to/verified_rig.yaml \
  --mode single --active-arm right \
  --env-endpoint http://127.0.0.1:18081 \
  --sam3-endpoint http://127.0.0.1:44879 \
  --model-url http://127.0.0.1:30121/v1 \
  --model-name Qwen3.8-27B-Step120 \
  --max-response-tokens 8192 \
  --task "Pick up the red cube and place it onto the white plate." \
  --observe-only \
  --output-dir runs/verify_observe_only
```

---

## 4. Running Real-Robot Checkpoint Trials (Single-Arm & Dual-Arm)

### 4.1 Recommended Wrapper (`tools/rl/real_franka/run_eval.sh`)

```bash
# 1) 120-step RL checkpoint (single right arm, default 8192 tokens/turn, max_turns=40)
bash tools/rl/real_franka/run_eval.sh \
  --model step120 --arm right --reset \
  --config /path/to/verified_rig.yaml \
  --max-response-tokens 8192 \
  --task "Pick up the red cube and place it onto the white plate."

# 2) Qwen3.8-27B Base model (MUST use >= 16384 tokens/turn to prevent thinking truncation!)
bash tools/rl/real_franka/run_eval.sh \
  --model base --arm right --reset \
  --config /path/to/verified_rig.yaml \
  --max-response-tokens 16384 \
  --task "Pick up the red cube and place it onto the white plate."

# 3) Dual-arm mode (mount-midpoint General Frame, 3 cameras; use --confirm on first trial)
bash tools/rl/real_franka/run_eval.sh \
  --model step120 --arm dual --reset --confirm \
  --config /path/to/verified_rig.yaml \
  --max-response-tokens 8192 \
  --task "Hand over the cube from the right arm to the left arm."
```

- **Operator controls (autonomous `--no-confirm` mode)**: Type `s` + Enter to mark success and stop cleanly, `f` + Enter to mark failure and stop, or press `Ctrl+C` / physical E-stop at any time.
- **Safe reset between trials**: Always use `bash tools/rl/real_franka/reset_robot.sh [right|left|both]` (or pass `--reset`), which opens Robotiq gripper(s) via direct RS-485 `env.set_gripper_width(0.085)` **before** calling `env.reset()`.

---

## 5. Battle-Tested Real-Robot Pitfalls & Fixes

Every item below was hit and resolved on physical dual-FR3 + Robotiq 2F-85 + 3× RealSense D435i hardware:

| Symptom / Failure | Root Cause | Fix & Operational Guidance |
| :--- | :--- | :--- |
| **`Base` model truncates mid-`<think>` with zero tool calls** | Base `Qwen3.8-27B` reasons much longer than RL-trained checkpoints (`6k–14k` tokens/turn); `max_tokens=8192` cuts off before `<tool_call>`. | Pass `--max-response-tokens 16384` for `Base` (the default in `run_eval.sh --model base`), serve SGLang with `--context-length 98304`, and keep `httpx.Client(timeout=600.0)` (already enabled in `run_real_franka.py`). |
| **`libfranka: motion aborted by reflex! ["joint_velocity_violation"]` when commanding `yaw = +90°`** | Right FR3 home sits at `yaw ≈ -94°` with `q7 ≈ +1.56 rad` (mechanical limit `±2.8973 rad`). Driving directly to `yaw = +90°` pushes `q7` toward `+4.63 rad` into the hard stop; unthrottled `move_pose` step increments (`0.14 rad`) also trip reflex limits. | Fixed in `real_franka_common.py` (`resolve_parallel_jaw_orientation` folds 180° around `+Z_tool` into `[-2.8973, +2.8973]` using live `q7`) and `env_server.py` (`move_pose` capped to `<= 1.5 cm / 0.055 rad` per step with `>= 80 ms` pacing). If reflex ever trips, clear error in Franka Desk and run `start_env_server.sh`. |
| **Hover stalls for `16 × 20s = 320s` and aborts descend (`partial: max_steps`)** | Soft rotational impedance (`40 Nm/rad`) with Robotiq + D435i payload has `0.075–0.11 rad` gravity sag; rigid sim tolerance (`0.04 rad`) + 16-iteration outer retry loop deadlocked, and omitted `orientation_rpy` ratcheted pitch droop. | Fixed in `real_franka_rpc.py` & `real_franka.py`: single-pass 6-DoF Slerp `move_pose`, `position_tolerance_m=0.012`, `rotation_tolerance_rad=0.15`, and persistent `_commanded_rot_gen` pitch-hold across waypoints. |
| **`back_project` / `segment` X-axis ~1.8–2.0 cm bias on oblique overhead D435i** | Steep overhead tilt (`~47°`) exposes the front vertical face of small cubes, pulling full-mask median `world_xyz` toward the camera (`-X`). | Fixed via `debiased_tabletop_object_center` (top-slab 3D center debiasing) in `real_franka_common.py`. |
| **Wrist camera 3D projection off by `17.5 cm` or jumps `4 cm` on yaw rotation** | Outdated wrist eye-on-hand YAML rotated 180° around optical Z, or multiplying `O_T_EE`-calibrated extrinsics by `link8` / fingertip TCP instead of `O_T_EE`. | Always validate all 3 cameras with `tools/rl/verify_real_franka_calib.py --live-env-endpoint ...` before moving; ensure wrist extrinsics use the latest verified `O_T_EE` export. |
| **RealSense depth returns `65.535 m` or `0.065 m` garbage** | Some RealSense pipelines emit `float32` metres containing raw `0xFFFF` (`65.535 m`) invalid sentinels that got double-scaled by `depth_scale=0.001`. | Guarded in `normalize_realsense_depth_m` (`real_franka_common.py`). |
| **`env.reset()` leaves Robotiq gripper closed on the cube** | Resetting an arm in `ResetNeeded` state can reset joints without reopening the RS-485 Robotiq gripper. | Always call `env.set_gripper_width(arm, 0.085)` **before** `env.reset()` (handled automatically by `tools/rl/real_franka/reset_robot.sh`). |
| **SAM3 returns `not_found` for tabletop object** | Prompt wording does not match physical tabletop object color/shape (e.g., prompt says `"orange cube"` while tabletop has a `"red cube"`), or object sits outside `ee_pose_limit_min` (`X < 30 cm`). | Match `--task` object colors to actual tabletop objects and place objects within `X ∈ [32, 58] cm` inside the overhead camera FOV. |
| **`pkill -f env_server` kills your own SSH command (`exit 255`)** | Remote SSH `bash -c "... pkill -f ..."` argv contains the search string. | `start_env_server.sh` filters PIDs via `ps -eo pid,args \| awk ...` matching both module and `--port` — never use `pkill -f`. |
