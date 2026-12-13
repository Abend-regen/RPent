# Real-Franka Deployment Scripts (`tools/rl/real_franka`)

Sanitized, ready-to-use shell wrappers for serving `Qwen3.8-27B` checkpoints (TP=4 SGLang) and running zero-shot single-arm or dual-arm Franka Research 3 + Robotiq 2F-85 trials under the `harness-v2-rl` workflow.

## Scripts

| Script | Runs On | Responsibility |
| :--- | :--- | :--- |
| `launch_sglang_tp4.sh` | GPU Server (H100 / A800) | Starts SGLang TP=4 (or auto-TP from `--gpus`) with `--context-length 98304`, `--reasoning-parser qwen3`, and `--tool-call-parser qwen3_coder`. |
| `start_env_server.sh` | Robot Control PC | Safely restarts `robots.dual_franka.env_server` (or `robots.franka.env_server`) on `--port $RPENT_ENV_PORT` and waits for `env.get_env_meta`. |
| `check_status.sh` | Robot Control PC | Read-only check of SAM3 (`44879`), RPC (`18081`), VLM endpoints (`30100`/`30121`), and per-arm `joint_health`. |
| `reset_robot.sh` | Robot Control PC | Opens Robotiq gripper(s) via direct RS-485 (`85 mm`) **before** calling `env.reset()`, then prints `joint_health`. |
| `run_eval.sh` | Robot Control PC | Runs `tools/rl/run_real_franka.py` with `--model <step120\|base>`, `--max-response-tokens <N>` (`base` defaults to `16384`, `step120` to `8192`), `--arm <right\|left\|dual>`, `--max-turns 40`, and `--reset`. |

## Quickstart

### 1. Serve Base & Step120 on a GPU Node (e.g., 8× 80 GB H100/A800)

```bash
# Base model on GPUs 0-3 (port 30100)
SGLANG_PYTHON_BIN=/opt/venv/reason/bin/python \
  bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --model-path /path/to/Qwen3.8-27B \
  --model-name Qwen3.8-27B-Base \
  --gpus 0,1,2,3 --port 30100 --dist-port 31100

# 120-step RL checkpoint on GPUs 4-7 (port 30121)
SGLANG_PYTHON_BIN=/opt/venv/reason/bin/python \
  bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --model-path /path/to/Qwen3.8-27B-Step120 \
  --model-name Qwen3.8-27B-Step120 \
  --gpus 4,5,6,7 --port 30121 --dist-port 31121
```

Forward both ports from the robot control PC over SSH:

```bash
ssh -N -L 127.0.0.1:30100:127.0.0.1:30100 \
       -L 127.0.0.1:30121:127.0.0.1:30121 <GPU_HOST>
```

### 2. Start Hardware RPC & Run Trials on the Robot Control PC

```bash
export RPENT_PYTHON_BIN=/path/to/.venv-dual-franka-real/bin/python
export RPENT_RIG_YAML=/path/to/verified_rig.yaml

# Start hardware RPC and run read-only check
bash tools/rl/real_franka/start_env_server.sh
bash tools/rl/real_franka/check_status.sh

# Evaluate 120-step RL checkpoint (single right arm, 8k tokens/turn)
bash tools/rl/real_franka/run_eval.sh \
  --model step120 --arm right --reset \
  --config "${RPENT_RIG_YAML}" \
  --max-response-tokens 8192 \
  --task "Pick up the red cube and place it onto the white plate."

# Evaluate Base model (single right arm, 16k tokens/turn to prevent truncation)
bash tools/rl/real_franka/run_eval.sh \
  --model base --arm right --reset \
  --config "${RPENT_RIG_YAML}" \
  --max-response-tokens 16384 \
  --task "Pick up the red cube and place it onto the white plate."

# Evaluate dual-arm (mount-midpoint General Frame; pass --confirm on first trial)
bash tools/rl/real_franka/run_eval.sh \
  --model step120 --arm dual --reset --confirm \
  --config "${RPENT_RIG_YAML}" \
  --task "Hand over the cube from the right arm to the left arm."
```

See [`robots/rl/REAL_FRANKA_GUIDE.md`](../../../robots/rl/REAL_FRANKA_GUIDE.md) for full calibration, kinematics, and troubleshooting details.
