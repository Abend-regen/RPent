# ARX5 real-world evaluation

Run RL Harness V2 on a dual X5 2023 station. Single-arm episodes also need both SocketCAN interfaces and three RealSense cameras. The right service captures all images and reads the left arm. Dual-arm actions run sequentially without inter-arm collision planning.

[中文指南](README.zh-CN.md)

Follow the [ARX5 deployment and troubleshooting guide](../../../robots/rl/REAL_ARX_GUIDE.md) to verify frames, depth and masks on first use or after transferring calibration.

## Install

Use Ubuntu 24.04 x86_64, uv, Python 3.11 and 3.12. Run commands from the RPent source checkout containing this adapter. The evaluator and the hardware services use separate environments. This checkout adapts [RPent's ARX5 motion and camera modules](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/arx5). Install the RLinf driver and vendor SDK separately. The SDK binaries require CPython 3.12.

```bash
export RIG="$HOME/arx5-station"
mkdir -p "$RIG/locks"
git clone --branch harness-v2-rl https://github.com/zhexuanxu/RLinf.git "$RIG/RLinf"
git -C "$RIG/RLinf" checkout --detach f5ed681b1245067e7c0e7593002f59aa7398f115
git clone https://github.com/ARXroboticsX/ARX5_beta.git "$RIG/ARX5_beta"
git -C "$RIG/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
uv venv --python 3.11 "$RIG/eval"
uv pip install --python "$RIG/eval/bin/python" -e '.[test]'
uv venv --python 3.12 "$RIG/edge"
uv pip install --python "$RIG/edge/bin/python" -r tools/rl/real_arx/edge-requirements.txt
uv pip install --python "$RIG/edge/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip check --python "$RIG/edge/bin/python"
cp -n robots/arx5/config/example.yaml "$RIG/station.yaml"
cp -n robots/rl/configs/real_arx.example.yaml "$RIG/eval.yaml"
```

## Configure and observe

In `station.yaml`, fill in the base-to-table transforms, six home joint angles in radians per arm, quoted camera serial numbers and resolutions. Use rigid 4×4 transforms with translations in metres. Map the head optical frame to the table and each wrist optical frame to its J6. Verify the J6-to-grasp offset, CAN mapping and jaw axis against the hardware. Edit `eval.yaml` for the latter two. The template values are examples.

```bash
"$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/rl/test_real_arx.py
```

These checks run offline. Starting a service connects the SDK and may change motor state. Check that the station is free, CAN interfaces are up, an operator is present and the emergency stop is accessible. Share a lock directory across processes. In each terminal, start in the repository root and define these helpers.

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

Run one line per terminal, in order. Match the ports and CAN interfaces to your configuration.

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks" --station-config "$RIG/station.yaml"
arx_eval --arm right --observe-only
```

Without a model URL, the evaluator saves one observation after any initial depth retries. Inspect the images and `observation.json` under `$RIG/runs`. Verify back-projection at known points, table height, jaw direction and home positions. The origin is the active mount or the midpoint of the mounts. Axes align with the table. Model positions use centimetres and controller positions use metres.

## Run an episode

Provide locally accessible SGLang and SAM3 endpoints as described in the model and SAM3 sections of the [Franka guide](../real_franka/README.md). The example stops before the first action. Select `--arm left|right|dual`. ARX5 inherits the unified `rua-r1` episode defaults from `run_toolkit_episode`: `max_parallel_read_calls=1`, `max_actions_per_call=4`, `max_output_retries=1`, `max_turns=40` (single arm) or `60` (dual arm, matching `robodojo=60`), `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None`, `max_tokens=8192`, and dynamic compaction (`48000 / 65536`, `keep_messages=6`, `keep_recent_images=2`, `keep_recent_thinking=2`, `preserve_opening_images=True`).

```bash
arx_eval --arm right --model v2-s80 --model-url http://127.0.0.1:30122/v1 \
  --sam3-endpoint http://127.0.0.1:44879 --observe-only \
  --task "Pick up the red cube and place it onto the white plate."
```

After verifying the setup, restart each active service with `--enable-motion`. For joint home, also pass `--enable-joint-home`. Preview with `arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right`. Check clearance before adding `--execute` to open the gripper and return home.

Replace `--observe-only` with `--confirm` and press Enter at each action prompt to execute, or type `n` to stop. Enter `s` or `f` at the end of a turn to record success or failure. Inspect `outcome.json` and `conversation.json`. If execution is uncertain, inspect the station before issuing any further commands.

### Grasp orientation and inverse kinematics

Each `move_to` previews the full path. The evaluator enables `parallel_jaw_symmetry` by default. Verify finger symmetry and wrist and cable clearance before use, or set `parallel_jaw_symmetry: false` in the evaluation YAML. Preview does not check for collisions with the surroundings.

For an explicit orientation, ARX5 uses Franka's angular comparison for both open jaws and confirmed transport. The equivalent target swaps the fingers by 180° about the tool approach axis. If the requested turn exceeds about 120° and the alternative saves more than 0.15 rad, ARX5 prefers the alternative and reports `parallel_jaw_flip`. The wrist may turn only a few degrees.

With open jaws, only `ik_rejected` triggers a preview of the other pose. With a confirmed grasp, ARX5 checks only the preferred pose for translations over 5 mm. In-place turns keep the requested orientation. Set `parallel_jaw_symmetry: false` if the object must face a specific way during transport.

### Return toward the starting pose

Each arm records its initial TCP pose. For a position-only move with open jaws, ARX5 restores the initial orientation when the target is within 4 cm of that arm's starting point and at least 2 cm closer than the current position. All three positions must be at least 10 cm above the table. Between 4 and 8 cm, ARX5 tries the initial orientation only if holding the current orientation fails IK.

The evaluator keeps the requested XYZ, previews the combined pose and sends at most one move. It reports `start_orientation_restored`. Specify an explicit orientation to override this behavior. Returning to a TCP pose does not guarantee the initial joint angles.

### Check placement depth

For a top-down grasp with confirmed contact, approach the destination within 15 mm in XY and 8° of vertical. For low descents at least 4 cm from pickup, ARX5 estimates the distance from the grasp TCP to the bottom of the object using the exposed pickup surface. The minimum placement height is the receiving surface height plus that distance and 4 mm for release. It raises lower targets only, reporting `placement_z_adjusted`.

For shallow dishes, `center_method` set to `circular_rim` means XY is the fitted rim centre and Z is the median visible surface height. If the head camera clips the rim and the target is within 8 mm of that centre, ARX5 retries a failed depth check on a visible patch of the dish bottom within 2 cm of the target. Both the initial and current frames must show the patch and agree on its height within 4 mm.

ARX5 samples each surface within 2 cm of its center. A partly occluded destination needs at least 40 points, 40% local support, coverage of 3 mm on all four sides, and a 10th-to-90th percentile height spread of at most 8 mm. For borderline measurements, a reliable initial reading must agree within 4 mm. The initial frame cannot replace missing current depth. If the check fails or the required correction exceeds 3 cm, `placement_depth_unverified` stops the batch before motion.

### Check rejected approaches

For an open gripper within 5° of a downward approach, an `ik_rejected` result after the allowed orientations triggers read-only previews. The current head-camera mask must have at least 50% valid depth, avoid the image edges and match the target XY within 10 mm. If matching top heights differ by more than 5 mm, the evaluator skips the previews. It checks heights 7, 6 and 5 cm above the visible top, in that order, and only below the requested Z. The batch stops and `reason` gives the first reachable position in centimetres and its orientation in radians. A new command still needs its own preview and any configured confirmation. Check clearance separately.

If a retry omits the orientation, ARX5 can restore the previewed orientation for the same open gripper. The observation step and control token must match. The requested XY and Z must each be within 8 mm of the suggested hover. The evaluator keeps the requested coordinates, previews the full pose again and reports `hover_orientation_restored`. An explicit orientation takes precedence.

If XY matches but Z differs by more than 8 mm and the gripper is tilted more than 5° from vertical, `approach_orientation_missing` stops the batch before motion. Retry with an explicit pose. Inspect `run.log` for previews and `conversation.json` for the original request, suggested pose and next action.

### Verify a move after a timeout

If a sent move returns `not_reached`, the evaluator may verify that the arm stopped within tolerance. It never resends the move. The controller still uses a 3 mm position tolerance.

The target TCP must be at least 10 cm above the table. The evaluator checks the timeout feedback and fresh readings before and after controller acknowledgement. Each reading must show a rotation error of at most 3°. The position error limit for both TCP and J6 is 5 mm, with an exception for high travel with an open gripper. A verified move reports `completed_within_tolerance`.

A straight lift changes orientation by at most 3°, travels at most 5 mm in XY and rises farther than it travels horizontally. Check obstacle clearance separately.

- **Open gripper** — The opening must be within 0.10 rad of fully open. The starting TCP must be at least 10 cm above the table except for the straight lift after release described below. A descent steeper than 45° skips the check. For a reading with both starting and measured TCP heights at least 10 cm above the table, TCP and J6 each have a 3D error limit of 8 mm and an XY error limit of 5 mm.
- **Straight lift after release** — The TCP may start below 10 cm if the lift immediately follows a successful open command on the same arm and the control token matches. All three readings must show a TCP height of at least 10 cm.
- **Holding an object** — The same arm must have confirmed stationary contact, with no break in the sequence of control tokens. The opening must remain within 0.20 rad of the contact reading and 0.15 rad of the pre-move reading. The requested change in orientation must not exceed 3°. A downward command skips the check. A straight lift must reach at least 4 cm above the pickup TCP. For lateral travel, the start, target and measured TCP must meet that margin and be at least 10 cm above the table.
