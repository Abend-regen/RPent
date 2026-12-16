# ARX5 真机评测

在同一台控机上用 RL Harness V2 评测双臂 X5 2023 工位。即使只测一只手臂，也需要两路 SocketCAN 和三台 RealSense。右臂服务采集所有图像并查询左臂。双臂按顺序执行动作，没有双臂避碰规划。

首次运行或迁移标定时，先按 [ARX5 真机标定与验收](../../../robots/rl/REAL_ARX_GUIDE.md) 核对坐标系、深度和目标掩码。

## 安装

使用 Ubuntu 24.04 x86_64、uv、Python 3.11 和 3.12。从含本次改动的 RPent 源码根目录运行。评测和硬件服务分别使用两个环境。运动与采集模块来自 [RPent 的 ARX5 实现](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/arx5)。驱动和厂商 SDK 另行安装。SDK 的二进制扩展要求 CPython 3.12。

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

## 配置与观测

在 `station.yaml` 填写双臂基座到桌面的变换、各臂六个回零关节角（弧度）、相机序列号（加引号）和分辨率。外参均为 4×4 刚体变换，平移用米。顶相机光学系转到桌面，腕相机光学系转到对应 J6。在 `eval.yaml` 核实 CAN 分配和夹爪闭合轴。按实物核对 J6 到抓取点的偏移。模板中的数值只是示例。

```bash
"$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/rl/test_real_arx.py
```

以上检查不连接设备。启动服务会连接 SDK，可能改变电机状态。确认工位无人占用、CAN 接口已就绪、急停可用且有人看护。所有进程共用锁目录。各终端进入源码根目录并定义以下变量和函数。

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

按顺序在三个终端分别执行一行。端口和 CAN 接口须与配置一致。

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks" --station-config "$RIG/station.yaml"
arx_eval --arm right --observe-only
```

未提供模型地址时只保存一组观测。初始深度不足时会重采。查看 `$RIG/runs` 下的图像和 `observation.json`，用已知位置核验反投影、桌面高度、夹爪方向和回零位。单臂原点在活动臂基座，双臂原点在两基座中点，坐标轴沿桌面。模型用厘米，控制器用米。

## 评测

正式评测另需本地可访问的 SGLang 和 SAM3 服务，参见 [Franka 评测指南](../real_franka/README.md) 的模型和 SAM3 部分。以下命令在首个动作前停止。选择 `--arm left|right|dual`。ARX5 直接复用 `run_toolkit_episode` 统一 `rua-r1` 评测默认配置：`max_parallel_read_calls=1`、`max_actions_per_call=4`、`max_output_retries=1`、单臂 40 轮 / 双臂 60 轮（对齐 `robodojo=60`）、`temperature=1.0`、`top_p=0.95`、`top_k=20`、`seed=None`、每轮 `max_tokens=8192`，以及动态上下文压缩（`48000 / 65536`、`keep_messages=6`、`keep_recent_images=2`、`keep_recent_thinking=2`、`preserve_opening_images=True`）。

```bash
arx_eval --arm right --model v2-s80 --model-url http://127.0.0.1:30122/v1 \
  --sam3-endpoint http://127.0.0.1:44879 --observe-only \
  --task "Pick up the red cube and place it onto the white plate."
```

核验后，给参与实验的手臂服务加 `--enable-motion` 并重启。若要回零，同时加 `--enable-joint-home`。先用 `arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right` 预览，核实路径后加 `--execute` 才会张开夹爪并回零。

将评测命令中的 `--observe-only` 换成 `--confirm`，在动作提示处按回车执行，输入 `n` 则停止本轮。轮末输入 `s` 或 `f` 标记成功或失败。检查 `outcome.json` 和 `conversation.json`。执行结果不确定时先检查现场，避免重发动作。

### 抓取姿态与逆运动学

每次 `move_to` 先预检完整路径。默认启用 `parallel_jaw_symmetry`。使用前请确认两指对称且腕部和线缆有足够转动空间，否则在评测 YAML 中设置 `parallel_jaw_symmetry: false`。预检不检查环境碰撞。

模型明确指定姿态时，空爪移动和确认抓稳后的搬运共用 Franka 的转角比较方法。两种等价姿态绕工具接近轴相差 180°。若原姿态所需转角超过约 120°，且改用等价姿态能少转超过 0.15 rad，ARX5 优先选用等价姿态，并记录 `parallel_jaw_flip`。腕部实际可能只转几度。

空爪时，只有预检返回 `ik_rejected` 才尝试另一姿态。确认抓稳后，平移超过 5 mm 时只预检优先姿态，原地转动则保留指定朝向。若搬运时物体必须朝向特定方向，请设置 `parallel_jaw_symmetry: false`。

### 回到起始位置附近

每只手臂单独记录本轮起始 TCP 位姿。空爪移动只给坐标时，若目标距起点不超过 4 cm，且比当前位置离起点至少近 2 cm，ARX5 会恢复起始朝向。起点、当前位置和目标均须离桌面至少 10 cm。距起点 4 至 8 cm 时，只有保持当前姿态未通过 IK 预检，才尝试起始朝向。

系统保留请求坐标，将位置与朝向一起预检，最多下发一条移动指令。采用起始朝向时记录 `start_orientation_restored`。需要其他朝向时请明确指定。TCP 回到起始位姿不保证每个关节都回到初始角度。

### 复核放置深度

从上方抓稳后，先移到放置点上方，水平偏差控制在 15 mm 内，工具偏离竖直向下不超过 8°。距离抓取点至少 4 cm 的低位下降会触发复核。系统用抓取时的 TCP 高度减去露出的原支撑面高度，估算夹爪到物体底部的距离。目标支撑面高度加上该距离和 4 mm 松爪间隙，就是最低放置高度。只上调过低的目标，并记录 `placement_z_adjusted`。

浅盘的 `center_method` 为 `circular_rim` 时，XY 取盘沿的拟合圆心，Z 取可见表面的高度中位数。若部分盘沿超出头部相机视野，且放置点距拟合圆心不超过 8 mm，常规复核失败后，系统会在放置点周围 2 cm 内选一块可见的盘底复核深度。初始帧和当前帧都须能测到这块盘底，两帧高度差不得超过 4 mm。

两处支撑面均在中心半径 2 cm 内采样。放置点部分遮挡时，当前帧至少要有 40 个支撑面点，占局部点数至少 40%。支撑面点须向四侧各覆盖至少 3 mm，高度第 90 与第 10 百分位之差不超过 8 mm。边界情况下，初始帧还须有可靠测量，且两帧高度差不超过 4 mm。当前帧缺少深度数据时不会直接采用历史深度。若复核失败或需上调超过 3 cm，系统会在移动前返回 `placement_depth_unverified`，停止当前批次。

### 查看候选高度

夹爪接近全开、显式指定的接近方向与竖直向下相差不超过 5°，且所有允许的朝向都返回 `ik_rejected` 时，评测端会尝试只读预检。当前头部相机的目标掩码须满足三个条件。掩码未触边，有效深度至少占 50%，中心与目标的 XY 距离不超过 10 mm。若匹配到的顶面高度相差超过 5 mm，则跳过预检。按顶面上方 7、6、5 cm 的顺序，只检查低于原目标的高度。当前批次停止，`reason` 返回首个可达候选的位置（厘米）和姿态（弧度）。新指令须重新预检并按原设置确认。现场还需单独核对避障间隙。

重试时若只给坐标，ARX5 可沿用预检通过的姿态。同一只夹爪须保持张开，观测步和控制令牌须保持不变。请求位置与候选悬停点的 XY 距离和 Z 高度差均不得超过 8 mm。系统保留本次请求的坐标，重新预检完整位姿，并在结果中记录 `hover_orientation_restored`。若重试时明确给出姿态，则以新姿态为准。

若 XY 匹配但高度差超过 8 mm，且夹爪偏离竖直向下超过 5°，系统会返回 `approach_orientation_missing`，停止当前批次。再次请求时请明确给出完整位姿。可在 `run.log` 查看候选预检，在 `conversation.json` 核对原请求、建议位姿和后续动作。

### 复核超时动作是否到位

已下发的移动返回 `not_reached` 时，评测端可复核机械臂停稳后是否到位，不会重发移动指令。控制器的位置容差仍为 3 mm。

目标 TCP 须离桌面至少 10 cm。评测端检查超时反馈和控制器恢复前后的新读数。三次读数的姿态误差均须不超过 3°。除空爪高位移动外，抓取 TCP 和 J6 的位置误差各须不超过 5 mm。复核通过会记录 `completed_within_tolerance`。

直线上抬的姿态变化不超过 3°，XY 位移不超过 5 mm，且上升距离大于水平位移。仍需单独检查沿途障碍物。

- **空爪移动**时，夹爪距全开不超过 0.10 rad。除松爪后的直线上抬外，起点 TCP 也须离桌面至少 10 cm。向下俯角超过 45° 的移动跳过复核。若起点和实测 TCP 均离桌面至少 10 cm，TCP 和 J6 的三维位置误差各允许达到 8 mm，前提是各自的 XY 误差不超过 5 mm。
- **松爪后直线上抬**时，若同一只手臂的上一条指令成功张爪且控制令牌一致，允许起点离桌面不足 10 cm。三次实测 TCP 均须离桌面至少 10 cm。
- **持物移动**时，同一只手臂须已确认夹爪静止接触，且控制令牌连续。夹爪开度与抓取时的差值须在 0.20 rad 内，与移动前的差值须在 0.15 rad 内。目标姿态与起点相差不超过 3°，持物下降跳过复核。直线上抬后，实测 TCP 须比抓取时至少高 4 cm。横向搬运时，起点、目标和实测 TCP 均须满足这个高度差，且离桌面至少 10 cm。
