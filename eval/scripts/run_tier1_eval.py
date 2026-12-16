#!/usr/bin/env python3
"""Single-node 4+4 Tier-1 evaluation orchestrator (SGLang TP=4 on GPUs 4..7 + 1 SimPool at a time on GPUs 0..3).

Features:
- Starts or reuses SGLang TP=4 (BF16 + MTP + mamba_full_memory_ratio=1.3 + NCCL_NVLS_ENABLE=0).
- Runs environments sequentially in fast-to-slow order:
    liberopro (980) -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)
- Between environments, cleanly stops serve.py, all simulator/SAM3/CuRobo workers, and CUDA MPS
  daemons on GPUs 0..3, clears /dev/shm/sem.carbonite-*, and verifies GPUs 0..3 return to ~0 MiB.
- Drives RPent's unmodified `robots.rl.sft.rollout` with exact RL-aligned evaluation parameters,
  full-pool concurrency, `--save-trajectory`, `--resume`, and automatic infra-retry sweeps until
  100% of scheduled episodes complete.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EVAL_ROOT.parent
BENCH_DIR = EVAL_ROOT / "benchmarks" / "tier1"
CONFIG_DIR = EVAL_ROOT / "configs"
SCRIPTS_DIR = EVAL_ROOT / "scripts"

STAGE = Path(os.environ.get("RPENT_EVAL_STAGE", "/dev/shm/rpent_eval"))
SGLANG_VENV_PY = Path(os.environ.get("RPENT_SGLANG_PYTHON", sys.executable))
SERVE_HOST_PY = Path(os.environ.get("RPENT_SERVE_PYTHON", "/opt/venv/reason/bin/python"))
DEFAULT_TOKENIZER_ENV = os.environ.get("RPENT_EVAL_TOKENIZER", "")
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("RPENT_EVAL_OUTPUT_ROOT", "./eval_runs"))

ENV_SPECS: dict[str, dict[str, Any]] = {
    "liberopro": {
        "benchmark": "liberopro_980.jsonl",
        "config": "simpool_liberopro.yaml",
        "sim_key": "libero",
        "port": 28561,
        "concurrency": 48,
        "max_turns": 40,
        "expected": 980,
        "health_urls": ["http://127.0.0.1:28561/health"],
        "is_isaac": False,
    },
    "robotwin": {
        "benchmark": "robotwin_250.jsonl",
        "config": "simpool_robotwin.yaml",
        "sim_key": "robotwin",
        "port": 28562,
        "concurrency": 48,
        "max_turns": 40,
        "expected": 250,
        "health_urls": ["http://127.0.0.1:28562/health"],
        "is_isaac": False,
    },
    "robolab": {
        "benchmark": "robolab_240.jsonl",
        "config": "simpool_robolab.yaml",
        "sim_key": "robolab",
        "port": 28564,
        "concurrency": 30,
        "max_turns": 40,
        "expected": 240,
        "health_urls": ["http://127.0.0.1:28564/health"],
        "is_isaac": True,
    },
    "robodojo": {
        "benchmark": "robodojo_270.jsonl",
        "config": "simpool_robodojo.yaml",
        "sim_key": "robodojo",
        "port": 28563,
        "concurrency": 27,
        "max_turns": 60,
        "expected": 270,
        "health_urls": ["http://127.0.0.1:28563/health"],
        "is_isaac": True,
    },
    "robouniverse": {
        "benchmark": "robouniverse_200.jsonl",
        "config": "simpool_robouniverse.yaml",
        "sim_key": "robouniverse",
        "port": 28568,
        "concurrency": 42,
        "max_turns": 50,
        "expected": 200,
        "health_urls": ["http://127.0.0.1:28568/health"],
        "is_isaac": True,
    },
}

DEFAULT_ENV_ORDER = ("liberopro", "robotwin", "robolab", "robodojo", "robouniverse")


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [tier1_eval] {msg}", flush=True)


def http_get_json(url: str, timeout: float = 5.0) -> tuple[bool, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = resp.read().decode("utf-8", errors="ignore")
            try:
                return True, json.loads(body)
            except json.JSONDecodeError:
                return True, body
    except Exception as exc:
        return False, str(exc)


def wait_http_ok(
    urls: list[str],
    timeout_s: float = 1800.0,
    label: str = "service",
    pid_file: Path | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        if pid_file is not None and pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                raise RuntimeError(f"{label} process exited prematurely before becoming ready!")
        results = {}
        all_ok = True
        for u in urls:
            ok, payload = http_get_json(u, timeout=5.0)
            if ok and isinstance(payload, dict) and payload.get("ok") is False:
                ok = False
            results[u] = (ok, payload)
            if not ok:
                all_ok = False
        if all_ok:
            log(f"READY ({label}): {urls}")
            return
        now = time.monotonic()
        if now - last_log >= 20.0:
            pending = {u: str(p)[:120] for u, (ok, p) in results.items() if not ok}
            log(f"Waiting for {label}... pending={pending}")
            last_log = now
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for {label}: {urls}")


def get_gpu_mem_mib(gpus: tuple[int, ...] = (0, 1, 2, 3)) -> dict[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[int, int] = {}
    for line in out.strip().splitlines():
        idx_s, mem_s = [x.strip() for x in line.split(",")]
        idx = int(idx_s)
        if idx in gpus:
            res[idx] = int(mem_s)
    return res


def teardown_simpool(pid_file: Path | None = None) -> None:
    """Cleanly stop serve.py and all simulator / SAM3 / CuRobo / MPS workers on GPUs 0..3.

    Never touches SGLang running on GPUs 4..7.
    """
    log("Tearing down SimPool on GPUs 0..3 (preserving SGLang on GPUs 4..7)...")
    if pid_file is not None and pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(4.0)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)

    # Terminate any lingering simulator / perception worker processes from /dev/shm/rpent_eval
    patterns = [
        "/dev/shm/rpent_eval/repos/RPent/tools/rl/serve.py",
        "/dev/shm/rpent_eval/envs/sam3/bin/python",
        "/dev/shm/rpent_eval/envs/libero/bin/python",
        "/dev/shm/rpent_eval/envs/robotwin/bin/python",
        "/dev/shm/rpent_eval/envs/robolab/bin/python",
        "/dev/shm/rpent_eval/envs/robodojo/bin/python",
        "robots.rl.pool.worker",
        "robots.rl.pool.server",
        "curobo_server",
        "sam3_server",
    ]
    for sig in ("-TERM", "-KILL"):
        for pat in patterns:
            subprocess.run(["pkill", sig, "-f", pat], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2.5)

    # Stop any CUDA MPS daemons on GPUs 0..2 (never touch GPUs 4..7)
    for g in (0, 1, 2, 3):
        mps_pipe = Path(f"/tmp/nvidia-mps-gpu{g}")
        if mps_pipe.exists():
            env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(mps_pipe)}
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                text=True,
                env=env,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    subprocess.run(
        ["pkill", "-KILL", "-f", "nvidia-cuda-mps"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Clear stale Isaac / Carbonite POSIX semaphores
    subprocess.run(
        "rm -f /dev/shm/sem.carbonite-* /dev/shm/carbonite-* /dev/shm/carb-RStringInternals-* 2>/dev/null || true",
        shell=True,
        check=False,
    )

    # Wait briefly for GPU memory on 0..3 to drain
    for _ in range(15):
        mem = get_gpu_mem_mib((0, 1, 2, 3))
        if all(v < 500 for v in mem.values()):
            log(f"GPUs 0..3 clean: {mem} MiB")
            return
        time.sleep(2.0)
    log(f"[WARN] Residual VRAM on GPUs 0..3 after teardown: {get_gpu_mem_mib((0, 1, 2, 3))} MiB")


def stop_sglang(port: int) -> None:
    pid_file = STAGE / "pids" / f"sglang_{port}.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(5.0)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)
    for sig in ("-TERM", "-KILL"):
        subprocess.run(
            ["pkill", sig, "-f", "sglang.launch_server"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["pkill", sig, "-f", "sglang::"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(3.0)
    log(f"GPUs 4..7 after SGLang stop: {get_gpu_mem_mib((4, 5, 6, 7))} MiB")


def ensure_sglang(
    *,
    model_path: Path,
    served_name: str,
    port: int,
    use_mtp: str,
    draft_model_path: str,
    sglang_python: Path,
    restart: bool = False,
) -> None:
    models_url = f"http://127.0.0.1:{port}/v1/models"
    ok, payload = http_get_json(models_url, timeout=3.0)
    if ok and not restart:
        ids = [m.get("id") for m in (payload.get("data") or [])] if isinstance(payload, dict) else []
        if served_name in ids:
            log(f"Reusing already-running SGLang on :{port} serving {served_name}")
            return
        log(f"SGLang on :{port} serves {ids} != {served_name}; restarting...")
        stop_sglang(port)
    elif restart:
        stop_sglang(port)

    log_file = STAGE / "logs" / f"sglang_{served_name}_{port}.log"
    pid_file = STAGE / "pids" / f"sglang_{port}.pid"
    attempts = [use_mtp]
    if use_mtp == "auto":
        attempts.append("off")
    last_exc: Exception | None = None
    for idx, mtp_mode in enumerate(attempts):
        if idx > 0:
            log(f"[WARN] SGLang failed with USE_MTP={attempts[idx - 1]}; retrying cleanly with USE_MTP={mtp_mode}...")
            stop_sglang(port)
        env = dict(os.environ)
        env["USE_MTP"] = mtp_mode
        env["DRAFT_MODEL_PATH"] = draft_model_path
        env.setdefault("SGLANG_PYTHON_BIN", str(sglang_python))
        subprocess.run(
            [
                "bash",
                str(SCRIPTS_DIR / "start_sglang_tp4.sh"),
                str(model_path),
                served_name,
                str(port),
                str(log_file),
                str(pid_file),
            ],
            env=env,
            check=True,
        )
        try:
            wait_http_ok([models_url], timeout_s=900.0, label=f"SGLang({served_name},mtp={mtp_mode})", pid_file=pid_file)
            return
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _read_simpool_workers(cfg_path: Path, sim_key: str) -> int | None:
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        sim = ((data or {}).get("simulators") or {}).get(sim_key) or {}
        w = sim.get("workers")
        return int(w) if w is not None else None
    except Exception:
        return None


def start_simpool(env_name: str, config_dir: Path = CONFIG_DIR) -> tuple[Path, int | None]:
    spec = ENV_SPECS[env_name]
    cfg_path = config_dir / spec["config"]
    if not cfg_path.is_file():
        cfg_path = CONFIG_DIR / spec["config"]
    cfg_workers = _read_simpool_workers(cfg_path, str(spec["sim_key"]))
    log_dir = STAGE / "logs"
    pid_dir = STAGE / "pids"
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"serve_{env_name}.log"
    pid_file = pid_dir / f"serve_{env_name}.pid"

    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(STAGE / "repos" / "RPent")
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64"

    cmd = [
        str(SERVE_HOST_PY),
        "-u",
        str(STAGE / "repos" / "RPent" / "tools" / "rl" / "serve.py"),
        "--config",
        str(cfg_path),
    ]
    fh = log_file.open("wb")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    fh.close()
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    log(f"Started SimPool [{env_name}] PID={proc.pid} config={cfg_path} workers={cfg_workers} log={log_file}")
    wait_http_ok(spec["health_urls"], timeout_s=1800.0, label=f"SimPool({env_name})")
    log(f"SimPool [{env_name}] VRAM on GPUs 0..3: {get_gpu_mem_mib((0, 1, 2, 3))} MiB")
    return pid_file, cfg_workers


def count_completed(out_dir: Path) -> int:
    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return 0
    return sum(1 for p in ep_root.glob("*/trajectory.json"))


def run_rollout_env(
    *,
    env_name: str,
    model_url: str,
    model_name: str,
    output_dir: Path,
    tokenizer_dir: Path,
    sglang_python: Path,
    concurrency_override: int | None = None,
    worker_cap: int | None = None,
    seed: int | None = None,
    limit: int | None = None,
    keep_messages: int = 6,
    keep_recent_images: int = 2,
    keep_recent_thinking: int = 2,
    top_p: float = 0.95,
    top_k: int = 20,
    max_parallel_read_calls: int = 1,
    max_sweeps: int = 4,
) -> int:
    spec = ENV_SPECS[env_name]
    bench_jsonl = BENCH_DIR / spec["benchmark"]
    assert bench_jsonl.is_file(), f"Missing benchmark file: {bench_jsonl}"
    target = limit if limit is not None else int(spec["expected"])
    concurrency = concurrency_override if concurrency_override is not None else int(spec["concurrency"])
    if worker_cap is not None and worker_cap > 0:
        concurrency = min(concurrency, worker_cap)
    if limit is not None:
        concurrency = min(concurrency, limit)
    max_turns = int(spec["max_turns"])

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "rollout.log"

    # Build clean env using SGLang venv (has Qwen3.8 transformers + httpx + pydantic)
    venv_root = sglang_python.parent.parent
    nv_lib_dirs: list[str] = []
    for nv_root in sorted(venv_root.glob("lib/python*/site-packages/nvidia")):
        nv_lib_dirs.extend(str(p) for p in sorted(nv_root.glob("*/lib")))
    nv_libs = ":".join(nv_lib_dirs)
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if nv_libs:
        env["LD_LIBRARY_PATH"] = f"{nv_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    for sweep in range(1, max_sweeps + 1):
        done_before = count_completed(output_dir)
        if done_before >= target:
            log(f"[{env_name}] Already complete ({done_before}/{target}); skipping rollout.")
            return done_before

        cmd = [
            str(sglang_python),
            "-u",
            "-m",
            "robots.rl.rollout",
            "--model-url",
            model_url,
            "--model-name",
            model_name,
            "--provider",
            "sglang",
            "--sim-url",
            f"http://127.0.0.1:{spec['port']}",
            "--tasks-jsonl",
            str(bench_jsonl),
            "--output-dir",
            str(output_dir),
            "--concurrency",
            str(concurrency),
            "--max-turns",
            str(max_turns),
            "--temperature",
            "1.0",
            "--top-p",
            str(top_p),
            "--top-k",
            str(top_k),
            "--max-tokens",
            "8192",
            "--context-window",
            "65536",
            "--max-actions-per-call",
            "4",
            "--max-parallel-read-calls",
            str(max_parallel_read_calls),
            "--max-output-retries",
            "1",
            "--context-management",
            "dynamic",
            "--compaction-max-tokens",
            "48000",
            "--keep-messages",
            str(keep_messages),
            "--keep-recent-images",
            str(keep_recent_images),
            "--keep-recent-thinking",
            str(keep_recent_thinking),
            "--preserve-opening-images",
            "--compaction-tokenizer",
            str(tokenizer_dir),
            "--thinking",
            "--include-jaw-mm",
            "--save-trajectory",
            "--resume",
            "--request-timeout-s",
            "900",
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        log(
            f"[{env_name}] Sweep {sweep}/{max_sweeps}: {done_before}/{target} done, "
            f"concurrency={concurrency}, max_turns={max_turns}, log={log_path}"
        )
        t0 = time.monotonic()
        with log_path.open("ab") as fh:
            fh.write(f"\n=== SWEEP {sweep} started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode())
            fh.flush()
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
        dt = time.monotonic() - t0
        done_after = count_completed(output_dir)
        log(f"[{env_name}] Sweep {sweep} exited rc={rc} in {dt:.1f}s -> {done_after}/{target} completed")
        if done_after >= target:
            return done_after
        if done_after == done_before and sweep >= 2:
            log(f"[WARN] [{env_name}] No progress on sweep {sweep}; stopping retries.")
            return done_after
        time.sleep(5.0)
    return count_completed(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-tag", required=True, help="Output directory tag (e.g. qwen3.8_27b_base, stage1_step80)")
    parser.add_argument("--model-path", type=Path, required=True, help="HF model checkpoint directory")
    parser.add_argument("--served-name", default=None, help="SGLang served model name (defaults to --model-tag)")
    parser.add_argument("--sglang-port", type=int, default=30000)
    parser.add_argument("--use-mtp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--draft-model-path",
        default=os.environ.get("DRAFT_MODEL_PATH", DEFAULT_TOKENIZER_ENV),
        help="Optional draft model path for NEXTN MTP when checkpoint has mtp_num_hidden_layers=0",
    )
    parser.add_argument("--restart-sglang", action="store_true")
    parser.add_argument("--envs", nargs="+", default=list(DEFAULT_ENV_ORDER), choices=DEFAULT_ENV_ORDER)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(DEFAULT_TOKENIZER_ENV) if DEFAULT_TOKENIZER_ENV else None,
        help="HF tokenizer dir for exact compaction & summary token splitting (defaults to --model-path)",
    )
    parser.add_argument(
        "--sglang-python",
        type=Path,
        default=SGLANG_VENV_PY,
        help="Python executable with SGLang / transformers installed (defaults to $RPENT_SGLANG_PYTHON or sys.executable)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Directory containing simpool_<env>.yaml overrides (defaults to eval/configs)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional sampling seed forwarded to rollout.py")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-env episode limit (e.g. 2 for smoke)")
    parser.add_argument("--concurrency", type=int, default=None, help="Optional concurrency override")
    parser.add_argument(
        "--keep-messages",
        type=int,
        default=6,
        help="Dynamic compaction keep_messages forwarded to rollout.py (default: 6)",
    )
    parser.add_argument(
        "--keep-recent-images",
        type=int,
        default=2,
        help="Dynamic compaction keep_recent_images forwarded to rollout.py (default: 2)",
    )
    parser.add_argument(
        "--keep-recent-thinking",
        type=int,
        default=2,
        help="Dynamic compaction keep_recent_thinking forwarded to rollout.py (default: 2)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Sampling top_p forwarded to rollout.py (default: 0.95)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Sampling top_k forwarded to rollout.py (default: 20)",
    )
    parser.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=1,
        help="Max parallel readonly calls per turn forwarded to rollout.py (default: 1)",
    )
    parser.add_argument("--keep-simpool", action="store_true", help="Do not tear down last SimPool on exit")
    args = parser.parse_args()

    tokenizer_dir = args.tokenizer if args.tokenizer is not None else args.model_path
    draft_model_path = args.draft_model_path or str(tokenizer_dir)
    served_name = args.served_name or args.model_tag
    model_url = f"http://127.0.0.1:{args.sglang_port}/v1"
    run_root = args.output_root / args.model_tag
    run_root.mkdir(parents=True, exist_ok=True)

    log(f"=== Tier-1 Eval Start: model={args.model_tag} ({args.model_path}) envs={args.envs} limit={args.limit} ===")
    ensure_sglang(
        model_path=args.model_path,
        served_name=served_name,
        port=args.sglang_port,
        use_mtp=args.use_mtp,
        draft_model_path=draft_model_path,
        sglang_python=args.sglang_python,
        restart=args.restart_sglang,
    )

    for env_name in args.envs:
        out_dir = run_root / env_name
        target = args.limit if args.limit is not None else int(ENV_SPECS[env_name]["expected"])
        if count_completed(out_dir) >= target:
            log(f"[{env_name}] Already complete ({count_completed(out_dir)}/{target}); skipping SimPool startup.")
            continue

        teardown_simpool()
        pid_file, cfg_workers = start_simpool(env_name, config_dir=args.config_dir)
        try:
            done = run_rollout_env(
                env_name=env_name,
                model_url=model_url,
                model_name=served_name,
                output_dir=out_dir,
                tokenizer_dir=tokenizer_dir,
                sglang_python=args.sglang_python,
                concurrency_override=args.concurrency,
                worker_cap=cfg_workers,
                seed=args.seed,
                limit=args.limit,
                keep_messages=args.keep_messages,
                keep_recent_images=args.keep_recent_images,
                keep_recent_thinking=args.keep_recent_thinking,
                top_p=args.top_p,
                top_k=args.top_k,
                max_parallel_read_calls=args.max_parallel_read_calls,
            )
            log(f"[{env_name}] Finished: {done}/{target}")
            # Run per-env summary right after completion
            sum_cmd = [
                str(args.sglang_python),
                str(SCRIPTS_DIR / "summarize_eval.py"),
                "--runs",
                f"{args.model_tag}={run_root}",
                "--envs",
                env_name,
                "--tokenizer",
                str(tokenizer_dir),
                "--out-json",
                str(out_dir / "eval_summary.json"),
                "--out-md",
                str(out_dir / "eval_summary.md"),
            ]
            subprocess.run(sum_cmd, check=False)
        finally:
            if not args.keep_simpool:
                teardown_simpool(pid_file)

    # Full model summary across all requested envs
    log(f"=== Generating combined summary for {args.model_tag} ===")
    subprocess.run(
        [
            str(args.sglang_python),
            str(SCRIPTS_DIR / "summarize_eval.py"),
            "--runs",
            f"{args.model_tag}={run_root}",
            "--envs",
            *args.envs,
            "--tokenizer",
            str(tokenizer_dir),
            "--out-json",
            str(run_root / "tier1_summary.json"),
            "--out-md",
            str(run_root / "tier1_summary.md"),
        ],
        check=False,
    )
    log(f"=== Tier-1 Eval Complete: {args.model_tag} -> {run_root} ===")


if __name__ == "__main__":
    main()
