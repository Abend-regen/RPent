#!/usr/bin/env python3
"""Tier-1 5-environment evaluation orchestrator for OpenAI Codex models (no SGLang required).

Evaluates Codex-subscription models (e.g. ``gpt-6-astra``, ``gpt-6.3-astra``) across the
frozen 5-environment, 1,940-episode RPent Tier-1 benchmark suite:
    liberopro (980) -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)

Locked protocol defaults (aligned with RPent Tier-1 evaluation):
- ``--effort xhigh``
- ``--max-output-tokens 8192`` (single-turn output > 8192 fails episode as ``response_truncated``)
- Per-environment ``max_turns``: ``40`` (LIBERO-PRO, RoboTwin, RoboLab), ``50`` (RoboUniverse), ``60`` (RoboDojo)
- Strict 3-tier RPent tool protocol (``max_actions_per_call=4``, ``max_parallel_read_calls=8``, ``max_output_retries=1``)
- Codex native harness & default context compaction (``272k / ~258k`` for Astra)

Supports two deployment modes (hardware-agnostic):
1. Local GPU host mode (default): sequentially manages one SimPool at a time using
   ``--config-dir <dir>`` (containing your machine-adapted ``simpool_<env>.yaml`` files),
   cleanly tearing down workers/MPS/semaphores between environments.
2. Remote / SSH-tunneled SimPool mode (``--remote-sim-url http://127.0.0.1:<port>``):
   connects directly to an already-running or SSH-forwarded SimPool for one selected
   environment (ideal when running ``codex`` on a laptop while simulators run on a GPU server).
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
SERVE_HOST_PY = Path(os.environ.get("RPENT_SERVE_PYTHON", sys.executable))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("RPENT_EVAL_OUTPUT_ROOT", "./eval_runs"))

ENV_SPECS: dict[str, dict[str, Any]] = {
    "libero": {
        "benchmark": "libero_200.jsonl",
        "config": "simpool_liberopro.yaml",
        "sim_key": "libero",
        "port": 28561,
        "max_turns": 40,
        "expected": 200,
    },
    "liberopro": {
        "benchmark": "liberopro_780.jsonl",
        "config": "simpool_liberopro.yaml",
        "sim_key": "libero",
        "port": 28561,
        "max_turns": 40,
        "expected": 780,
    },
    "metaworld": {
        "benchmark": "metaworld_275.jsonl",
        "config": "simpool_metaworld.yaml",
        "sim_key": "metaworld",
        "port": 28565,
        "max_turns": 40,
        "expected": 275,
    },
    "maniskill": {
        "benchmark": "maniskill_220.jsonl",
        "config": "simpool_maniskill.yaml",
        "sim_key": "maniskill",
        "port": 28567,
        "max_turns": 40,
        "expected": 220,
    },
    "robopaint": {
        "benchmark": "robopaint_30.jsonl",
        "config": "simpool_robopaint.yaml",
        "sim_key": "robopaint",
        "port": 28566,
        "max_turns": 80,
        "expected": 30,
    },
    "robotwin": {
        "benchmark": "robotwin_250.jsonl",
        "config": "simpool_robotwin.yaml",
        "sim_key": "robotwin",
        "port": 28562,
        "max_turns": 40,
        "expected": 250,
    },
    "robolab": {
        "benchmark": "robolab_240.jsonl",
        "config": "simpool_robolab.yaml",
        "sim_key": "robolab",
        "port": 28564,
        "max_turns": 40,
        "expected": 240,
    },
    "robodojo": {
        "benchmark": "robodojo_270.jsonl",
        "config": "simpool_robodojo.yaml",
        "sim_key": "robodojo",
        "port": 28563,
        "max_turns": 60,
        "expected": 270,
    },
    "robouniverse": {
        "benchmark": "robouniverse_200.jsonl",
        "config": "simpool_robouniverse.yaml",
        "sim_key": "robouniverse",
        "port": 28568,
        "max_turns": 50,
        "expected": 200,
    },
}

DEFAULT_ENV_ORDER = (
    "libero",
    "liberopro",
    "metaworld",
    "maniskill",
    "robopaint",
    "robotwin",
    "robolab",
    "robodojo",
    "robouniverse",
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [tier1_codex] {msg}", flush=True)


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
    url: str,
    *,
    timeout_s: float = 1800.0,
    label: str = "SimPool",
    pid_file: Path | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        if pid_file is not None and pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                raise RuntimeError(f"{label} process exited prematurely before becoming ready!")
        ok, payload = http_get_json(url, timeout=5.0)
        if ok and isinstance(payload, dict) and payload.get("ok") is not False:
            log(f"READY ({label}): {url} -> workers={payload.get('workers_total')} idle={payload.get('workers_idle')}")
            return payload
        now = time.monotonic()
        if now - last_log >= 20.0:
            log(f"Waiting for {label} ({url})... status={str(payload)[:160]}")
            last_log = now
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for {label}: {url}")


def read_simpool_config_meta(cfg_path: Path, sim_key: str) -> tuple[int | None, int | None]:
    """Read ``port`` and ``workers`` from a SimPool YAML without requiring PyYAML."""
    lines = cfg_path.read_text(encoding="utf-8").splitlines()
    in_sim = False
    port: int | None = None
    workers: int | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(f"{sim_key}:"):
            in_sim = True
            continue
        if in_sim:
            if line and not line.startswith(" "):
                break
            if stripped.startswith("port:"):
                try:
                    port = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif stripped.startswith("workers:"):
                try:
                    workers = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
    return port, workers


def count_completed(output_dir: Path) -> int:
    ep_dir = output_dir / "episodes"
    if not ep_dir.is_dir():
        return 0
    return sum(1 for p in ep_dir.iterdir() if p.is_dir() and (p / "trajectory.json").is_file())


def teardown_simpool(pid_file: Path | None = None, *, stage_dir: Path = STAGE) -> None:
    """Cleanly stop locally managed serve.py, simulator workers, MPS daemons, and Isaac semaphores."""
    log("Tearing down local SimPool...")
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

    patterns = [
        f"{stage_dir}/repos/RPent/tools/rl/serve.py",
        str(REPO_ROOT / "tools" / "rl" / "serve.py"),
        "robots.rl.pool.worker",
        "robots.rl.pool.server",
        "curobo_server",
        "sam3_server",
    ]
    for sig in ("-TERM", "-KILL"):
        for pat in patterns:
            subprocess.run(["pkill", sig, "-f", pat], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2.0)

    for mps_pipe in Path("/tmp").glob("nvidia-mps-gpu*"):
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
    subprocess.run(["pkill", "-KILL", "-f", "nvidia-cuda-mps"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        "rm -f /dev/shm/sem.carbonite-* /dev/shm/carbonite-* /dev/shm/sem.carb-RStringInternals-* /dev/shm/carb-RStringInternals-* 2>/dev/null || true",
        shell=True,
        check=False,
    )


def start_simpool(
    env_name: str,
    *,
    config_dir: Path,
    serve_python: Path,
    stage_dir: Path = STAGE,
) -> tuple[Path, str, int | None]:
    spec = ENV_SPECS[env_name]
    cfg_path = config_dir / spec["config"]
    assert cfg_path.is_file(), f"Missing SimPool config: {cfg_path}"
    cfg_port, cfg_workers = read_simpool_config_meta(cfg_path, spec["sim_key"])
    port = cfg_port or int(spec["port"])
    sim_url = f"http://127.0.0.1:{port}"

    log_dir = stage_dir / "logs"
    pid_dir = stage_dir / "pids"
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_dir.mkdir(parents=True, exist_ok=True)
    serve_log = log_dir / f"serve_codex_{env_name}.log"
    pid_file = pid_dir / f"serve_codex_{env_name}.pid"

    staged_serve = stage_dir / "repos" / "RPent" / "tools" / "rl" / "serve.py"
    serve_script = staged_serve if staged_serve.is_file() else (REPO_ROOT / "tools" / "rl" / "serve.py")
    py_path_root = (stage_dir / "repos" / "RPent") if staged_serve.is_file() else REPO_ROOT

    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(py_path_root)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["MALLOC_ARENA_MAX"] = "2"

    cmd = [str(serve_python), "-u", str(serve_script), "--config", str(cfg_path)]
    with serve_log.open("wb") as fh:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(proc.pid))
    log(f"Started SimPool [{env_name}] PID={proc.pid} config={cfg_path} url={sim_url} workers={cfg_workers} log={serve_log}")
    wait_http_ok(f"{sim_url}/health", timeout_s=1800.0, label=f"SimPool({env_name})", pid_file=pid_file)
    return pid_file, sim_url, cfg_workers


def run_codex_env(
    *,
    env_name: str,
    model_name: str,
    effort: str,
    sim_url: str,
    output_dir: Path,
    codex_python: Path,
    codex_bin: str,
    concurrency: int,
    worker_cap: int | None,
    max_output_tokens: int,
    max_turns_override: int | None,
    max_rate_limit_pct: float,
    limit: int | None,
    max_sweeps: int = 4,
) -> int:
    spec = ENV_SPECS[env_name]
    bench_jsonl = BENCH_DIR / spec["benchmark"]
    assert bench_jsonl.is_file(), f"Missing benchmark file: {bench_jsonl}"
    target = limit if limit is not None else int(spec["expected"])
    max_turns = max_turns_override if max_turns_override is not None else int(spec["max_turns"])
    eff_conc = concurrency
    if worker_cap is not None and worker_cap > 0:
        eff_conc = min(eff_conc, worker_cap)
    if limit is not None:
        eff_conc = min(eff_conc, limit)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "codex_rollout.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    for sweep in range(1, max_sweeps + 1):
        done_before = count_completed(output_dir)
        if done_before >= target:
            log(f"[{env_name}] Already complete ({done_before}/{target}); skipping.")
            return done_before

        cmd = [
            str(codex_python),
            "-u",
            str(SCRIPTS_DIR / "codex_rollout.py"),
            "--model-name",
            model_name,
            "--effort",
            effort,
            "--codex-bin",
            codex_bin,
            "--sim-url",
            sim_url,
            "--tasks-jsonl",
            str(bench_jsonl),
            "--output-dir",
            str(output_dir),
            "--concurrency",
            str(eff_conc),
            "--max-turns",
            str(max_turns),
            "--max-output-tokens",
            str(max_output_tokens),
            "--max-actions-per-call",
            "4",
            "--max-parallel-read-calls",
            "8",
            "--max-output-retries",
            "1",
            "--include-jaw-mm",
            "--max-rate-limit-pct",
            str(max_rate_limit_pct),
            "--save-trajectory",
            "--resume",
        ]
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        log(
            f"[{env_name}] Sweep {sweep}/{max_sweeps}: {done_before}/{target} done, "
            f"model={model_name}, effort={effort}, concurrency={eff_conc}, "
            f"max_turns={max_turns}, max_output_tokens={max_output_tokens}, log={log_path}"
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", default="gpt-6.3-astra", help="Codex model slug (e.g. gpt-6-astra, gpt-6.3-astra)")
    p.add_argument("--model-tag", default=None, help="Output folder name under --output-root (default: <model-name>_<effort>)")
    p.add_argument("--effort", default="xhigh", choices=("low", "medium", "high", "xhigh", "max", "ultra"))
    p.add_argument("--max-output-tokens", type=int, default=8192, help="Per-turn output token truncation cap (default: 8192; 0 disables)")
    p.add_argument("--max-turns", type=int, default=None, help="Optional global max-turns override (default: env-specific 40/50/60)")
    p.add_argument("--envs", nargs="+", default=list(DEFAULT_ENV_ORDER), choices=DEFAULT_ENV_ORDER)
    p.add_argument("--concurrency", type=int, default=16, help="Concurrent episodes (auto-capped by local SimPool worker count)")
    p.add_argument("--max-rate-limit-pct", type=float, default=95.0, help="Pause launching new episodes if 7d subscription usage >= pct")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--config-dir", type=Path, default=CONFIG_DIR, help="Directory containing your machine-adapted simpool_<env>.yaml files")
    p.add_argument("--remote-sim-url", default=None, help="Skip local SimPool startup and connect directly to this SimPool URL (for 1 env over SSH tunnel)")
    p.add_argument("--codex-bin", default="codex", help="Path to codex CLI binary")
    p.add_argument("--codex-python", type=Path, default=Path(sys.executable), help="Python interpreter with httpx & pydantic for codex_rollout.py")
    p.add_argument("--serve-python", type=Path, default=SERVE_HOST_PY, help="Python interpreter for tools/rl/serve.py in local SimPool mode")
    p.add_argument("--limit", type=int, default=None, help="Optional per-env episode limit (e.g. 2 for smoke test)")
    p.add_argument("--max-sweeps", type=int, default=4)
    p.add_argument("--keep-simpool", action="store_true", help="Do not tear down the last locally launched SimPool on exit")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.remote_sim_url and len(args.envs) != 1:
        raise SystemExit("--remote-sim-url targets a single SimPool endpoint; specify exactly one environment with --envs <env>.")

    model_tag = args.model_tag or f"{args.model_name}_{args.effort}"
    run_root = args.output_root / model_tag
    run_root.mkdir(parents=True, exist_ok=True)
    log(
        f"=== Tier-1 Codex Eval Start: model={args.model_name} tag={model_tag} "
        f"effort={args.effort} max_output_tokens={args.max_output_tokens} envs={args.envs} limit={args.limit} ==="
    )

    for env_name in args.envs:
        out_dir = run_root / env_name
        target = args.limit if args.limit is not None else int(ENV_SPECS[env_name]["expected"])
        if count_completed(out_dir) >= target:
            log(f"[{env_name}] Already complete ({count_completed(out_dir)}/{target}); skipping.")
            continue

        pid_file: Path | None = None
        cfg_workers: int | None = None
        if args.remote_sim_url:
            sim_url = args.remote_sim_url.rstrip("/")
            health = wait_http_ok(f"{sim_url}/health", timeout_s=30.0, label=f"RemoteSimPool({env_name})")
            cfg_workers = int(health.get("workers_total") or 0) or None
        else:
            teardown_simpool()
            pid_file, sim_url, cfg_workers = start_simpool(
                env_name,
                config_dir=args.config_dir,
                serve_python=args.serve_python,
            )

        try:
            done = run_codex_env(
                env_name=env_name,
                model_name=args.model_name,
                effort=args.effort,
                sim_url=sim_url,
                output_dir=out_dir,
                codex_python=args.codex_python,
                codex_bin=args.codex_bin,
                concurrency=args.concurrency,
                worker_cap=cfg_workers,
                max_output_tokens=args.max_output_tokens,
                max_turns_override=args.max_turns,
                max_rate_limit_pct=args.max_rate_limit_pct,
                limit=args.limit,
                max_sweeps=args.max_sweeps,
            )
            log(f"[{env_name}] Finished: {done}/{target}")
            sum_cmd = [
                str(args.codex_python),
                str(SCRIPTS_DIR / "summarize_eval.py"),
                "--runs",
                f"{model_tag}={run_root}",
                "--envs",
                env_name,
                "--out-json",
                str(out_dir / "eval_summary.json"),
                "--out-md",
                str(out_dir / "eval_summary.md"),
            ]
            subprocess.run(sum_cmd, check=False)
        finally:
            if not args.remote_sim_url and (not args.keep_simpool or env_name != args.envs[-1]):
                teardown_simpool(pid_file)

    final_cmd = [
        str(args.codex_python),
        str(SCRIPTS_DIR / "summarize_eval.py"),
        "--runs",
        f"{model_tag}={run_root}",
        "--envs",
        *args.envs,
        "--out-json",
        str(run_root / "tier1_summary.json"),
        "--out-md",
        str(run_root / "tier1_summary.md"),
    ]
    subprocess.run(final_cmd, check=False)
    log(f"=== Tier-1 Codex Eval Complete: {run_root / 'tier1_summary.md'} ===")


if __name__ == "__main__":
    main()
