# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate an operator-owned ARX5 station or inspect its calibration offline."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.toolkit import RLToolkit
from rpent.utils.logging import get_logger, init_output_dir
from tools.rl.run_real_franka import _build_sam3_client, run_toolkit_episode

logger = get_logger("real_arx")


def _confirm(command: str) -> bool:
    answer = input(
        f"[CONFIRM ARX5] {command} (SDK base metres) | "
        "Press [Enter] to execute, [n] to stop: "
    )
    return answer.strip().lower() in {"", "y", "yes"}


def main(argv: list[str] | None = None) -> None:
    """Check a calibration, record one observation, or run a local V2 episode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=("right", "left", "dual"), default="right")
    parser.add_argument(
        "--task", default="Pick up the red cube and place it onto the white plate."
    )
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration without connecting to any service.",
    )
    mode.add_argument(
        "--observe-only",
        action="store_true",
        help="Capture once or stop before the first model action (default).",
    )
    mode.add_argument(
        "--confirm", action="store_true", help="Ask before each physical command."
    )
    mode.add_argument(
        "--no-confirm", action="store_true", help="Allow autonomous physical commands."
    )
    parser.add_argument(
        "--model",
        default="v2-s80",
        help="Preset model tag ('v2-s80', 'rua-r1', 'base', or custom served model name).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Explicit served model name override (overrides --model preset mapping).",
    )
    parser.add_argument(
        "--model-url",
        help="Local OpenAI-compatible /v1 endpoint. Omit for a single RGB-D observation.",
    )
    parser.add_argument("--sam3-endpoint", default="http://127.0.0.1:44879")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument(
        "--max-response-tokens",
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=None,
    )
    parser.add_argument("--max-parallel-read-calls", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    motion = args.confirm or args.no_confirm
    if motion and not args.model_url:
        parser.error("Motion requires an explicit local --model-url")
    for url in (args.model_url, args.sam3_endpoint):
        if url and (
            urlsplit(url).scheme != "http" or urlsplit(url).hostname != "127.0.0.1"
        ):
            parser.error("Expected a local http://127.0.0.1 endpoint")
    with closing(
        ArxStation(args.config, args.arm, args.task, allow_motion=motion)
    ) as station:
        if args.check:
            init_output_dir(args.config.parent, file_log=False)
            logger.info(
                "ARX5 %s offline calibration %s",
                args.arm,
                json.dumps(station.calibration),
            )
            return
        output = args.output_dir or Path(
            os.environ.get("RPENT_RUNS_DIR", "runs/real_arx")
        ) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True, exist_ok=False)
        init_output_dir(output, file_log=True)
        (output / "station_check.json").write_text(
            json.dumps(station.calibration, indent=2)
        )
        sam3 = _build_sam3_client(args.sam3_endpoint) if args.model_url else None
        toolkit = RLToolkit(
            environment="real_dual_arx" if args.arm == "dual" else "real_arx",
            runtime_kwargs={
                "env": station,
                "sam3_client": sam3,
                "confirm_move_fn": _confirm if args.confirm else None,
            },
            output_dir=output,
            record_artifacts=True,
            include_jaw_mm=False,
        )
        if not args.model_url:
            with closing(toolkit):
                observation = toolkit.initial_observation()
                (output / "observation.json").write_text(
                    json.dumps(observation.data, indent=2)
                )
                logger.info("Recorded ARX5 observation at %s", output)
            return
        if args.model_name:
            served_model_name = args.model_name
        elif args.model == "base":
            served_model_name = "Qwen3.8-27B-Base"
        elif args.model in {"v2-s80", "v2"}:
            served_model_name = "Qwen3.8-27B-V2-Stage1-Step80"
        else:
            served_model_name = args.model
        inf_cfg: dict[str, object] = {
            "model_name": served_model_name,
            "model_url": args.model_url,
        }
        if args.max_tokens is not None:
            inf_cfg["max_tokens"] = int(args.max_tokens)
        if args.max_parallel_read_calls is not None:
            inf_cfg["max_parallel_read_calls"] = int(args.max_parallel_read_calls)
        if args.temperature is not None:
            inf_cfg["temperature"] = float(args.temperature)
        if args.top_p is not None:
            inf_cfg["top_p"] = float(args.top_p)
        if args.top_k is not None:
            inf_cfg["top_k"] = int(args.top_k)
        if args.seed is not None:
            inf_cfg["seed"] = int(args.seed)
        run_toolkit_episode(
            toolkit,
            inf_cfg,
            task=args.task,
            observe_only=not motion,
            max_turns_override=args.max_turns,
            close_env=False,
            output_dir=output,
        )


if __name__ == "__main__":
    main()
