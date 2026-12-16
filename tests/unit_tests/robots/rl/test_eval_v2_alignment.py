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

"""Unit tests verifying v2 unified alignment across sim rollout, real Franka, and eval/."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_default_max_turns_matches_online_rl() -> None:
    from robots.rl.envs.registry import DEFAULT_MAX_TURNS, default_max_turns

    expected = {
        "robopaint": 80,
        "robodojo": 60,
        "robouniverse": 50,
        "real_dual_franka": 50,
        "libero": 40,
        "robotwin": 40,
        "robolab": 40,
        "maniskill": 40,
        "metaworld": 40,
        "real_franka": 40,
        "real_arx": 40,
        "real_dual_arx": 60,
    }
    for env_name, turns in expected.items():
        assert DEFAULT_MAX_TURNS[env_name] == turns
        assert default_max_turns(env_name) == turns


def test_rollout_cli_defaults_and_seed_passthrough(tmp_path: Path) -> None:
    from robots.rl.sft.rollout import _build_parser, run_episode

    parser = _build_parser()
    args = parser.parse_args(
        [
            "--sim-url",
            "http://127.0.0.1:28561",
            "--tasks-jsonl",
            str(tmp_path / "tasks.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.keep_messages == 6
    assert args.keep_recent_images == 2
    assert args.keep_recent_thinking == 2
    assert args.preserve_opening_images is True
    assert args.temperature == pytest.approx(1.0)
    assert args.top_p == pytest.approx(0.95)
    assert args.top_k == 20
    assert args.seed is None
    assert args.max_tokens == 8192
    assert args.context_window == 65536
    assert args.context_management == "dynamic"
    assert args.max_actions_per_call == 4
    assert args.max_parallel_read_calls == 1
    assert args.max_output_retries == 1
    assert args.thinking is True
    assert args.include_jaw_mm is True

    args_seeded = parser.parse_args(
        [
            "--sim-url",
            "http://127.0.0.1:28561",
            "--tasks-jsonl",
            str(tmp_path / "tasks.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            "--seed",
            "12345",
        ]
    )
    assert args_seeded.seed == 12345

    # Verify seed forwarding (both None and explicit int) & trajectory rollout_config
    async def _run_with_seed(seed_val: int | None, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        seen_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/sessions/open"):
                return httpx.Response(
                    200,
                    json={
                        "session_id": "s1",
                        "environment": "libero",
                        "system_prompt": "sys",
                        "user_message": "usr",
                        "initial_observation": "{}",
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "view_env",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            }
                        ],
                        "done": False,
                        "success": False,
                        "truncated": False,
                        "images": [],
                    },
                )
            if url.endswith("/chat/completions"):
                body = json.loads(request.content.decode("utf-8"))
                seen_payloads.append(body)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "reasoning_content": "plan",
                                    "tool_calls": [
                                        {
                                            "id": "c0",
                                            "type": "function",
                                            "function": {"name": "view_env", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "prompt_tokens_details": {"cached_tokens": 50},
                        },
                    },
                )
            if url.endswith("/execute"):
                return httpx.Response(
                    200,
                    json={
                        "text": '{"ok":true}',
                        "images": [],
                        "done": True,
                        "success": True,
                        "truncated": False,
                    },
                )
            if "/execute_batch" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "text": '{"ok":true}',
                                "images": [],
                                "done": True,
                                "success": True,
                                "truncated": False,
                            }
                        ]
                    },
                )
            if "/close" in url:
                return httpx.Response(200, json={"ok": True})
            raise AssertionError(f"Unexpected URL: {url}")

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await run_episode(
                model_url="http://mock-llm/v1",
                model_name="Qwen3.8-27B",
                sim_url="http://mock-sim",
                task={"environment": "libero"},
                seed=seed_val,
                provider="sglang",
                output_dir=out_dir,
                save_trajectory=True,
                client=client,
            )
        traj = json.loads((out_dir / "trajectory.json").read_text(encoding="utf-8"))
        return seen_payloads[0], traj

    p_none, t_none = asyncio.run(_run_with_seed(None, tmp_path / "ep_none"))
    assert "seed" not in p_none
    assert p_none["temperature"] == pytest.approx(1.0)
    assert p_none["top_p"] == pytest.approx(0.95)
    assert p_none["top_k"] == 20
    assert p_none["parallel_tool_calls"] is False
    assert t_none["rollout_config"]["seed"] is None

    p_seed, t_seed = asyncio.run(_run_with_seed(777, tmp_path / "ep_seed"))
    assert p_seed["seed"] == 777
    assert t_seed["rollout_config"]["seed"] == 777


def test_real_franka_configs_and_cli_defaults() -> None:
    from robots.rl.envs.real_franka_rpc import convert_rig_yaml_to_rl_config

    single_cfg = yaml.safe_load(
        (REPO_ROOT / "robots/rl/configs/real_franka_single.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    dual_cfg = yaml.safe_load(
        (REPO_ROOT / "robots/rl/configs/real_franka_dual.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    for cfg, expected_turns in ((single_cfg, 40), (dual_cfg, 50)):
        inf = cfg["inference"]
        assert inf["temperature"] == pytest.approx(1.0)
        assert inf["top_p"] == pytest.approx(0.95)
        assert inf["top_k"] == 20
        assert inf["seed"] is None
        assert inf["max_tokens"] == 8192
        assert inf["max_turns"] == expected_turns

    rig = {
        "robot": {
            "arms": {
                "left": {"ip": "127.0.0.1", "gripper": {"type": "robotiq"}},
                "right": {"ip": "127.0.0.1", "gripper": {"type": "robotiq"}},
            }
        },
        "cameras": {},
        "perception": {},
    }
    dual_from_rig = convert_rig_yaml_to_rl_config(rig, mode_override="dual")
    assert dual_from_rig["inference"]["max_turns"] == 50
    assert dual_from_rig["inference"]["max_parallel_read_calls"] == 1
    assert dual_from_rig["inference"]["keep_messages"] == 6
    assert dual_from_rig["inference"]["keep_recent_images"] == 2
    assert dual_from_rig["inference"]["keep_recent_thinking"] == 2
    assert dual_from_rig["inference"]["temperature"] == pytest.approx(1.0)
    assert dual_from_rig["inference"]["top_p"] == pytest.approx(0.95)
    assert dual_from_rig["inference"]["top_k"] == 20
    assert dual_from_rig["inference"]["seed"] is None

    single_from_rig = convert_rig_yaml_to_rl_config(rig, mode_override="single")
    assert single_from_rig["inference"]["max_turns"] == 40
    assert single_from_rig["inference"]["max_parallel_read_calls"] == 1
    assert single_from_rig["inference"]["keep_messages"] == 6
    assert single_from_rig["inference"]["keep_recent_images"] == 2
    assert single_from_rig["inference"]["keep_recent_thinking"] == 2
    assert single_from_rig["inference"]["temperature"] == pytest.approx(1.0)
    assert single_from_rig["inference"]["top_p"] == pytest.approx(0.95)
    assert single_from_rig["inference"]["top_k"] == 20

    rrf = _load_module(REPO_ROOT / "tools/rl/run_real_franka.py", "run_real_franka_mod")
    ns = rrf._parse_args(
        [
            "--config",
            "dummy.yaml",
            "--task",
            "test",
            "--top-p",
            "0.92",
            "--top-k",
            "15",
            "--seed",
            "42",
        ]
    )
    assert ns.top_p == pytest.approx(0.92)
    assert ns.top_k == 15
    assert ns.seed == 42


def test_real_franka_episode_alignment_length_compaction_and_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rrf = _load_module(REPO_ROOT / "tools/rl/run_real_franka.py", "run_real_franka_ep")

    def _base_cfg(mode: str = "single") -> dict[str, Any]:
        if mode == "dual":
            cams = {
                "overview": {"raw_key": "base_0_rgb"},
                "left_wrist": {"raw_key": "left_wrist_0_rgb"},
                "right_wrist": {"raw_key": "right_wrist_0_rgb"},
            }
        else:
            cams = {
                "third_person": {"raw_key": "third_person"},
                "wrist": {"raw_key": "wrist_1"},
            }
        cfg: dict[str, Any] = {
            "mode": mode,
            "hardware": {"backend": "rpc"},
            "cameras": cams,
            "safety": {"confirm_before_move": False},
            "inference": {
                "model_url": "http://127.0.0.1:30122/v1",
                "model_name": "Qwen3.8-27B-V2-Stage1-Step80",
            },
        }
        if mode == "dual":
            cfg["t_right_from_left"] = {"xyz": [0.0, 0.575, 0.0], "quat_xyzw": [0, 0, 0, 1]}
        return cfg

    # 1) finish_reason == "length" terminates immediately as response_truncated (no retry)
    #    and defaults match T=1.0, top_p=0.95, top_k=20, seed=None, max_turns=50 (dual)
    calls_seen: list[dict[str, Any]] = []

    def fake_call_vlm_length(client, **kwargs):
        calls_seen.append(kwargs)
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "long thought cut off",
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 8192,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_length)
    out_dir_1 = tmp_path / "ep_len"
    outcome = rrf.run_real_episode(
        _base_cfg("dual"),
        task="dual arm test",
        dry_run=True,
        confirm_override=False,
        output_dir=out_dir_1,
    )
    assert len(calls_seen) == 1  # Zero retry on finish_reason == "length"
    assert calls_seen[0]["temperature"] == pytest.approx(1.0)
    assert calls_seen[0]["top_p"] == pytest.approx(0.95)
    assert calls_seen[0]["top_k"] == 20
    assert calls_seen[0]["seed"] is None
    assert outcome["stop_reason"] == "response_truncated"
    assert outcome["turns"] == 1
    assert outcome["usage"] == {
        "prompt_tokens": 1200,
        "completion_tokens": 8192,
        "cached_tokens": 800,
    }
    assert outcome["compaction_count"] == 0
    rc = outcome["rollout_config"]
    assert rc["max_turns"] == 50
    assert rc["max_tokens"] == 8192
    assert rc["sampling"] == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": None,
    }
    assert rc["compaction"] == {
        "strategy": "dynamic",
        "max_messages": None,
        "context_window": 65536,
        "max_tokens": 48000,
        "keep_messages": 6,
        "keep_recent_images": 2,
        "keep_recent_thinking": 2,
        "preserve_opening_images": True,
    }
    saved = json.loads((out_dir_1 / "outcome.json").read_text(encoding="utf-8"))
    assert saved["usage"] == outcome["usage"]
    assert saved["rollout_config"] == rc

    # 2) missing </think> classified as tool_syntax_malformed (not plain_text_early_exit)
    #    with max_output_retries=1 retrying once, then stopping cleanly.
    think_calls = 0

    def fake_call_vlm_missing_think(client, **kwargs):
        nonlocal think_calls
        think_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>unclosed thinking without tool call",
                        "reasoning_content": None,
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_missing_think)
    outcome_mt = rrf.run_real_episode(
        _base_cfg("single"),
        task="missing think test",
        dry_run=True,
        confirm_override=False,
    )
    assert think_calls == 2  # 1 retry allowed (max_output_retries=1)
    assert outcome_mt["stop_reason"] == "tool_syntax_malformed"
    assert outcome_mt["rollout_config"]["max_turns"] == 40

    # 2b) Clean plain-text completion reply stops immediately as planner_completed
    #     with ZERO OOD plain_text_early_exit retry (aligned with harness-v2-rl RL & rollout.py).
    plain_calls = 0

    def fake_call_vlm_plain_done(client, **kwargs):
        nonlocal plain_calls
        plain_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>The cube is resting stably on the plate.</think>Task completed.",
                        "reasoning_content": None,
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 520, "completion_tokens": 18},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_plain_done)
    outcome_pt = rrf.run_real_episode(
        _base_cfg("single"),
        task="plain text completion test",
        dry_run=True,
        confirm_override=False,
    )
    assert plain_calls == 1
    assert outcome_pt["turns"] == 1
    assert outcome_pt["stop_reason"] == "planner_completed"

    # 3) Usage-driven Stage 1 dynamic compaction + Stage 2 overflow guard
    turn_counter = 0

    def fake_call_vlm_compaction(client, **kwargs):
        nonlocal turn_counter
        turn_counter += 1
        # First 6 turns run view_env so history exceeds 10/4/4 retention window, with usage
        # reporting 49,000 prompt_tokens on turn 6 to trigger usage-driven proactive compaction.
        if turn_counter <= 6:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "inspecting scene " * 20,
                            "tool_calls": [
                                {
                                    "id": f"c_{turn_counter}",
                                    "type": "function",
                                    "function": {"name": "view_env", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 49000 if turn_counter == 6 else 1000,
                    "completion_tokens": 200,
                },
            }
        # Turn 7 stops via finish_reason=length after compaction has fired.
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "done",
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 100},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_compaction)
    outcome_cmp = rrf.run_real_episode(
        _base_cfg("single"),
        task="compaction test",
        dry_run=True,
        confirm_override=False,
        max_turns_override=8,
    )
    assert outcome_cmp["compaction_count"] >= 1
    assert outcome_cmp["usage"]["prompt_tokens"] == 1000 * 5 + 49000 + 5000

    # 4) Stage 2 overflow guard: context_window - prompt_tokens < max_tokens forces compaction,
    #    and terminates as context_length_exceeded if still over budget.
    overflow_calls = 0

    def fake_call_vlm_overflow(client, **kwargs):
        nonlocal overflow_calls
        overflow_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "thought",
                        "tool_calls": [
                            {
                                "id": f"ov_{overflow_calls}",
                                "type": "function",
                                "function": {"name": "view_env", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 60000, "completion_tokens": 500},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_overflow)
    cfg_ov = _base_cfg("single")
    cfg_ov["inference"]["context_window"] = 65536
    cfg_ov["inference"]["max_tokens"] = 8192
    cfg_ov["inference"]["compaction_max_tokens"] = 65000  # Skip Stage 1, isolate Stage 2
    outcome_ov = rrf.run_real_episode(
        cfg_ov,
        task="overflow guard test",
        dry_run=True,
        confirm_override=False,
        max_turns_override=4,
    )
    assert outcome_ov["stop_reason"] == "context_length_exceeded"
    assert overflow_calls == 1


def test_eval_suite_v2_alignment_and_configs() -> None:
    run_eval_mod = _load_module(
        REPO_ROOT / "eval/scripts/run_tier1_eval.py", "run_tier1_eval_mod"
    )
    specs = run_eval_mod.ENV_SPECS
    assert specs["liberopro"]["max_turns"] == 40
    assert specs["robotwin"]["max_turns"] == 40
    assert specs["robolab"]["max_turns"] == 40
    assert specs["robodojo"]["max_turns"] == 60
    assert specs["robouniverse"]["max_turns"] == 50
    assert specs["robolab"]["concurrency"] == 30

    robolab_cfg = yaml.safe_load(
        (REPO_ROOT / "eval/configs/simpool_robolab.yaml").read_text(encoding="utf-8")
    )
    assert robolab_cfg["simulators"]["robolab"]["workers"] == 30
    assert (
        str(robolab_cfg["simulators"]["robolab"]["env"]["RPENT_EXECUTE_RPC_TIMEOUT_S"])
        == "600"
    )

    sgl_script = (REPO_ROOT / "eval/scripts/start_sglang_tp4.sh").read_text(
        encoding="utf-8"
    )
    assert "--disable-fast-image-processor" not in sgl_script
    assert "--attention-backend" in sgl_script
    assert "--mm-attention-backend" in sgl_script

    real_eval_sh = (REPO_ROOT / "tools/rl/real_franka/run_eval.sh").read_text(
        encoding="utf-8"
    )
    assert "MAX_TURNS=40" not in real_eval_sh
    assert "--top-p)" in real_eval_sh
    assert "--top-k)" in real_eval_sh
    assert "--seed)" in real_eval_sh

    real_sgl_sh = (REPO_ROOT / "tools/rl/real_franka/launch_sglang_tp4.sh").read_text(
        encoding="utf-8"
    )
    assert "--dtype bfloat16" in real_sgl_sh
    assert "--enable-cache-report" in real_sgl_sh
    assert "--mamba-full-memory-ratio" in real_sgl_sh
    assert "--mamba-radix-cache-strategy" in real_sgl_sh
    assert "--mamba-scheduler-strategy" in real_sgl_sh
    assert "--cuda-graph-max-bs-decode" in real_sgl_sh
    assert "--disable-fast-image-processor" not in real_sgl_sh

    # Compaction defaults unified to 6/2/2 + single-tool across CompactionConfig, real_franka YAMLs, and run_tier1_eval.py
    import inspect
    from robots.rl.protocol.conversation import CompactionConfig

    default_cmp = CompactionConfig()
    assert (
        default_cmp.keep_messages,
        default_cmp.keep_recent_images,
        default_cmp.keep_recent_thinking,
    ) == (6, 2, 2)

    for yaml_name in (
        "real_franka_single.example.yaml",
        "real_franka_dual.example.yaml",
    ):
        inf_cfg = yaml.safe_load(
            (REPO_ROOT / "robots/rl/configs" / yaml_name).read_text(encoding="utf-8")
        )["inference"]
        assert inf_cfg["keep_messages"] == 6
        assert inf_cfg["keep_recent_images"] == 2
        assert inf_cfg["keep_recent_thinking"] == 2
        assert inf_cfg["max_parallel_read_calls"] == 1
        assert inf_cfg["preserve_opening_images"] is True

    sig = inspect.signature(run_eval_mod.run_rollout_env)
    assert sig.parameters["keep_messages"].default == 6
    assert sig.parameters["keep_recent_images"].default == 2
    assert sig.parameters["keep_recent_thinking"].default == 2
    assert sig.parameters["top_p"].default == pytest.approx(0.95)
    assert sig.parameters["top_k"].default == 20
    assert sig.parameters["max_parallel_read_calls"].default == 1

    # Single-tool EpisodeConversation must NOT pre-intercept known_mask_ids at protocol level
    # (matching old harness-v2-rl where back_project errors return normally inside <tool_response>).
    from robots.rl.protocol.conversation import EpisodeConversation

    conv_single = EpisodeConversation(
        system_prompt="sys",
        user_message="usr",
        initial_observation_text='{"step": 0, "images": [{"camera": "third_person"}]}',
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "back_project",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "mask_id": {"type": "string"},
                            "camera": {"type": "string"},
                            "step": {"type": "integer"},
                        },
                    },
                },
            }
        ],
        environment="real_franka",
        max_parallel_read_calls=1,
        enforce_seen_views=False,
    )
    conv_single.known_mask_ids["m_0_third_person_1"] = (0, "third_person")
    err_k, err_m, parsed_b, retry_b = conv_single.validate_or_retry_batch(
        [
            {
                "id": "call_0_0",
                "name": "back_project",
                "arguments": '{"mask_id": "m_stale_or_wrong", "camera": "wrist", "step": 0}',
            }
        ]
    )
    assert err_k is None and err_m is None and parsed_b is not None and not retry_b
    assert conv_single.output_retries == 0
    tier1_src = (REPO_ROOT / "eval/scripts/run_tier1_eval.py").read_text(encoding="utf-8")
    assert '"--keep-messages"' in tier1_src
    assert '"--keep-recent-images"' in tier1_src
    assert '"--keep-recent-thinking"' in tier1_src

    # Verify committed Tier-1 benchmark JSONLs match manifest.json SHA-256 digests and counts
    import hashlib

    bench_dir = REPO_ROOT / "eval/benchmarks/tier1"
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_episodes"] == 1940
    total_lines = 0
    for env_key, info in manifest["benchmarks"].items():
        p = bench_dir / info["file"]
        assert p.is_file(), f"Missing Tier-1 benchmark file for {env_key}: {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]
        n_lines = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        assert n_lines == info["count"]
        total_lines += n_lines
    assert total_lines == 1940
