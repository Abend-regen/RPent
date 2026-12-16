from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
CODEX_ROLLOUT_PATH = REPO_ROOT / "eval" / "scripts" / "codex_rollout.py"
CODEX_TIER1_PATH = REPO_ROOT / "eval" / "scripts" / "run_tier1_codex_eval.py"
SUMMARIZE_EVAL_PATH = REPO_ROOT / "eval" / "scripts" / "summarize_eval.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cr = _load_module(CODEX_ROLLOUT_PATH, "codex_rollout_test_mod")
ct1 = _load_module(CODEX_TIER1_PATH, "run_tier1_codex_eval_test_mod")
se = _load_module(SUMMARIZE_EVAL_PATH, "summarize_eval_test_mod")

from robots.rl.envs.registry import default_max_turns
from robots.rl.protocol.conversation import EpisodeConversation


def _sample_rpent_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "view_env",
                "description": "Capture camera views.",
                "parameters": {
                    "type": "object",
                    "properties": {"camera": {"type": "string", "enum": ["agentview", "eye_in_hand", "all"]}},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "segment",
                "description": "Segment object.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "camera": {"type": "string", "enum": ["agentview", "eye_in_hand"]},
                        "step": {"type": "integer"},
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "back_project",
                "description": "Back-project 2D mask or pixel to 3D.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mask_id": {"type": "string"},
                        "camera": {"type": "string", "enum": ["agentview", "eye_in_hand"]},
                        "step": {"type": "integer"},
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_actions",
                "description": "Execute robot action items.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "object"}},
                        "observe": {"type": "string", "enum": ["agentview", "eye_in_hand", "all", "none"]},
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def _make_conv() -> EpisodeConversation:
    obs = json.dumps({"step": 0, "images": [{"camera": "agentview"}]})
    return EpisodeConversation(
        system_prompt="You are a robot.",
        user_message="Pick up the mug.",
        initial_observation_text=obs,
        tools=_sample_rpent_tools(),
        environment="libero",
        compaction=None,
        max_output_retries=1,
        max_parallel_read_calls=8,
        initial_images=[b"\x89PNG\r\n\x1a\nfake"],
        initial_image_cameras=("agentview",),
    )


def test_openai_tools_to_dynamic_tools_and_cmd():
    dyn = cr.openai_tools_to_dynamic_tools(_sample_rpent_tools())
    assert [t["name"] for t in dyn] == ["view_env", "segment", "back_project", "execute_actions"]
    assert all(t["type"] == "function" and isinstance(t["inputSchema"], dict) for t in dyn)

    cmd_default = cr.build_codex_app_server_cmd()
    assert cmd_default[:3] == ["codex", "app-server", "--stdio"]
    assert "--disable" in cmd_default and "shell_tool" in cmd_default
    assert "--enable" in cmd_default and "skip_host_skill_discovery" in cmd_default
    assert not any("model_auto_compact_token_limit" in c for c in cmd_default)

    cmd_override = cr.build_codex_app_server_cmd(auto_compact_token_limit=64000, context_window=128000)
    assert "model_auto_compact_token_limit=64000" in cmd_override
    assert "model_context_window=128000" in cmd_override


def test_step_tool_guard_3tier_and_seen_views_33a11aa():
    conv_default = _make_conv()
    assert conv_default._seen_views_active is False
    conv = _make_conv()
    conv._seen_views_active = True
    conv.max_episode_output_retries = 1
    conv._reset_retries_on_valid = False
    guard = cr.StepToolGuard(conv=conv, max_parallel_read_calls=8, max_output_retries=1)

    # 1) Latest text-only segment on unseen camera (eye_in_hand) is ALLOWED (33a11aa relaxation)
    ek, em, args, retry = guard.validate_call(
        call_id="c1",
        tool_name="segment",
        raw_arguments={"prompt": "mug", "camera": "eye_in_hand"},
    )
    assert ek is None and args == {"prompt": "mug", "camera": "eye_in_hand"}

    # 2) Parallel second segment in same step epoch is ALLOWED
    ek2, _, args2, _ = guard.validate_call(
        call_id="c2",
        tool_name="segment",
        raw_arguments={"prompt": "plate", "camera": "agentview"},
    )
    assert ek2 is None and args2 == {"prompt": "plate", "camera": "agentview"}

    # 3) Chaining execute_actions in the SAME step epoch after segment is REJECTED (1st retry allowed)
    ek3, em3, args3, retry3 = guard.validate_call(
        call_id="c3",
        tool_name="execute_actions",
        raw_arguments={"items": [{"type": "set_gripper", "opening": 1.0}]},
    )
    assert ek3 == "tool_parallel_violation" and args3 is None and retry3 is True

    # 4) After epoch advances (next LLM turn), execute_actions alone is ALLOWED
    guard.advance_epoch()
    ek4, _, args4, _ = guard.validate_call(
        call_id="c4",
        tool_name="execute_actions",
        raw_arguments={"items": [{"type": "set_gripper", "opening": 1.0}]},
    )
    assert ek4 is None and args4 is not None

    # 5) Second execute_actions in same step epoch is REJECTED and exhausts max_output_retries=1
    ek5, _, args5, retry5 = guard.validate_call(
        call_id="c5",
        tool_name="execute_actions",
        raw_arguments={"items": [{"type": "set_gripper", "opening": 0.0}]},
    )
    assert ek5 == "tool_parallel_violation" and args5 is None and retry5 is False

    # 6) Point-prompted segment on unseen camera (eye_in_hand) is still strictly REJECTED
    guard.advance_epoch()
    ek6, _, _, _ = guard.validate_call(
        call_id="c6",
        tool_name="segment",
        raw_arguments={"point": [100, 100], "camera": "eye_in_hand"},
    )
    assert ek6 == "tool_unseen_view"


def test_run_codex_episode_mock_end_to_end_and_summarize_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Create a tiny fake codex app-server script that runs 2 tool turns (segment -> execute_actions)
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys

trace_root = os.environ.get("CODEX_ROLLOUT_TRACE_ROOT")
if trace_root:
    pathlib.Path(trace_root).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(trace_root) / "trace_seen.txt").write_text("ok", encoding="utf-8")

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"userAgent": "fake"}}), flush=True)
    elif m == "thread/start":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_1"}}}), flush=True)
    elif m == "turn/start":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"turn": {"id": "turn_1"}}}), flush=True)
        # Emit a non-robot tool warning item to verify escape diagnostics
        print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"item": {"type": "commandExecution", "status": "declined", "command": "ls"}}}), flush=True)
        # Emit reasoning delta + Turn 1 segment call
        print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/summaryTextDelta", "params": {"delta": "Find mug"}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": 100, "method": "item/tool/call", "params": {"threadId": "thr_1", "turnId": "turn_1", "callId": "exec-1", "tool": "segment", "arguments": {"prompt": "mug", "camera": "agentview"}}}), flush=True)
    elif rid == 100:
        # Turn 1 token usage (within 8192 limit)
        print(json.dumps({"jsonrpc": "2.0", "method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 7200, "inputTokens": 6000, "cachedInputTokens": 0, "outputTokens": 1200, "reasoningOutputTokens": 900}, "last": {"inputTokens": 6000, "cachedInputTokens": 0, "outputTokens": 1200, "reasoningOutputTokens": 900}}}}), flush=True)
        # Turn 2 execute_actions call
        print(json.dumps({"jsonrpc": "2.0", "id": 101, "method": "item/tool/call", "params": {"threadId": "thr_1", "turnId": "turn_1", "callId": "exec-2", "tool": "execute_actions", "arguments": {"items": [{"type": "set_gripper", "opening": 0.0}], "observe": "agentview"}}}), flush=True)
    elif rid == 101:
        print(json.dumps({"jsonrpc": "2.0", "method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 14700, "inputTokens": 12500, "cachedInputTokens": 5900, "outputTokens": 2200, "reasoningOutputTokens": 1400}, "last": {"inputTokens": 6500, "cachedInputTokens": 5900, "outputTokens": 1000, "reasoningOutputTokens": 500}}}}), flush=True)
    elif m == "turn/interrupt":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"turn": {"id": "turn_1", "status": "interrupted"}}}), flush=True)
""",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    class _FakeSimPoolClient:
        def __init__(self, _http_client: Any) -> None:
            self.closed = False

        async def open_session(self, *args: Any, **kwargs: Any):
            opened = {
                "session_id": "sid_1",
                "environment": "libero",
                "system_prompt": "You are a robot.",
                "user_message": "Pick up the mug.",
                "initial_observation": json.dumps({"step": 0, "images": [{"camera": "agentview"}]}),
                "tools": _sample_rpent_tools(),
                "image_cameras": ["agentview"],
                "done": False,
                "success": False,
                "truncated": False,
                "init_state_id": 40,
            }
            return opened, [b"\x89PNG\r\n\x1a\ninit"]

        async def execute_batch(self, sim_url: str, sid: str, calls: list[tuple[str, dict[str, Any]]]):
            name, _args = calls[0]
            if name == "segment":
                return [
                    (
                        {
                            "text": json.dumps({"mask_id": "m1", "step": 0, "camera": "agentview", "found": True}),
                            "success": False,
                            "truncated": False,
                            "done": False,
                        },
                        [],
                    )
                ]
            return [
                (
                    {
                        "text": json.dumps({"step": 1, "observation": {"step": 1, "images": [{"camera": "agentview"}]}}),
                        "success": True,
                        "truncated": False,
                        "done": True,
                    },
                    [b"\x89PNG\r\n\x1a\nstep1"],
                )
            ]

        async def close_session(self, sim_url: str, sid: str) -> None:
            self.closed = True

    monkeypatch.setattr(cr, "SimPoolClient", _FakeSimPoolClient)
    monkeypatch.setattr(cr, "build_codex_app_server_cmd", lambda **kwargs: [sys.executable, str(fake_codex)])

    ep_dir = tmp_path / "run" / "liberopro" / "episodes" / "libero_spatial_lan-0-s40__r0"
    outcome = asyncio.run(
        cr.run_codex_episode(
            model_name="gpt-6.3-astra",
            effort="xhigh",
            sim_url="http://127.0.0.1:28561",
            task={"suite": "libero_spatial_lan", "task_id": 0, "seed": 40},
            output_dir=ep_dir,
            episode_key="libero_spatial_lan-0-s40__r0",
            query_id="libero_spatial_lan-0-s40",
        )
    )

    assert outcome["success"] is True
    assert outcome["turns"] == 2
    assert outcome["max_turn_output_tokens"] == 1200
    assert outcome["turns_over_8192"] == 0
    assert outcome["termination_reason"] == "success"
    assert outcome["non_robot_tool_calls_count"] == 1
    assert outcome["non_robot_tool_calls"][0]["type"] == "commandExecution"
    assert (ep_dir / "codex_trace" / "trace_seen.txt").read_text(encoding="utf-8") == "ok"

    traj_path = ep_dir / "trajectory.json"
    assert traj_path.is_file()
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    assert traj["schema_version"] == 3
    assert traj["model"]["provider"] == "codex_app_server"
    assert traj["rollout_config"]["max_tokens"] == 8192
    assert traj["usage"]["reasoning_tokens"] == 1400

    # Verify lossless full_messages has both assistant turns with tool_calls
    assistant_msgs = [m for m in traj["full_messages"] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 2
    assert assistant_msgs[0]["tool_calls"][0]["function"]["name"] == "segment"
    assert assistant_msgs[1]["tool_calls"][0]["function"]["name"] == "execute_actions"

    # Verify summarize_eval.py can parse this trajectory cleanly
    assert se._classify_failure(outcome) == "success"


def test_8192_output_truncation_fails_episode_and_max_turns_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_codex = tmp_path / "fake_codex_trunc.py"
    fake_codex.write_text(
        """#!/usr/bin/env python3
import json, sys

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"userAgent": "fake"}}), flush=True)
    elif m == "thread/start":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"thread": {"id": "thr_1"}}}), flush=True)
    elif m == "turn/start":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"turn": {"id": "turn_1"}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": 100, "method": "item/tool/call", "params": {"threadId": "thr_1", "turnId": "turn_1", "callId": "exec-1", "tool": "segment", "arguments": {"prompt": "mug", "camera": "agentview"}}}), flush=True)
    elif rid == 100:
        # Exceed 8192 single-turn output tokens -> must fail as response_truncated immediately
        print(json.dumps({"jsonrpc": "2.0", "method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 15000, "inputTokens": 6000, "cachedInputTokens": 0, "outputTokens": 9000, "reasoningOutputTokens": 8500}, "last": {"inputTokens": 6000, "cachedInputTokens": 0, "outputTokens": 9000, "reasoningOutputTokens": 8500}}}}), flush=True)
    elif m == "turn/interrupt":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"turn": {"id": "turn_1", "status": "interrupted"}}}), flush=True)
""",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    class _FakeSim:
        def __init__(self, _http: Any) -> None:
            pass

        async def open_session(self, *args: Any, **kwargs: Any):
            return (
                {
                    "session_id": "sid_trunc",
                    "environment": "libero",
                    "system_prompt": "You are a robot.",
                    "user_message": "Pick up the mug.",
                    "initial_observation": json.dumps({"step": 0, "images": [{"camera": "agentview"}]}),
                    "tools": _sample_rpent_tools(),
                    "image_cameras": ["agentview"],
                    "done": False,
                    "success": False,
                    "truncated": False,
                },
                [b"\x89PNG\r\n\x1a\ninit"],
            )

        async def execute_batch(self, sim_url: str, sid: str, calls: list[tuple[str, dict[str, Any]]]):
            # Even if the tool call returned success=True on the >8192 turn, truncation must fail it!
            return [
                (
                    {
                        "text": json.dumps({"mask_id": "m1", "step": 0, "camera": "agentview"}),
                        "success": True,
                        "truncated": False,
                        "done": True,
                    },
                    [],
                )
            ]

        async def close_session(self, sim_url: str, sid: str) -> None:
            pass

    monkeypatch.setattr(cr, "SimPoolClient", _FakeSim)
    monkeypatch.setattr(cr, "build_codex_app_server_cmd", lambda **kwargs: [sys.executable, str(fake_codex)])

    outcome = asyncio.run(
        cr.run_codex_episode(
            model_name="gpt-6.3-astra",
            effort="xhigh",
            sim_url="http://127.0.0.1:28561",
            task={"suite": "libero_spatial_lan", "task_id": 0, "seed": 40},
            max_output_tokens=8192,
            output_dir=tmp_path / "ep_trunc",
            episode_key="ep_trunc",
            query_id="ep_trunc",
        )
    )
    assert outcome["success"] is False
    assert outcome["error_kind"] == "response_truncated"
    assert outcome["termination_reason"] == "response_truncated"
    assert outcome["turns_over_8192"] == 1
    assert se._classify_failure(outcome) == "error:response_truncated"


def test_tier1_codex_orchestrator_defaults_and_env_specs():
    parser = ct1.build_parser()
    defaults = parser.parse_args([])
    assert defaults.model_name == "gpt-6-astra"
    assert defaults.effort == "xhigh"
    assert defaults.max_output_tokens == 8192
    assert defaults.max_parallel_read_calls == 1
    assert list(defaults.envs) == [
        "libero",
        "liberopro",
        "metaworld",
        "maniskill",
        "robopaint",
        "robotwin",
        "robolab",
        "robodojo",
        "robouniverse",
    ]

    assert sum(int(spec["expected"]) for spec in ct1.ENV_SPECS.values()) == 2465
    assert ct1.ENV_SPECS["libero"]["pool_group"] == ct1.ENV_SPECS["liberopro"]["pool_group"] == "libero"
    assert ct1.ENV_SPECS["robotwin"]["min_valid"] == 249
    assert "http://127.0.0.1:28569/health" in ct1.ENV_SPECS["robopaint"]["extra_health_urls"]
    for env_name, spec in ct1.ENV_SPECS.items():
        assert int(spec["max_turns"]) == default_max_turns(spec["sim_key"]), env_name

    rollout_defaults = cr._build_parser().parse_args(
        ["--sim-url", "http://127.0.0.1:28561", "--tasks-jsonl", "x.jsonl", "--output-dir", "out"]
    )
    assert rollout_defaults.max_parallel_read_calls == 1
    assert rollout_defaults.max_output_tokens == 8192
    assert rollout_defaults.effort == "xhigh"

