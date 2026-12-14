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

"""Resource ownership in the physical evaluation loop, using only mock hardware."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from tools.rl import run_real_franka as runner


@pytest.fixture(params=["single", "dual"])
def episode(request, monkeypatch):
    mode = request.param
    config = Path(__file__).resolve().parents[4] / "robots/rl/configs"
    cfg = yaml.safe_load((config / f"real_franka_{mode}.example.yaml").read_text())
    backend = runner._DryRunMockFrankaEnv(mode=mode, task="offline")
    backend.close = Mock()
    toolkit = runner.build_toolkit_from_config(
        cfg, task="offline", env_override=backend, dry_run=True
    )
    monkeypatch.setattr(toolkit, "close", Mock(wraps=toolkit.close))
    return cfg, toolkit, backend


def test_invalid_inference_closes_initialized_backend(episode, monkeypatch):
    cfg, toolkit, backend = episode
    cfg["inference"]["max_tokens"] = "bad"
    monkeypatch.setattr(runner, "build_toolkit_from_config", lambda *a, **kw: toolkit)
    with pytest.raises(ValueError, match="bad"):
        runner.run_real_episode(cfg, task="offline", dry_run=True)
    toolkit.close.assert_called_once_with()
    backend.close.assert_called_once_with()


@pytest.mark.parametrize("error", [RuntimeError("capture failed"), KeyboardInterrupt()])
def test_initial_observation_error_survives_cleanup_errors(episode, monkeypatch, error):
    cfg, toolkit, backend = episode
    monkeypatch.setattr(toolkit, "initial_observation", Mock(side_effect=error))
    toolkit.close.side_effect = OSError("artifact write failed")
    backend.close.side_effect = OSError("disconnect failed")
    with pytest.raises(type(error)) as caught:
        runner.run_toolkit_episode(toolkit, cfg["inference"], task="offline")
    assert caught.value is error
    toolkit.close.assert_called_once_with()
    backend.close.assert_called_once_with()


def test_monitor_start_failure_stops_monitor_and_leaves_borrowed_backend(
    episode, monkeypatch
):
    cfg, toolkit, backend = episode
    monitor = Mock()
    monitor.start.side_effect = RuntimeError("monitor failed")
    monkeypatch.setattr(runner, "_OperatorMonitor", lambda **kw: monitor)
    with pytest.raises(RuntimeError, match="monitor failed"):
        runner.run_toolkit_episode(
            toolkit, cfg["inference"], task="offline", close_env=False
        )
    monitor.stop.assert_called_once_with()
    toolkit.close.assert_called_once_with()
    backend.close.assert_not_called()


def test_close_error_still_releases_backend(episode):
    cfg, toolkit, backend = episode
    toolkit.close.side_effect = OSError("artifact write failed")
    with pytest.raises(OSError, match="artifact write failed"):
        runner.run_toolkit_episode(
            toolkit,
            cfg["inference"],
            task="offline",
            observe_only=True,
            max_turns_override=0,
        )
    toolkit.close.assert_called_once_with()
    backend.close.assert_called_once_with()
