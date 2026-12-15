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

"""ARX5 station v1 RPC client. The operator owns both local CAN services."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import ArxConfig, PoseError, SnapshotClient, pose_matrix
from robots.rl.envs.real_arx_config import ArxEvaluation
from robots.rl.envs.real_franka_common import normalize_realsense_depth_m
from robots.rl.geometry import Coordinates, grasp_axes
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")

# Motor settling between contact and transport is larger than sample-to-sample jitter.
CONTACT_DRIFT_RAD = 0.20


def _depth_ranges(ranges: dict, cfg: ArxConfig) -> dict[str, tuple[float, float]]:
    if not isinstance(ranges, dict) or ranges.keys() - cfg.cameras.keys():
        raise ValueError(f"Expected camera names in depth_range_m, got {ranges!r}")
    result = {}
    for name in cfg.cameras:
        bounds = ranges.get(name, [0.05, 5.0])
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or any(type(v) not in (int, float) for v in bounds)
            or not 0 < bounds[0] < bounds[1] <= 5.0
        ):
            raise ValueError(
                f"Expected 0 < min < max <= 5 m for {name}, got {bounds!r}"
            )
        result[name] = tuple(bounds)
    return result


@dataclass(frozen=True)
class _Contact:
    token: str
    opening: float
    pickup_z: float


class ArxStation:
    """Translate a calibrated dual X5 station into one or two active arms."""

    def __init__(
        self,
        config: Path | ArxEvaluation,
        arm: str | None = None,
        task: str | None = None,
        *,
        allow_motion: bool = False,
    ):
        settings = (
            config if isinstance(config, ArxEvaluation) else ArxEvaluation.load(config)
        )
        cfg = ArxConfig.load(Path(settings.station))
        self.station_sha256 = hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()
        arm = settings.arm if arm is None else arm
        self.task = settings.task if task is None else task
        self.perception = settings.perception
        self.motion = settings.motion
        self.depth_ranges = _depth_ranges(settings.depth_range_m, cfg)
        self._warmed_up = False
        self._release_tokens: dict[str, str] = {}
        self._contacts: dict[str, _Contact] = {}
        self.active = ("left", "right") if arm == "dual" else (arm,)
        self.bases = {
            side: np.asarray(cfg.arms[side].table_from_base)
            for side in ("left", "right")
        }
        origin = np.mean([self.bases[s][:3, 3] for s in self.active], axis=0)
        self.coordinates = Coordinates(
            origin, np.eye(3), table_height_m=-float(origin[2])
        )
        self.offset = np.asarray(cfg.j6_to_tcp_m, float)
        if self.offset.shape != (3,) or self.offset[0] <= 0:
            raise ValueError(
                "Expected J6 to grasp TCP offset in metres along positive X"
            )
        self.axes = grasp_axes(np.asarray(settings.jaw_axis_j6), self.offset)
        self.parallel_jaw_symmetry = settings.parallel_jaw_symmetry
        self.can_ports = settings.can_ports
        if (
            set(self.can_ports) != set(self.bases)
            or len(set(self.can_ports.values())) != 2
            or not all(
                isinstance(p, str) and p.strip() for p in self.can_ports.values()
            )
        ):
            raise ValueError("Expected distinct left and right CAN ports")
        self.views = (
            {
                "overview": "head",
                "left_wrist": "left_wrist",
                "right_wrist": "right_wrist",
            }
            if arm == "dual"
            else {"third_person": "head", "wrist": f"{arm}_wrist"}
        )
        endpoints = [urlsplit(cfg.arms[side].endpoint) for side in self.bases]
        if len({endpoint.port for endpoint in endpoints}) != 2 or any(
            endpoint.scheme != "http"
            or endpoint.hostname != "127.0.0.1"
            or not endpoint.port
            for endpoint in endpoints
        ):
            raise ValueError("Expected distinct loopback HTTP ports on the ARX5 host")
        self.calibration = self._check_calibration()
        self.clients = {s: Arx5EnvClient(s, cfg.arms[s]) for s in self.bases}
        self.snapshots = SnapshotClient(cfg, tuple(self.views.values()))
        self.allow_motion = allow_motion
        self.after_s: float | None = None

    def tcp_pose(self, side: str, j6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map a measured base-relative J6 transform to the table-frame grasp pose."""
        wrist = self.bases[side] @ j6
        return (wrist @ [*self.offset, 1])[:3], wrist[:3, :3] @ self.axes

    def wrist_pose(self, side: str, target: np.ndarray, tool: np.ndarray) -> dict:
        """Map the table-frame grasp pose to a base-relative SDK command."""
        base = self.bases[side]
        center = base[:3, :3].T @ (target - base[:3, 3])
        wrist = base[:3, :3].T @ tool @ self.axes.T
        return {
            "xyz": (center - wrist @ self.offset).tolist(),
            "quaternion_xyzw": Rotation.from_matrix(wrist).as_quat().tolist(),
        }

    def _check_calibration(self) -> dict:
        mounts = {
            side: self.coordinates.points(base[:3, 3])
            for side, base in self.bases.items()
        }
        delta = mounts["left"] - mounts["right"]
        spacing = float(np.linalg.norm(delta))
        if spacing <= 0.1 or delta[1] <= 0:
            raise ValueError(
                f"Expected separated mounts with left at higher Y, got L-R {delta} m"
            )
        if not np.allclose(np.mean([mounts[s] for s in self.active], axis=0), 0):
            raise ValueError(
                f"Expected active mounts centered at the origin, got {mounts}"
            )

        # Exercise the same conversions as feedback and command preparation, without RPC.
        errors = {}
        for side in self.bases:
            j6 = np.eye(4)
            j6[:3, 3] = [0.22, -0.03, 0.11]
            residuals = []
            for angles in ([0, 0, 0], [0.3, -0.6, 1.2], [-0.7, 0.1, -1.5]):
                j6[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
                xyz, tool = self.tcp_pose(side, j6)
                target = self.coordinates.world_position(self.coordinates.points(xyz))
                cmd = self.wrist_pose(side, target, tool)
                residuals.append(float(np.linalg.norm(cmd["xyz"] - j6[:3, 3])))
                restored = Rotation.from_quat(cmd["quaternion_xyzw"]).as_matrix()
                if residuals[-1] > 1e-5 or not np.allclose(
                    restored, j6[:3, :3], atol=1e-5
                ):
                    raise ValueError(f"{side} J6/TCP round trip failed at {angles} rad")
            errors[side] = max(residuals)
        return {
            "origin_m": self.coordinates.origin.tolist(),
            "table_height_m": self.coordinates.table_height_m,
            "mounts_general_m": {s: v.tolist() for s, v in mounts.items()},
            "spacing_m": spacing,
            "j6_to_tcp_m": self.offset.tolist(),
            "max_roundtrip_error_m": errors,
            "depth_range_m": self.depth_ranges,
            "views": self.views,
        }

    def get_task_language(self) -> str:
        """Return the unmodified task given to the evaluator."""
        return self.task

    def close(self) -> None:
        """Release client resources without stopping station services."""
        self.snapshots.close()
        for client in self.clients.values():
            client.close()

    def _validate(self, side: str, reading: dict) -> None:
        if (
            reading["schema"] != "rpent.arx5.status.v1"
            or reading["arm"] != side
            or reading["tcp_frame"] != f"{side}_sdk_zero"
            or reading["arm_type"] != 0
            or reading["can_port"] != self.can_ports[side]
        ):
            raise ValueError(f"Unexpected X5-2023 controller for {side}")
        if self.allow_motion and side in self.active:
            limits = reading.get("motion_limits", {})
            if (
                limits.get("record_pose_only", False)
                or limits.get("threshold_multiplier", 1) != 1
            ):
                self.allow_motion = False
                raise RuntimeError(
                    f"{side} requires endpoint verification and baseline thresholds for RL motion, got {limits}"
                )

    def observe(self, side: str) -> dict:
        """Read fresh state and the one-use token belonging to this arm."""
        if side not in self.active:
            raise ValueError(f"Inactive arm: {side}")
        reading = self.clients[side].observe()
        self._validate(side, reading)
        return reading

    def capture(self) -> dict:
        """Read the selected RGB-D views."""
        return self.capture_with_poses()[0]

    def capture_with_poses(self) -> tuple[dict, dict]:
        """Pair images with the same validated poses used for wrist calibration."""
        # Check the arm services before requesting the first RGB-D snapshot.
        if self.allow_motion and not self._warmed_up:
            for side in self.active:
                self._motion_token(side, self.observe(side))
        after_s = self.after_s
        policy = self.perception
        for attempt in range(1, policy.warmup_attempts + 1):
            sample = self.snapshots.capture(after_s=after_s)
            for side in self.bases:
                self._validate(side, sample.poses[side])
            frames = {}
            ratios = {}
            for name, source in self.views.items():
                view = sample.frames[source]
                low, high = self.depth_ranges[source]
                depth = normalize_realsense_depth_m(
                    view.depth_m, depth_unit="m", min_valid_m=low, max_valid_m=high
                )
                valid = np.isfinite(depth)
                ratios[source] = float(valid.mean())
                fx, fy, cx, cy = (view.intrinsics[k] for k in ("fx", "fy", "cx", "cy"))
                frames[name] = (
                    view.rgb,
                    np.where(valid, depth, 0),
                    {
                        "intrinsic_K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                        "extrinsic_cam2world": view.table_from_camera.tolist(),
                        "depth_valid_ratio": ratios[source],
                        "depth_range_m": list(self.depth_ranges[source]),
                        "capture_attempts": attempt,
                    },
                )
            if self._warmed_up:
                return frames, sample.poses
            logger.info(
                "ARX5 initial depth valid ratios (attempt %s) %s", attempt, ratios
            )
            if (
                min(ratios.values()) >= policy.warmup_target_ratio
                or attempt == policy.warmup_attempts
            ):
                if min(ratios.values()) < policy.warmup_min_ratio:
                    raise RuntimeError(
                        f"Expected at least {policy.warmup_min_ratio:g} fraction of valid initial depth per camera, got {ratios}"
                    )
                self._warmed_up = True
                return frames, sample.poses
            after_s = time.monotonic()
            time.sleep(policy.warmup_delay_s)

    def _motion_token(self, side: str, reading: dict) -> str:
        if not self.allow_motion or side not in self.active:
            raise PermissionError("ARX5 motion disabled for this arm")
        control = reading.get("control")
        if not control or not control["ready"] or not control["token"]:
            raise RuntimeError(f"{side} motion service not ready")
        self._validate(side, reading)
        return control["token"]

    def preview_pose(self, side: str, reading: dict, **params: Any) -> dict:
        """Check the entire interpolated path against the current command token."""
        token = self._motion_token(side, reading)
        return self.clients[side].call(
            "preview_interpolated_pose", token=token, **params
        )

    def has_contact(self, side: str, reading: dict) -> bool:
        """Check that this arm still holds the last verified gripper contact."""
        contact = self._contacts.get(side)
        opening = reading["state"]["gripper_position_rad"]
        return (
            contact is not None
            and contact.token == reading["control"]["token"]
            and reading["gripper_closed_rad"] + 0.10
            < opening
            < reading["gripper_open_rad"] - 0.10
            and abs(opening - contact.opening) <= CONTACT_DRIFT_RAD
        )

    def _recheck_move(
        self,
        side: str,
        reading: dict,
        params: dict,
        result: dict,
        *,
        after_release: bool,
        contact: _Contact | None,
    ) -> dict:
        """Verify a known travel timeout without sending a second move."""
        before = reading["state"]
        open_rad = reading["gripper_open_rad"]
        wrist = Rotation.from_quat(params["quaternion_xyzw"])
        center = np.asarray(params["xyz"]) + wrist.apply(self.offset)
        base = self.bases[side]
        goal = base[:3, :3] @ center + base[:3, 3]
        start_j6 = pose_matrix(before)
        start, _ = self.tcp_pose(side, start_j6)
        lateral = np.linalg.norm(goal[:2] - start[:2])
        rise = goal[2] - start[2]
        low_start = start[2] < 0.10
        # An equivalent jaw target may correct a small tracking offset.
        turn = (Rotation.from_matrix(start_j6[:3, :3]).inv() * wrist).magnitude()
        same_orientation = turn <= np.deg2rad(3)
        straight_lift = lateral <= 0.005 and rise > lateral and same_orientation
        if not (start[2] >= 0 and goal[2] >= 0.10):
            return result

        minimum_z = 0.0
        if contact is not None:
            # A load may be lifted or carried level, never lowered on a relaxed check.
            if (
                rise < -1e-9
                or not same_orientation
                or (low_start and not straight_lift)
            ):
                return result
            # For a straight lift, measure clearance relative to the contact pose.
            minimum_z = contact.pickup_z + 0.040
            if not straight_lift:
                minimum_z = max(minimum_z, 0.10)
                if start[2] < minimum_z:
                    return result
            if goal[2] < minimum_z:
                return result
        else:
            if abs(before["gripper_position_rad"] - open_rad) > 0.10 or -rise > lateral:
                return result
            if low_start:
                if not (after_release and straight_lift):
                    return result
                minimum_z = 0.10

        def reached(state: dict) -> bool:
            opening = state["gripper_position_rad"]
            if contact is None:
                stable = abs(opening - open_rad) <= 0.10
            else:
                stable = (
                    reading["gripper_closed_rad"] + 0.10 < opening < open_rad - 0.10
                    and abs(opening - contact.opening) <= CONTACT_DRIFT_RAD
                    and abs(opening - before["gripper_position_rad"]) <= 0.15
                )
            actual = pose_matrix(state)
            measured, _ = self.tcp_pose(side, actual)
            if not stable or measured[2] < minimum_z:
                return False
            error = PoseError.measure(state, center, wrist, self.offset)
            if error.within_tolerance:
                return True
            # Allow more vertical settling error only during high, open travel.
            # Keep both lateral limits and the angle bound for alignment.
            j6_delta = base[:3, :3] @ (actual[:3, 3] - params["xyz"])
            return (
                contact is None
                and not low_start
                and measured[2] >= 0.10
                and max(error.tcp_m, error.j6_m) <= 0.008 + 1e-12
                and np.linalg.norm(measured[:2] - goal[:2]) <= 0.005 + 1e-12
                and np.linalg.norm(j6_delta[:2]) <= 0.005 + 1e-12
                and error.angle_deg <= 3 + 1e-12
            )

        if not reached(result["feedback"]):
            return result
        checked = self.clients[side].recheck(
            result,
            pose_reached=reached,
            gripper_mode=None,
            opening_before=before["gripper_position_rad"],
            gripper_limits=(open_rad, reading["gripper_closed_rad"]),
        )
        logger.info(
            "ARX5 %s move recheck after not_reached: %s", side, checked["status"]
        )
        return checked

    def command(self, side: str, reading: dict, method: str, **params: Any) -> dict:
        """Send once. Cancel and disable further motion on uncertain delivery."""
        token = self._motion_token(side, reading)
        after_release = self._release_tokens.pop(side, None) == token
        contact_valid = side not in self._contacts or self.has_contact(side, reading)
        contact = self._contacts.pop(side, None)
        client = self.clients[side]
        try:
            result = client.command(method, reading, **params)
            if (
                method == "move_interpolated_pose"
                and result["status"] == "not_reached"
                and result["command_sent"] is True
                and result.get("feedback")
                and not result["control"]["ready"]
                and contact_valid
            ):
                result = self._recheck_move(
                    side,
                    reading,
                    params,
                    result,
                    after_release=after_release,
                    contact=contact,
                )
            if method == "set_gripper" and params["mode"] == "close":
                result = client.recheck(
                    result,
                    pose_reached=None,
                    gripper_mode="close",
                    opening_before=reading["state"]["gripper_position_rad"],
                    gripper_limits=(
                        reading["gripper_open_rad"],
                        reading["gripper_closed_rad"],
                    ),
                )
            if (
                result["status"] == "execution_unknown"
                or result["command_sent"] is None
                or not result.get("control", {}).get("ready")
            ):
                self.allow_motion = False
            elif (
                method == "set_gripper"
                and params["mode"] == "open"
                and result["command_sent"] is True
                and result["status"] == "completed"
                and result["ok"]
            ):
                self._release_tokens[side] = result["control"]["token"]
            elif (
                result["command_sent"] is True
                and result.get("feedback")
                and result["ok"]
            ):
                feedback = result["feedback"]
                opening = feedback["gripper_position_rad"]
                if (
                    method == "set_gripper"
                    and params["mode"] == "close"
                    and result["status"] == "stationary_contact"
                ):
                    pickup, _ = self.tcp_pose(side, pose_matrix(feedback))
                    self._contacts[side] = _Contact(
                        result["control"]["token"], opening, pickup[2]
                    )
                elif (
                    method == "move_interpolated_pose"
                    and contact
                    and contact_valid
                    and abs(opening - contact.opening) <= CONTACT_DRIFT_RAD
                ):
                    self._contacts[side] = _Contact(
                        result["control"]["token"], contact.opening, contact.pickup_z
                    )
            return result
        except (Exception, KeyboardInterrupt):
            self.allow_motion = False
            raise
        finally:
            self.after_s = time.monotonic()
