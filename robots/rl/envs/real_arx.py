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

"""Single and dual ARX5 primitives for the physical Harness V2 evaluator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.observation import PoseError, pose_matrix
from robots.arx5.thresholds import BASELINE
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.envs.real_franka_common import resolve_parallel_jaw_orientation
from robots.rl.envs.real_perception import TabletopPerception
from robots.rl.geometry import rpy_of, surface_geometry
from robots.rl.perception import CameraCapture
from rpent.tools import ToolResult
from rpent.utils.logging import get_logger

logger = get_logger("real_arx")


def _along_path(delta: np.ndarray, direction: np.ndarray) -> bool:
    """Match forward travel in the original path corridor, in any orientation."""
    forward = float(delta @ direction)
    transverse = np.linalg.norm(delta - forward * direction)
    return forward > transverse and transverse <= BASELINE.replan_position_m


@dataclass(frozen=True)
class _Hover:
    step: int
    token: str
    xyz: np.ndarray
    tool: np.ndarray
    flipped: bool

    def description(self) -> str:
        branch = "flipped" if self.flipped else "requested"
        return (
            f"Z={self.xyz[2] * 100:.2f} cm ({branch} orientation), "
            f"xyz={(self.xyz * 100).round(2).tolist()} cm, "
            f"orientation_rpy={rpy_of(self.tool)} rad"
        )


@dataclass(frozen=True)
class _Transport:
    upright: np.ndarray
    tool: np.ndarray
    target: np.ndarray
    peak_z: float


class RealArxRLPrimitives(TabletopPerception):
    """Use the same station for either active arm or a dual-arm episode."""

    def __init__(
        self,
        *,
        env: ArxStation,
        check_cancelled: Callable[[], None],
        sam3_client: Any = None,
        state: Any = None,
        record_artifacts: bool = False,
        confirm_move_fn: Callable[[str], bool] | None = None,
    ):
        self.cameras = tuple(env.views)
        self.coordinates = env.coordinates
        self.perception = env.perception
        self.center_min_height_m = env.perception.center_min_height_m
        self.motion = env.motion
        self._confirm_move_fn = confirm_move_fn
        self._done = False
        self._recording: tuple[dict, dict] | None = None
        self._hover: dict[str, _Hover] = {}
        self._opened_token: dict[str, str] = {}
        self._stopped_path: dict[str, tuple[str, np.ndarray]] = {}
        self._transport: dict[str, _Transport] = {}
        self._tilt_hint: dict[str, _Transport] = {}
        self._initial_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._grasp_z: dict[str, float] = {}
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            record_artifacts=record_artifacts,
            sim2real={"enabled": False},
            segment_min_score=self.perception.segment_min_score,
        )
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    def _mask_metadata(self, cap: CameraCapture, mask: np.ndarray) -> dict:
        # Use the native mask, before any user-selected height band.
        edges = {
            "left": mask[:, 0],
            "right": mask[:, -1],
            "top": mask[0],
            "bottom": mask[-1],
        }
        touched = [name for name, edge in edges.items() if edge.any()]
        depths = cap.depth_m[mask.astype(bool, copy=False)]
        ratio = float(np.mean(np.isfinite(depths) & (depths > 0)))
        info = {"mask_edges": touched, "depth_valid_ratio": round(ratio, 4)}
        if touched or ratio < self.perception.min_mask_depth_ratio:
            info["geometry_warning"] = "Partial view or sparse depth."
        return info

    def _mask_surface_sample(
        self, samples: np.ndarray, metadata: dict, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points, center = self._surface_sample(samples, z_range_m)
        table_z = self.coordinates.table_height_m
        if (
            z_range_m is not None
            or center is None
            or table_z is None
            or not self.perception.circular_rim
            or not 0 <= center[2] - table_z < self.center_min_height_m
            or len(points) < 100
        ):
            return points, center

        # A raised circular lip remains informative even when the camera crops
        # the far side. Keep the visible surface Z, not the lip height.
        top = np.percentile(points[:, 2], 95)
        if not 0.010 <= top - center[2] <= 0.040:
            return points, center
        rim = points[np.abs(points[:, 2] - top) <= 0.003]
        if len(rim) < 50:
            return points, center
        from toolkits.geometry.geometry import FitOptions, fit_circle

        rim = rim[np.linspace(0, len(rim) - 1, min(len(rim), 900), dtype=int)]
        rim[:, 2] = top
        fit = fit_circle(
            rim,
            FitOptions(
                min_circle_coverage_deg=self.perception.rim_min_arc_deg,
                min_inlier_ratio=self.perception.rim_min_inlier_ratio,
                ransac_iterations=96,
            ),
        )
        if not fit.accepted:
            return points, center
        xy = np.array(fit.parameters["center"][:2])
        radius = fit.parameters["radius"]
        distance = np.linalg.norm(points[:, :2] - xy, axis=1)
        # Reject rings without a visible floor, disconnected objects and
        # circles inferred entirely outside the observed surface.
        bed = points[
            (distance <= min(0.020, radius / 3))
            & (np.abs(points[:, 2] - center[2]) < 0.005)
        ]
        if (
            radius < self.perception.rim_min_radius_m
            or len(bed) < 40
            or np.percentile(distance, 95) > radius + 0.006
        ):
            return points, center
        metadata["center_method"] = "circular_rim"
        return points, np.r_[xy, center[2]]

    def mark_operator_complete(self, *, success: bool = True) -> None:
        """Only the operator determines whether a physical task succeeded."""
        self._done = True
        self._success = success

    def native_success(self) -> bool:
        return self._success

    @property
    def ended(self) -> bool:
        return self._done or self.env_steps >= self._max_episode_steps

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {
            "terminated": self._success,
            "truncated": self.ended and not self._success,
        }

    def _pose(self, side: str, reading: dict) -> tuple[np.ndarray, np.ndarray]:
        return self.env.tcp_pose(side, pose_matrix(reading["state"]))

    def record_observation(self, **kwargs):
        """Share poses only within one recording. Commands always read a fresh token."""
        self._recording = self.env.capture_with_poses()
        try:
            return super().record_observation(**kwargs)
        finally:
            self._recording = None

    @staticmethod
    def _opening(reading: dict, state: dict) -> float:
        closed = reading["gripper_closed_rad"]
        width = (state["gripper_position_rad"] - closed) / (
            reading["gripper_open_rad"] - closed
        )
        return round(float(np.clip(width, 0, 1)), 3)

    def robot_state(self) -> dict:
        """Report grasp poses and normalized measured motor openings."""
        result = {
            "env_steps": self.env_steps,
            "table_height_above_base_m": self.coordinates.table_height_m,
        }
        for side in self.env.active:
            reading = (
                self._recording[1][side] if self._recording else self.env.observe(side)
            )
            xyz, rotation = self._pose(side, reading)
            if not self._steps and self.env_steps == 0:
                self._initial_poses.setdefault(side, (xyz, rotation))
            arm_state = {
                "pose": {
                    "xyz": self.coordinates.points(xyz).round(4).tolist(),
                    "orientation_rpy": rpy_of(rotation),
                },
                "opening": self._opening(reading, reading["state"]),
            }
            if len(self.env.active) == 1:
                result.update(arm_state)
            else:
                result[side] = arm_state
        return result

    def capture_all(self) -> dict:
        """Share a single RGB-D acquisition across the selected views."""
        return self._recording[0] if self._recording else self.env.capture()

    def _side(self, arm: str | None) -> str:
        if len(self.env.active) == 1 and arm is None:
            return self.env.active[0]
        if arm is None or arm not in self.env.active:
            raise ValueError(f"Expected active arm among {self.env.active}")
        return arm

    def _send(
        self,
        side: str,
        reading: dict,
        method: str,
        *,
        flipped: bool = False,
        adjustment: str = "",
        pending_hover: _Hover | None = None,
        transport: _Transport | None = None,
        path: tuple[np.ndarray, np.ndarray] | None = None,
        **params: Any,
    ) -> ToolResult:
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        note = (
            " (equivalent jaw target 180 degrees from requested orientation)"
            if flipped
            else ""
        )
        if adjustment:
            note += f" ({adjustment})"
        if self._confirm_move_fn and not self._confirm_move_fn(
            f"{side} {method}{note} {params}"
        ):
            self.mark_operator_complete(success=False)
            return ToolResult(data={"status": "error", "error": "operator_cancelled"})
        self._check_cancelled()
        try:
            result = self.env.command(side, reading, method, **params)
        except Exception:
            self._done = True
            raise
        if result["command_sent"]:
            self.env_steps += 1
            self._stopped_path.pop(side, None)
            self._opened_token.pop(side, None)
            self._tilt_hint.pop(side, None)
            self._transport.pop(side, None)
            if transport is not None:
                self._transport[side] = transport
            self._hover.pop(side, None)
            if (
                pending_hover is not None
                and result["ok"]
                and result.get("goal_reached", True)
                and result["control"]["ready"]
                and result["control"]["token"]
            ):
                # Carry only the orientation hint across our own open-jaw waypoint.
                # The next move still previews the full path with a fresh reading.
                self._hover[side] = replace(
                    pending_hover,
                    step=self.latest_step + 1,
                    token=result["control"]["token"],
                )
        if not self.env.allow_motion:
            self._done = True
        data = {"arm": side, "status": "ok" if result["ok"] else "error"}
        if flipped:
            data["reason"] = "parallel_jaw_flip"
        if method == "move_interpolated_pose" and result.get("feedback") is not None:
            wrist = Rotation.from_quat(params["quaternion_xyzw"])
            center = np.asarray(params["xyz"]) + wrist.apply(self.env.offset)
            error = PoseError.measure(
                result["feedback"], center, wrist, self.env.offset
            )
            data["position_error_m"] = error.tcp_m
            data["rotation_error_rad"] = float(np.deg2rad(error.angle_deg))
        if result["status"] == "completed_within_tolerance":
            data["reason"] = (
                "parallel_jaw_flip, completed_within_tolerance"
                if flipped
                else "completed_within_tolerance"
            )
        if result.get("goal_reached") is False and result["ok"]:
            # An IK fallback can complete the midpoint only. Re-plan before gripping.
            return ToolResult(
                data={"arm": side, "status": "partial", "reason": result["status"]}
            )
        if method == "set_gripper" and result["command_sent"]:
            self._grasp_z.pop(side, None)
            if params["mode"] == "open" and result["ok"] and result["control"]["ready"]:
                self._opened_token[side] = result["control"]["token"]
            if params["mode"] == "close" and result["status"] == "stationary_contact":
                feedback = result["feedback"]
                grasp, tool = self.env.tcp_pose(side, pose_matrix(feedback))
                # Transport tilt is only available after a top-down grasp.
                if tool[2, 2] <= -np.cos(np.deg2rad(8)):
                    self._grasp_z[side] = float(grasp[2])
        if method == "set_gripper" and result.get("feedback"):
            data["opening"] = self._opening(reading, result["feedback"])
        if result["status"] == "stationary_contact":
            # Match Franka: measured contact may continue to a lift in this batch.
            data.update(
                status="partial",
                reason="opening_differs",
                grasp_status="stationary_contact",
                opening_error=-data["opening"],
            )
            return ToolResult(data=data)
        if result["status"] in {"stationary_partial", "contact_changed"}:
            reason = (
                "max_steps" if method == "move_interpolated_pose" else "gripper_timeout"
            )
            if result["status"] == "contact_changed":
                reason = "contact_changed"
            elif path is not None and result.get("feedback") is not None:
                start, goal = path
                travel = goal - start
                length = np.linalg.norm(travel)
                measured, _ = self.env.tcp_pose(side, pose_matrix(result["feedback"]))
                remaining = goal - measured
                if (
                    length > self.motion.tcp_recheck_m
                    and np.linalg.norm(remaining) > self.motion.tcp_recheck_m
                    and _along_path(remaining, travel / length)
                ):
                    self._stopped_path[side] = (
                        result["control"]["token"],
                        travel / length,
                    )
                    reason = (
                        "blocked. Motion stopped short. Contact unconfirmed. "
                        "Do not push farther along this path. Batch stopped before subsequent actions."
                    )
                    logger.info(
                        "ARX5 %s stopped short, remaining_xyz_m=%s", side, remaining
                    )
            if "fingertip_table_limit" in adjustment:
                reason = f"{reason}, {adjustment}"
            data.update(status="partial", reason=reason)
            return ToolResult(data=data)
        if adjustment:
            data["reason"] = ", ".join(filter(None, [adjustment, data.get("reason")]))
        if not result["ok"]:
            data["error"] = result["status"]
        return ToolResult(data=data)

    def _matched_top(self, target: np.ndarray) -> float | None:
        # Only use masks from the current fixed view. A stale or clipped detection
        # may describe a different object at the requested XY.
        head = self.cameras[0]
        tops = []
        with self._perception_lock:
            for step, camera, mask in self._masks.values():
                if step != self.latest_step or camera != head:
                    continue
                cap = self.latest_snapshot.cameras[head]
                if "geometry_warning" in self._mask_metadata(cap, mask):
                    continue
                points, center = self._surface_sample(cap.sample_mask(mask))
                surface = surface_geometry(points, center=center)
                if surface is None:
                    continue
                if np.linalg.norm(target[:2] - surface["world_xyz"][:2]) <= 0.01:
                    tops.append(surface["top_z_m"])
        # Repeated segment calls can describe the same object.
        if not tops or max(tops) - min(tops) > 0.005:
            return None
        return max(tops)

    def _orientation_options(
        self,
        side: str,
        reading: dict,
        current: np.ndarray,
        requested: np.ndarray,
        *,
        translating: bool,
        open_jaws: bool,
    ) -> tuple[tuple[np.ndarray, str], ...]:
        """Rank jaw-equivalent targets in the same frame for every explicit move."""
        literal = ((requested, "requested"),)
        if not self.env.parallel_jaw_symmetry:
            return literal
        # Pure in-hand rotation is an intentional change of object orientation.
        # A partially closed gripper alone does not establish a grasp.
        if not open_jaws and not (translating and self.env.has_contact(side, reading)):
            return literal
        preferred = resolve_parallel_jaw_orientation(current, requested)
        flipped = not np.allclose(preferred, requested)
        options = ((preferred, "flipped" if flipped else "requested"),)
        if open_jaws:
            alternative = preferred @ np.diag([-1.0, -1.0, 1.0])
            options += ((alternative, "requested" if flipped else "flipped"),)
        return options

    def _return_orientation(
        self, side: str, current: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, bool] | None:
        """Use the measured start orientation on a high approach back to this arm's start."""
        initial = self._initial_poses.get(side)
        if initial is None or min(current[2], target[2], initial[0][2]) < 0.10:
            return None
        origin, tool = initial
        distance = np.linalg.norm(target - origin)
        # Only use the outer neighborhood as an alternative for an unreachable
        # translation. Do not rotate on small adjustments or while leaving home.
        if (
            distance > self.motion.return_retry_radius_m
            or np.linalg.norm(current - origin)
            < distance + self.motion.return_min_progress_m
        ):
            return None
        return tool, distance <= self.motion.return_radius_m

    def _preview_lower_hover(
        self,
        side: str,
        reading: dict,
        target: np.ndarray,
        tools: tuple[tuple[np.ndarray, str], ...],
    ) -> str:
        xyz = self.coordinates.points(target)
        top = self._matched_top(xyz)
        if top is None or top <= self.coordinates.table_height_m:
            return ""
        for clearance in self.motion.hover_clearances_m:
            z = round(top + clearance, 4)
            if z >= xyz[2]:
                continue
            candidate = self.coordinates.world_position(np.array([*xyz[:2], z]))
            if candidate[2] <= 0:
                continue
            for tool, branch in tools:
                flipped = branch == "flipped"
                self._check_cancelled()
                params = self.env.wrist_pose(side, candidate, tool, open_jaws=True)
                plan = self.env.preview_pose(side, reading, **params)
                status = plan["status"]
                logger.info(
                    "ARX5 %s IK preview only, requested_m=%s candidate_z_m=%.4f "
                    "top_z_m=%.4f flipped=%s status=%s",
                    side,
                    xyz.tolist(),
                    z,
                    top,
                    flipped,
                    status,
                )
                if status in ("prepared", "completed"):
                    hover = _Hover(
                        self.latest_step,
                        reading["control"]["token"],
                        np.array([*xyz[:2], z]),
                        tool,
                        flipped,
                    )
                    self._hover[side] = hover
                    return (
                        f" IK preview passed at the same XY, {hover.description()}."
                        " Clearance unverified."
                    )
                if status != "ik_rejected":
                    return ""
        return ""

    def _preview_transport(
        self,
        side: str,
        reading: dict,
        current: np.ndarray,
        target: np.ndarray,
        upright: np.ndarray,
    ) -> _Transport | None:
        """Try the smallest outward tilt that leaves room at the joint limits."""
        if (
            not self.motion.transport_tilts_deg
            or not self.env.parallel_jaw_symmetry
            or side not in self._grasp_z
            or not self.env.has_contact(side, reading)
            or upright[2, 2] > -np.cos(np.deg2rad(self.motion.placement_tilt_deg))
            or current[2] - target[2] >= BASELINE.min_step_m
            or np.linalg.norm(target - current) <= 0.005
        ):
            return None
        # Near the pickup surface only an upward lift can change pitch.
        transit_z = self._grasp_z[side] + 0.040
        if target[2] <= transit_z or (
            current[2] <= transit_z
            and np.linalg.norm(target[:2] - current[:2])
            > self.motion.placement_xy_tolerance_m
        ):
            return None
        radial = target[:2] - self.env.bases[side][:2, 3]
        radius = np.linalg.norm(radial)
        if radius < 1e-6:
            return None
        for degrees in self.motion.transport_tilts_deg:
            angle = np.deg2rad(degrees)
            direction = np.r_[radial / radius * np.sin(angle), -np.cos(angle)]
            # Shortest swing of the approach axis without added jaw twist.
            axis = np.cross(upright[:, 2], direction)
            sine = np.linalg.norm(axis)
            if sine < 1e-6:
                continue
            tool = (
                Rotation.from_rotvec(axis * (np.arcsin(sine) / sine)).as_matrix()
                @ upright
            )
            self._check_cancelled()
            plan = self.env.preview_pose(
                side, reading, **self.env.wrist_pose(side, target, tool)
            )
            margin = plan.get("goal_joint_margin_deg")
            logger.info(
                "ARX5 %s transport preview tilt_deg=%g goal_joint_margin_deg=%s status=%s",
                side,
                degrees,
                margin,
                plan["status"],
            )
            if plan["status"] == "prepared":
                if (
                    margin is not None
                    and margin >= self.motion.transport_joint_margin_deg
                ):
                    return _Transport(upright, tool, target, float(current[2]))
            elif plan["status"] != "ik_rejected":
                break
        return None

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
        arm: str | None = None,
    ) -> ToolResult:
        """Transform an absolute general-frame TCP target into the selected J6 frame."""
        if not self.env.allow_motion or self.ended:
            return ToolResult(data={"status": "error", "error": "motion_disabled"})
        side = self._side(arm)
        reading = self.env.observe(side)
        current, current_rotation = self._pose(side, reading)
        target = (
            current if xyz is None else self.coordinates.world_position(np.asarray(xyz))
        )
        rotation = current_rotation
        if orientation_rpy is not None:
            rotation = Rotation.from_euler("xyz", orientation_rpy).as_matrix()
        if not np.isfinite(target).all() or target[2] < 0:
            return ToolResult(
                data={"status": "error", "error": "invalid_or_below_table"}
            )

        # Only suppress a repeat from the same unchanged arm state. Other
        # directions and explicit gripper actions remain available immediately.
        stopped = self._stopped_path.get(side)
        if (
            stopped is not None
            and stopped[0] == reading["control"]["token"]
            and _along_path(target - current, stopped[1])
        ):
            logger.info("ARX5 %s skipped repeated push, target_m=%s", side, target)
            return ToolResult(
                data={
                    "arm": side,
                    "status": "error",
                    "error": "blocked",
                    "reason": (
                        "No motion sent. This path previously stopped short. "
                        "Do not push farther. Replan from the measured pose and images."
                    ),
                }
            )

        transport = self._transport.get(side)
        hint = self._tilt_hint.get(side)
        if (transport or hint) and not self.env.has_contact(side, reading):
            self._transport.pop(side, None)
            self._tilt_hint.pop(side, None)
            transport = hint = None
        adjustment = ""
        restoring_transport = False
        if orientation_rpy is not None:
            # The model may explicitly accept a suggested tilt or override it.
            if (
                hint is not None
                and np.linalg.norm(hint.target - target) <= 0.001
                and np.allclose(rotation, hint.tool, atol=0.002)
            ):
                transport = replace(hint, tool=rotation)
            elif transport is not None and not np.allclose(
                rotation, transport.tool, atol=0.002
            ):
                transport = None
        elif transport is not None:
            # Track measured height across waypoints, including sub-step descents.
            # The endpoint recheck tolerance is unrelated to transport direction.
            peak_z = max(transport.peak_z, float(current[2]))
            if peak_z - target[2] >= BASELINE.min_step_m:
                restoring_transport = True
                rotation = transport.upright
                adjustment = f"transport_orientation_restored orientation_rpy={rpy_of(rotation)} rad"
                transport = None
            else:
                transport = replace(transport, peak_z=peak_z)
                rotation = transport.tool

        measured_open = (
            abs(reading["state"]["gripper_position_rad"] - reading["gripper_open_rad"])
            <= BASELINE.gripper_endpoint_rad
        )
        open_jaws = measured_open and side not in self._grasp_z
        # An unrelated rejected preview changes neither the pose nor the token.
        restored = False
        pending_hover = None
        hover = self._hover.get(side)
        if hover is not None and (
            hover.step != self.latest_step
            or hover.token != reading["control"]["token"]
            or not open_jaws
        ):
            self._hover.pop(side)
            hover = None
        if hover is not None and xyz is not None and orientation_rpy is None:
            match = self.motion.hover_match_m
            distance = np.linalg.norm(hover.xyz[:2] - xyz[:2])
            if distance > match:
                current_xy = self.coordinates.points(current)[:2]
                if distance < np.linalg.norm(hover.xyz[:2] - current_xy):
                    pending_hover = hover
            elif xyz[2] >= hover.xyz[2] - match:
                rotation = hover.tool
                restored = True
                adjustment = (
                    f"hover_orientation_restored orientation_rpy={rpy_of(rotation)} rad"
                )
                logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
            elif rotation[2, 2] > -np.cos(np.deg2rad(5)):
                return ToolResult(
                    data={
                        "arm": side,
                        "status": "error",
                        "error": "approach_orientation_missing",
                        "reason": "No motion sent. Current approach is tilted. Previewed pose: "
                        + hover.description()
                        + ". Clearance unverified.",
                    }
                )

        tools = ((rotation, "requested"),)
        if orientation_rpy is not None:
            tools = self._orientation_options(
                side,
                reading,
                current_rotation,
                rotation,
                translating=xyz is not None
                and np.linalg.norm(target - current) > 0.005,
                open_jaws=open_jaws,
            )
        elif not restored and open_jaws and xyz is not None:
            reference = self._return_orientation(side, current, target)
            if reference is not None:
                return_tool, direct = reference
                if direct:
                    tools = ((return_tool, "start"),)
                elif not np.allclose(rotation, return_tool):
                    tools += ((return_tool, "start"),)
        failures = []
        requested = target
        for tool, branch in tools:
            self._check_cancelled()
            target = requested
            limit_note = ""
            if measured_open and self.motion.open_fingers is not None:
                floor = self.env.fingertip_floor(tool)
                if target[2] < floor - 1e-9:
                    if xyz is None or current[2] - floor < BASELINE.min_step_m:
                        return ToolResult(
                            data={
                                "arm": side,
                                "status": "error",
                                "error": "fingertip_table_limit",
                                "reason": "No motion sent. Lift before changing orientation or translating at the open-finger table limit. Do not descend further.",
                            }
                        )
                    # Only shorten a requested descent. Never silently lift
                    # the TCP in response to a turn or horizontal move.
                    target = np.array([*requested[:2], floor])
                    applied_z = self.coordinates.points(target)[2]
                    limit_note = (
                        f"fingertip_table_limit requested_z={xyz[2] * 100:.2f} cm, "
                        f"target_z={applied_z * 100:.2f} cm. Do not descend further."
                    )
            params = self.env.wrist_pose(side, target, tool, open_jaws=measured_open)
            plan = self.env.preview_pose(side, reading, **params)
            status = plan["status"]
            if status in ("prepared", "completed"):
                if branch == "start":
                    adjustment = (
                        f"start_orientation_restored orientation_rpy={rpy_of(tool)} rad"
                    )
                    logger.info("ARX5 %s %s at xyz_m=%s", side, adjustment, xyz)
                if limit_note:
                    adjustment = ", ".join(filter(None, [adjustment, limit_note]))
                    logger.info("ARX5 %s %s", side, adjustment)
                # Omitting tool_offset disables the service's implicit midpoint
                # retry if a fresh IK check fails after operator confirmation.
                return self._send(
                    side,
                    reading,
                    "move_interpolated_pose",
                    path=(current, target),
                    flipped=branch == "flipped",
                    adjustment=adjustment,
                    pending_hover=pending_hover if branch == "requested" else None,
                    transport=transport,
                    **params,
                )
            if status in {"fingertip_table_limit", "fingertip_path_unsupported"}:
                reason = (
                    "Open fingertips lack table clearance along the path. Lift first."
                    if status == "fingertip_table_limit"
                    else "The arm service needs an update for fingertip path checks."
                )
                return ToolResult(
                    data={
                        "arm": side,
                        "status": "error",
                        "error": status,
                        "reason": "No motion sent. " + reason,
                    }
                )
            failures.append(
                f"{branch} {status} at segment {plan.get('failed_segment', 'n/a')}"
            )
            if status != "ik_rejected":
                break
        suggestion = ""
        if (
            status == "ik_rejected"
            and open_jaws
            and side in self._opened_token
            and self._opened_token[side] == reading["control"]["token"]
            and xyz is not None
            and orientation_rpy is None
            and not restored
            and target[2] - current[2] > 2 * self.motion.hover_match_m
            and np.linalg.norm(target[:2] - current[:2]) <= self.motion.hover_match_m
        ):
            # A long vertical retreat can run out of joint travel. Only
            # suggest a checked waypoint, never execute a shorter lift here.
            for fraction in (0.5, 0.25):
                self._check_cancelled()
                point = self.coordinates.points(
                    current + fraction * (target - current)
                ).round(4)
                waypoint = self.coordinates.world_position(point)
                preview = self.env.preview_pose(
                    side,
                    reading,
                    **self.env.wrist_pose(
                        side, waypoint, current_rotation, open_jaws=True
                    ),
                )
                if preview["status"] == "prepared":
                    suggestion = (
                        f" Shorter lift IK preview passed at xyz={(point * 100).round(2).tolist()} cm"
                        " with unchanged orientation. Clearance unverified."
                    )
                    break
                if preview["status"] != "ik_rejected":
                    break
        if (
            status == "ik_rejected"
            and not open_jaws
            and xyz is not None
            and not restoring_transport
        ):
            upright = transport.upright if transport is not None else tool
            candidate = self._preview_transport(side, reading, current, target, upright)
            if candidate is not None:
                rpy = rpy_of(candidate.tool)
                if orientation_rpy is None:
                    return self._send(
                        side,
                        reading,
                        "move_interpolated_pose",
                        path=(current, target),
                        adjustment=f"transport_tilt orientation_rpy={rpy} rad",
                        transport=candidate,
                        **self.env.wrist_pose(side, target, candidate.tool),
                    )
                self._tilt_hint[side] = candidate
                suggestion = (
                    f" Transport IK preview passed at the same XYZ with orientation_rpy={rpy} rad."
                    " Clearance unverified."
                )
        if restored and hover is not None:
            suggestion = " Restored approach failed the new preview."
            if (
                status == "ik_rejected"
                and xyz[2] > hover.xyz[2] + self.motion.hover_match_m
            ):
                # A candidate from before a waypoint must pass IK again before
                # it can be suggested. Never substitute a different height.
                candidate = self.coordinates.world_position(hover.xyz)
                preview = self.env.preview_pose(
                    side,
                    reading,
                    **self.env.wrist_pose(side, candidate, hover.tool, open_jaws=True),
                )
                if preview["status"] in ("prepared", "completed"):
                    suggestion += (
                        " IK preview passed at "
                        + hover.description()
                        + ". Clearance unverified."
                    )
        if (
            status == "ik_rejected"
            and open_jaws
            and xyz is not None
            and orientation_rpy is not None
            and rotation[2, 2] <= -np.cos(np.deg2rad(5))
        ):
            suggestion = self._preview_lower_hover(side, reading, target, tools)
        return ToolResult(
            data={
                "arm": side,
                "status": "error",
                "error": status,
                "reason": ", ".join(failures)
                + ". No motion sent."
                + suggestion
                + " Replan the pose.",
            }
        )

    def set_gripper(self, opening: float, arm: str | None = None) -> ToolResult:
        """Select one of the two calibrated gripper endpoints."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        side = self._side(arm)
        self._hover.pop(side, None)
        return self._send(
            side,
            self.env.observe(side),
            "set_gripper",
            mode="open" if opening >= 0.5 else "close",
        )
