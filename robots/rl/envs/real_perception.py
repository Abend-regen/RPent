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

"""Table-relative surface estimates for physical robot cameras."""

from __future__ import annotations

import numpy as np

from robots.rl import geometry
from robots.rl.perception import MIN_REGION_POINTS, RecordedPerception
from robots.rl.sim2real import filter_robust_points


def _extent_midpoint(xy: np.ndarray) -> np.ndarray:
    """Discard distant XY tails without discarding the low end of a ramp."""
    inner_low, inner_high = np.percentile(xy, [10, 90], axis=0)
    # Allow an extra half-span on each side. A 5 mm minimum absorbs depth
    # noise on narrow faces. Keep both axes from the same set of points.
    pad = np.maximum((inner_high - inner_low) * 0.5, 0.005)
    left, right = inner_low - pad, inner_high + pad
    x, y = xy.T
    keep = (x >= left[0]) & (x <= right[0]) & (y >= left[1]) & (y <= right[1])
    # Partition a private copy, leaving the XYZ samples for geometry untouched.
    footprint = np.compress(keep, xy, axis=0)
    low, high = np.percentile(footprint, [5, 95], axis=0, overwrite_input=True)
    return (low + high) / 2


class TabletopPerception(RecordedPerception):
    """Keep the measured surface Z and estimate the footprint of raised objects."""

    center_min_height_m = 0.020

    def _surface_sample(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points = self._model_points(
            geometry.valid_points(samples, zero_is_invalid=False)
        )
        if z_range_m is not None:
            low, high = z_range_m
            points = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
        if not len(points):
            return points, None

        # A densely sampled front wall can cause the per-axis MAD filter to
        # remove most of the top face. Preserve the pre-MAD extent for XY.
        xy = points[:, :2]
        cfg = self._sim2real_cfg
        if cfg.robust_point_filter and len(points) >= MIN_REGION_POINTS:
            points = filter_robust_points(
                points, mad_sigma=cfg.mad_sigma, min_keep=MIN_REGION_POINTS
            )
        z = np.median(points[:, 2])
        table_z = self.coordinates.table_height_m
        if (
            table_z is not None
            and z - table_z >= self.center_min_height_m
            and len(points) >= 20
        ):
            center_xy = _extent_midpoint(xy)
        else:
            center_xy = np.median(points[:, :2], axis=0)
        return points, np.array([*center_xy, z])
