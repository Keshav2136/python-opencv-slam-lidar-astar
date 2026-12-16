"""Log-odds occupancy grid mapping.

Each cell stores log-odds ``l = log(p / (1 - p))`` of being occupied.
A LiDAR hit adds ``L_OCC``, cells a ray passes through add ``L_FREE``,
so repeated evidence accumulates and single noisy readings do not
flip the map. Unknown cells sit at 0 (p = 0.5). Each cell is updated
at most once per scan, however many rays cross it, so free evidence
cannot saturate a cell just because many rays sampled it.

The grid covers ``width`` x ``height`` metres at ``resolution`` metres
per cell (0.25 m by default: fine enough for scan matching to correct
pose drift smaller than a world cell).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .lidar import Scan
from .world import Pose

L_OCC = 0.85
L_FREE = -0.35
L_MIN, L_MAX = -4.0, 4.0


class OccupancyGrid:
    def __init__(self, width: float, height: float,
                 resolution: float = 0.25):
        if width <= 0 or height <= 0 or resolution <= 0:
            raise ValueError("grid size and resolution must be positive")
        self.width_m = width
        self.height_m = height
        self.resolution = resolution
        self.width = math.ceil(width / resolution)    # columns
        self.height = math.ceil(height / resolution)  # rows
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float64)
        self.observed = np.zeros((self.height, self.width), dtype=bool)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """(col, row) of the cell containing a point in metres."""
        return (math.floor(x / self.resolution),
                math.floor(y / self.resolution))

    def _add(self, col: int, row: int, delta: float) -> None:
        if 0 <= col < self.width and 0 <= row < self.height:
            value = self.log_odds[row, col] + delta
            self.log_odds[row, col] = min(L_MAX, max(L_MIN, value))
            self.observed[row, col] = True

    def update(self, pose: Pose, scan: Scan) -> None:
        free_cells: set[tuple[int, int]] = set()
        occupied_cells: set[tuple[int, int]] = set()
        for angle, distance in zip(scan.angles, scan.ranges):
            heading = pose.theta + angle
            reach = distance if distance is not None else scan.max_range
            # Sample cells along the ray (stop short of the hit).
            steps = max(1, int(reach / (self.resolution / 2)))
            for s in range(1, steps):
                d = reach * s / steps
                if distance is not None and d >= distance - 0.1:
                    break
                free_cells.add(self.cell_of(
                    pose.x + d * math.cos(heading),
                    pose.y + d * math.sin(heading)))
            if distance is not None:
                occupied_cells.add(self.cell_of(
                    pose.x + distance * math.cos(heading),
                    pose.y + distance * math.sin(heading)))
        for col, row in occupied_cells:
            self._add(col, row, L_OCC)
        for col, row in free_cells - occupied_cells:
            self._add(col, row, L_FREE)

    def probability(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def occupied_mask(self, threshold: float = 0.65) -> np.ndarray:
        return self.observed & (self.probability() > threshold)

    def free_mask(self, threshold: float = 0.35) -> np.ndarray:
        return self.observed & (self.probability() < threshold)

    def coverage(self) -> float:
        """Fraction of cells observed at least once."""
        return float(self.observed.mean())

    def score_field(self) -> np.ndarray:
        """Per-cell scan-matching score from a signed distance transform.

        OpenCV's ``distanceTransform`` gives, for every cell, the
        distance to the nearest occupied cell and to the nearest
        non-occupied cell. Their difference (scaled to metres) is a
        signed distance to the wall surface: slightly negative inside
        a boundary wall cell, slightly positive in the free cell
        beside it, more negative deeper inside a wall. A LiDAR
        endpoint should land on the surface, so the score is
        ``-min(|signed distance|, 1)``: best near the surface, worse
        both for pulling endpoints away from walls and for pushing
        them deep inside walls. That second penalty matters: scoring
        only "endpoint on occupied cell" rewards shoving the pose
        into walls. Unknown cells score -0.4, between surface and
        clearly wrong.
        """
        occupied = self.occupied_mask()
        if not occupied.any():
            return np.full((self.height, self.width), -0.4)
        dist_out = cv2.distanceTransform(
            (~occupied).astype(np.uint8), cv2.DIST_L2, 5)
        dist_in = cv2.distanceTransform(
            occupied.astype(np.uint8), cv2.DIST_L2, 5)
        signed_m = (dist_out - dist_in) * self.resolution
        score = -np.minimum(np.abs(signed_m), 1.0)
        score[~self.observed] = -0.4
        return score

    def endpoint_score(self, pose: Pose, scan: Scan) -> float:
        """How well a scan fits the map at a pose (for scan matching).

        Sum of :meth:`score_field` over all endpoints; higher is a
        better alignment.
        """
        field = self.score_field()
        score = 0.0
        for x, y in scan.endpoints(pose):
            col, row = self.cell_of(x, y)
            if 0 <= col < self.width and 0 <= row < self.height:
                score += float(field[row, col])
            else:
                score -= 1.0
        return score
