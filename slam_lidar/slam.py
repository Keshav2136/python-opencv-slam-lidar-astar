"""The SLAM loop: odometry prediction + scan-match correction + mapping.

This is deliberately a teaching-size SLAM, not a pose-graph system:
each step the estimated pose is predicted from noisy odometry, then
corrected by searching small pose offsets for the one whose LiDAR
endpoints best land on already-mapped walls (correlative scan
matching), and only then is the scan written into the map.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .lidar import Scan, simulate_scan
from .occupancy import OccupancyGrid
from .world import GridWorld, Pose


def scan_match(grid: OccupancyGrid, pose: Pose, scan: Scan,
               max_shift: float = 0.1, shift_step: float = 0.025,
               max_turn: float = 0.05, turn_step: float = 0.025,
               prior_weight: float = 3.0, margin: float = 0.2) -> Pose:
    """Best nearby pose by endpoint score; unchanged if nothing helps.

    Candidate offsets are scored against the grid's signed-distance
    score field (vectorised with NumPy), with a small penalty on the
    offset size so ties stay near the odometry prediction, and a
    candidate must beat the uncorrected pose by a margin before it is
    accepted. Without the margin and penalty, spurious alignments in
    a sparse early map walk the estimate away step by step.
    """
    import numpy as np

    hits = [(angle, dist) for angle, dist in zip(scan.angles, scan.ranges)
            if dist is not None]
    if not hits:
        return pose
    angles = np.array([pose.theta + a for a, _ in hits])
    ranges = np.array([d for _, d in hits])
    local = np.stack([ranges * np.cos(angles), ranges * np.sin(angles)],
                     axis=1)  # endpoints relative to the robot, heading applied
    field = grid.score_field()
    shifts = np.array(_frange(-max_shift, max_shift, shift_step))
    dx_grid, dy_grid = np.meshgrid(shifts, shifts)
    offsets = np.stack([dx_grid.ravel(), dy_grid.ravel()], axis=1)
    prior = prior_weight * (offsets ** 2).sum(axis=1)

    def total_score(dtheta: float) -> np.ndarray:
        cos_t, sin_t = math.cos(dtheta), math.sin(dtheta)
        rotated = np.stack([local[:, 0] * cos_t - local[:, 1] * sin_t,
                            local[:, 0] * sin_t + local[:, 1] * cos_t],
                           axis=1)
        points = (np.array([pose.x, pose.y]) + offsets[:, None, :]
                  + rotated[None, :, :])          # (candidates, hits, 2)
        cols = np.floor(points[:, :, 0] / grid.resolution).astype(int)
        rows = np.floor(points[:, :, 1] / grid.resolution).astype(int)
        inside = ((cols >= 0) & (cols < grid.width)
                  & (rows >= 0) & (rows < grid.height))
        safe_cols = np.clip(cols, 0, grid.width - 1)
        safe_rows = np.clip(rows, 0, grid.height - 1)
        scores = np.where(inside, field[safe_rows, safe_cols], -1.0)
        return scores.sum(axis=1) - prior - 5.0 * dtheta * dtheta

    base = float(total_score(0.0)[np.argmin((offsets ** 2).sum(axis=1))])
    best_pose, best_score = pose, base
    for dtheta in _frange(-max_turn, max_turn, turn_step):
        scores = total_score(dtheta)
        index = int(np.argmax(scores))
        if scores[index] > best_score:
            dx, dy = offsets[index]
            best_pose = pose.moved(float(dx), float(dy), dtheta)
            best_score = float(scores[index])
    # Only accept a correction that clearly beats doing nothing.
    return best_pose if best_score > base + margin else pose


def _frange(low: float, high: float, step: float) -> list[float]:
    values, value = [], low
    while value <= high + 1e-9:
        values.append(round(value, 10))
        value += step
    return values


@dataclass
class SlamResult:
    true_poses: list[Pose] = field(default_factory=list)
    estimated_poses: list[Pose] = field(default_factory=list)
    grid: OccupancyGrid | None = None

    @property
    def final_pose_error(self) -> float:
        if not self.true_poses:
            return 0.0
        return self.true_poses[-1].distance_to(self.estimated_poses[-1])

    @property
    def mean_pose_error(self) -> float:
        if not self.true_poses:
            return 0.0
        return sum(t.distance_to(e) for t, e
                   in zip(self.true_poses, self.estimated_poses)) / len(self.true_poses)


def run_slam(world: GridWorld, waypoints: list[tuple[float, float]],
             seed: int = 7, step_size: float = 0.5,
             odometry_noise: float = 0.05, lidar_noise: float = 0.02,
             num_rays: int = 72, max_range: float = 6.0,
             use_scan_matching: bool = True) -> SlamResult:
    """Drive the robot along waypoints while building a map.

    Ground truth moves exactly; odometry reported to the estimator has
    Gaussian noise, so without scan matching the estimate drifts.
    """
    if len(waypoints) < 2:
        raise ValueError("need at least two waypoints")
    rng = random.Random(seed)
    grid = OccupancyGrid(world.width, world.height)
    true_pose = Pose(waypoints[0][0], waypoints[0][1], 0.0)
    estimated = true_pose
    result = SlamResult(grid=grid)

    def observe() -> None:
        nonlocal estimated
        scan = simulate_scan(world, true_pose, num_rays, max_range,
                             lidar_noise, rng)
        if use_scan_matching and grid.observed.any():
            estimated = scan_match(grid, estimated, scan)
        grid.update(estimated, scan)
        result.true_poses.append(true_pose)
        result.estimated_poses.append(estimated)

    observe()
    for target_x, target_y in waypoints[1:]:
        while true_pose.distance_to(Pose(target_x, target_y)) > 1e-9:
            dx, dy = target_x - true_pose.x, target_y - true_pose.y
            dist = math.hypot(dx, dy)
            step = min(step_size, dist)
            move_x, move_y = dx / dist * step, dy / dist * step
            heading = math.atan2(dy, dx)
            true_pose = Pose(true_pose.x + move_x, true_pose.y + move_y, heading)
            # Noisy odometry: the estimator sees a slightly wrong motion.
            estimated = Pose(
                estimated.x + move_x + rng.gauss(0.0, odometry_noise),
                estimated.y + move_y + rng.gauss(0.0, odometry_noise),
                heading + rng.gauss(0.0, odometry_noise),
            )
            observe()
    return result
