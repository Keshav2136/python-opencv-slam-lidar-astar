"""Simulated 2D LiDAR: a fan of range readings around the robot."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .world import GridWorld, Pose


@dataclass(frozen=True)
class Scan:
    """One LiDAR sweep. ``ranges[i]`` is None when nothing was hit."""

    angles: tuple[float, ...]      # relative to the robot heading
    ranges: tuple[float | None, ...]
    max_range: float

    def endpoints(self, pose: Pose) -> list[tuple[float, float]]:
        """World coordinates of every hit, given a robot pose."""
        points = []
        for angle, distance in zip(self.angles, self.ranges):
            if distance is None:
                continue
            heading = pose.theta + angle
            points.append((pose.x + distance * math.cos(heading),
                           pose.y + distance * math.sin(heading)))
        return points


def simulate_scan(
    world: GridWorld,
    pose: Pose,
    num_rays: int = 72,
    max_range: float = 6.0,
    noise_std: float = 0.0,
    rng: random.Random | None = None,
) -> Scan:
    if num_rays < 4:
        raise ValueError("num_rays must be at least 4")
    rng = rng or random.Random()
    angles, ranges = [], []
    for i in range(num_rays):
        angle = 2.0 * math.pi * i / num_rays
        distance = world.raycast(pose.x, pose.y, pose.theta + angle, max_range)
        if distance is not None and noise_std > 0:
            distance = max(0.05, distance + rng.gauss(0.0, noise_std))
            if distance > max_range:
                distance = None
        angles.append(angle)
        ranges.append(distance)
    return Scan(tuple(angles), tuple(ranges), max_range)
