"""A tiny 2D grid world used to simulate a LiDAR-equipped robot.

Coordinates: ``x`` grows to the right (columns), ``y`` grows downwards
(rows), matching image coordinates so OpenCV rendering needs no flipping.
One grid cell is one metre. Headings are radians, 0 pointing along +x,
positive angles turning towards +y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    theta: float = 0.0

    def moved(self, dx: float, dy: float, dtheta: float) -> "Pose":
        return Pose(self.x + dx, self.y + dy, _wrap_angle(self.theta + dtheta))

    def distance_to(self, other: "Pose") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


class GridWorld:
    """Static world parsed from ASCII rows: ``#`` wall, ``.`` free."""

    def __init__(self, rows: list[str]):
        if not rows or not rows[0]:
            raise ValueError("world needs at least one non-empty row")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all world rows must have the same width")
        unknown = {ch for row in rows for ch in row} - {"#", "."}
        if unknown:
            raise ValueError(f"unknown world characters: {sorted(unknown)}")
        self.rows = list(rows)
        self.height = len(rows)
        self.width = width

    def is_wall_cell(self, col: int, row: int) -> bool:
        if not (0 <= col < self.width and 0 <= row < self.height):
            return True  # outside the world behaves like a wall
        return self.rows[row][col] == "#"

    def is_free_point(self, x: float, y: float) -> bool:
        return not self.is_wall_cell(math.floor(x), math.floor(y))

    def raycast(self, x: float, y: float, angle: float, max_range: float) -> float | None:
        """Distance to the first wall along a ray, or None past max_range.

        Steps in small increments; simple and plenty for a simulated
        sensor, at the cost of sub-step accuracy.
        """
        if max_range <= 0:
            raise ValueError("max_range must be positive")
        step = 0.02
        dx, dy = math.cos(angle), math.sin(angle)
        distance = step
        while distance <= max_range:
            if not self.is_free_point(x + dx * distance, y + dy * distance):
                return distance
            distance += step
        return None


DEFAULT_WORLD = [
    "########################",
    "#......#.......#.......#",
    "#......#.......#...#...#",
    "#......#.......#...#...#",
    "#......................#",
    "#......#.......#####.###",
    "#......#...............#",
    "#..#####.......#.......#",
    "#..............#.......#",
    "#......#####...#...#...#",
    "#......#.......#...#...#",
    "#......#...............#",
    "#......#.......#.......#",
    "########################",
]

# Waypoints (cell centres) forming a loop through the rooms above.
DEFAULT_WAYPOINTS = [
    (3.5, 2.5), (3.5, 8.5), (10.5, 8.5), (10.5, 2.5),
    (19.5, 4.5), (19.5, 11.5), (10.5, 11.5), (3.5, 11.5),
    (3.5, 2.5),
]
