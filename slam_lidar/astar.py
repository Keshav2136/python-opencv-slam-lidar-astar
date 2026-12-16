"""A* pathfinding on an occupancy/cost grid.

OpenCV does the obstacle inflation: ``cv2.dilate`` grows occupied cells
by a safety radius so planned paths keep clearance from walls.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .occupancy import OccupancyGrid

Cell = tuple[int, int]  # (col, row)


@dataclass(frozen=True)
class PathResult:
    cells: list[Cell]
    cost: float
    expanded: int


def inflate(occupied: np.ndarray, radius: int = 1) -> np.ndarray:
    """Grow occupied cells by ``radius`` cells using OpenCV dilation."""
    if radius < 0:
        raise ValueError("radius must be >= 0")
    mask = occupied.astype(np.uint8)
    if radius == 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask, kernel).astype(bool)


def cost_grid(grid: OccupancyGrid, inflation_radius: int = 1,
              unknown_cost: float = 3.0) -> np.ndarray:
    """Per-cell entry cost; ``inf`` means blocked.

    Known-free costs 1, unknown costs more (the planner prefers ground
    the robot has actually seen), occupied/inflated cells are blocked.
    """
    prob = grid.probability()
    cost = np.full(prob.shape, unknown_cost, dtype=np.float64)
    cost[grid.free_mask()] = 1.0
    # Weakly-occupied evidence: expensive but not yet blocked.
    cost[grid.observed & (prob >= 0.35) & (prob <= 0.65)] = 5.0
    cost[inflate(grid.occupied_mask(), inflation_radius)] = np.inf
    return cost


def astar(cost: np.ndarray, start: Cell, goal: Cell,
          diagonal: bool = True) -> PathResult | None:
    """Cheapest path over a cost grid, or None when unreachable.

    Diagonal steps cost sqrt(2) x cell cost and may not cut corners
    between two blocked cells. The octile/Manhattan heuristic is
    admissible because every cell costs at least 1... except cells the
    caller priced below 1, so costs are clamped to >= 1 internally for
    the heuristic to stay honest.
    """
    height, width = cost.shape

    def inside(cell: Cell) -> bool:
        return 0 <= cell[0] < width and 0 <= cell[1] < height

    for name, cell in (("start", start), ("goal", goal)):
        if not inside(cell):
            raise ValueError(f"{name} {cell} is outside the grid")
        if not np.isfinite(cost[cell[1], cell[0]]):
            return None

    def heuristic(cell: Cell) -> float:
        dx, dy = abs(cell[0] - goal[0]), abs(cell[1] - goal[1])
        if diagonal:
            return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)
        return dx + dy

    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diagonal:
        directions += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    open_heap: list[tuple[float, float, Cell]] = [(heuristic(start), 0.0, start)]
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, float] = {start: 0.0}
    expanded = 0

    while open_heap:
        _, g, cell = heapq.heappop(open_heap)
        if g > g_score.get(cell, math.inf):
            continue
        expanded += 1
        if cell == goal:
            cells = [cell]
            while cell in came_from:
                cell = came_from[cell]
                cells.append(cell)
            cells.reverse()
            return PathResult(cells, g, expanded)
        for dx, dy in directions:
            nxt = (cell[0] + dx, cell[1] + dy)
            if not inside(nxt) or not np.isfinite(cost[nxt[1], nxt[0]]):
                continue
            if dx and dy:  # no corner cutting
                if not (np.isfinite(cost[cell[1], nxt[0]])
                        and np.isfinite(cost[nxt[1], cell[0]])):
                    continue
            step = math.hypot(dx, dy) * max(1.0, float(cost[nxt[1], nxt[0]]))
            tentative = g + step
            if tentative < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative
                came_from[nxt] = cell
                heapq.heappush(open_heap,
                               (tentative + heuristic(nxt), tentative, nxt))
    return None
