"""OpenCV rendering of the built map, trajectories, and planned path."""

from __future__ import annotations

import numpy as np
import cv2

from .occupancy import OccupancyGrid
from .world import Pose

# BGR colours.
UNKNOWN = (90, 90, 90)
FREE = (240, 240, 240)
OCCUPIED = (30, 30, 30)
TRUE_TRAJ = (0, 170, 0)
EST_TRAJ = (0, 0, 220)
PATH = (220, 140, 0)
START = (0, 200, 200)
GOAL = (200, 0, 200)


def render_map(grid: OccupancyGrid, scale: int = 8,
               true_poses: list[Pose] | None = None,
               estimated_poses: list[Pose] | None = None,
               path_cells: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Return a BGR image of the occupancy grid with overlays."""
    image = np.empty((grid.height, grid.width, 3), dtype=np.uint8)
    image[:] = UNKNOWN
    image[grid.free_mask()] = FREE
    image[grid.occupied_mask()] = OCCUPIED
    image = cv2.resize(image, (grid.width * scale, grid.height * scale),
                       interpolation=cv2.INTER_NEAREST)

    def px(x: float, y: float) -> tuple[int, int]:
        # x, y in metres; scale is pixels per grid cell.
        return (int(x / grid.resolution * scale),
                int(y / grid.resolution * scale))

    for poses, colour in ((true_poses, TRUE_TRAJ),
                          (estimated_poses, EST_TRAJ)):
        if poses and len(poses) > 1:
            points = np.array([px(p.x, p.y) for p in poses], dtype=np.int32)
            cv2.polylines(image, [points], False, colour, 2, cv2.LINE_AA)

    if path_cells:
        points = np.array(
            [px((c + 0.5) * grid.resolution, (r + 0.5) * grid.resolution)
             for c, r in path_cells], dtype=np.int32)
        cv2.polylines(image, [points], False, PATH, 3, cv2.LINE_AA)
        cv2.circle(image, tuple(points[0]), 7, START, -1)
        cv2.circle(image, tuple(points[-1]), 7, GOAL, -1)

    cv2.putText(image, "green=true  red=estimated  blue=A* path",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2,
                cv2.LINE_AA)
    return image


def save_image(path: str, image: np.ndarray) -> None:
    if not cv2.imwrite(path, image):
        raise OSError(f"could not write image to {path}")
