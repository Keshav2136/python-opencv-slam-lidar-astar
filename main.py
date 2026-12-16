#!/usr/bin/env python3
"""Demo: drive a simulated robot, build a SLAM map, plan an A* path.

Usage:
    python main.py                 # writes output/slam_map.png
    python main.py --seed 3 --no-scan-matching
    python main.py --show          # also open an OpenCV window (needs a display)
"""

from __future__ import annotations

import argparse
import os
import sys

from slam_lidar import (DEFAULT_WAYPOINTS, DEFAULT_WORLD, GridWorld,
                        astar, cost_grid, run_slam)
from slam_lidar.render import render_map, save_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="output/slam_map.png")
    parser.add_argument("--no-scan-matching", action="store_true",
                        help="dead reckoning only, to see the drift")
    parser.add_argument("--show", action="store_true",
                        help="open an OpenCV window with the final map")
    args = parser.parse_args(argv)

    world = GridWorld(DEFAULT_WORLD)
    result = run_slam(world, DEFAULT_WAYPOINTS, seed=args.seed,
                      use_scan_matching=not args.no_scan_matching)
    grid = result.grid
    assert grid is not None

    # Plan on the map the robot built (not the ground-truth world).
    start = grid.cell_of(*DEFAULT_WAYPOINTS[0])
    goal = grid.cell_of(20.5, 11.5)
    # Inflate walls by one 0.25 m cell of safety clearance.
    path = astar(cost_grid(grid, inflation_radius=1), start, goal)

    image = render_map(grid, true_poses=result.true_poses,
                       estimated_poses=result.estimated_poses,
                       path_cells=path.cells if path else None)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_image(args.output, image)

    print(f"steps: {len(result.true_poses)}")
    print(f"map coverage: {grid.coverage():.1%} of cells observed")
    print(f"mean pose error: {result.mean_pose_error:.3f} m")
    print(f"final pose error: {result.final_pose_error:.3f} m")
    if path:
        print(f"A* path: {len(path.cells)} cells, cost {path.cost:.2f}, "
              f"expanded {path.expanded} cells")
    else:
        print("A* path: none found on the built map")
    print(f"map image: {args.output}")

    if args.show:
        import cv2
        cv2.imshow("SLAM map", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0 if path else 1


if __name__ == "__main__":
    sys.exit(main())
