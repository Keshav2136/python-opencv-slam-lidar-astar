import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from slam_lidar import (DEFAULT_WAYPOINTS, DEFAULT_WORLD, GridWorld,
                        OccupancyGrid, Pose, astar, cost_grid, inflate,
                        run_slam, scan_match, simulate_scan)
from slam_lidar.render import render_map, save_image

ROOM = [
    "#####",
    "#...#",
    "#...#",
    "#...#",
    "#####",
]


class TestLidar(unittest.TestCase):
    def test_raycast_hits_wall(self):
        world = GridWorld(ROOM)
        # Centre of the room, wall face 1.5 m away along +x.
        distance = world.raycast(2.5, 2.5, 0.0, max_range=6.0)
        self.assertIsNotNone(distance)
        self.assertAlmostEqual(distance, 1.5, delta=0.05)

    def test_raycast_past_max_range(self):
        world = GridWorld(ROOM)
        self.assertIsNone(world.raycast(2.5, 2.5, 0.0, max_range=1.0))

    def test_scan_endpoints_on_walls(self):
        world = GridWorld(ROOM)
        scan = simulate_scan(world, Pose(2.5, 2.5), num_rays=36)
        hits = scan.endpoints(Pose(2.5, 2.5))
        self.assertTrue(hits)
        for x, y in hits:
            self.assertFalse(world.is_free_point(x, y))

    def test_world_validation(self):
        with self.assertRaises(ValueError):
            GridWorld(["##", "#"])
        with self.assertRaises(ValueError):
            GridWorld(["#x#"])


class TestOccupancy(unittest.TestCase):
    def test_update_marks_free_and_occupied(self):
        world = GridWorld(ROOM)
        grid = OccupancyGrid(world.width, world.height)
        pose = Pose(2.5, 2.5)
        for _ in range(5):
            grid.update(pose, simulate_scan(world, pose, num_rays=72))
        col, row = grid.cell_of(4.1, 2.5)  # just inside the east wall face
        self.assertTrue(grid.occupied_mask()[row, col])   # east wall
        col, row = grid.cell_of(2.5, 2.5)
        self.assertTrue(grid.free_mask()[row, col])       # robot cell area
        # Wall interiors are never observed, so coverage stays below 1.
        self.assertGreater(grid.coverage(), 0.4)

    def test_unknown_stays_unknown(self):
        grid = OccupancyGrid(5, 5)
        self.assertEqual(grid.coverage(), 0.0)
        self.assertFalse(grid.occupied_mask().any())
        self.assertFalse(grid.free_mask().any())


class TestAStar(unittest.TestCase):
    def test_optimal_path_around_wall(self):
        cost = np.ones((3, 5))
        cost[0, 2] = cost[1, 2] = np.inf  # wall with a gap at row 2
        result = astar(cost, (0, 1), (4, 1))
        self.assertIsNotNone(result)
        self.assertEqual(result.cells[0], (0, 1))
        self.assertEqual(result.cells[-1], (4, 1))
        for col, row in result.cells:
            self.assertTrue(np.isfinite(cost[row, col]))

    def test_no_path_when_enclosed(self):
        cost = np.ones((3, 3))
        cost[1, :] = np.inf
        self.assertIsNone(astar(cost, (0, 0), (0, 2)))

    def test_no_corner_cutting(self):
        cost = np.ones((2, 2))
        cost[0, 1] = cost[1, 0] = np.inf
        self.assertIsNone(astar(cost, (0, 0), (1, 1)))

    def test_inflation_blocks_neighbours(self):
        occupied = np.zeros((5, 5), dtype=bool)
        occupied[2, 2] = True
        inflated = inflate(occupied, radius=1)
        self.assertTrue(inflated[2, 2])
        self.assertTrue(inflated[1, 2])
        self.assertFalse(inflated[0, 0])

    def test_unknown_cells_cost_more_than_free(self):
        grid = OccupancyGrid(5, 5)
        grid.log_odds[0, 0] = -4.0
        grid.observed[0, 0] = True
        cost = cost_grid(grid, inflation_radius=0)
        self.assertLess(cost[0, 0], cost[4, 4])


class TestSlam(unittest.TestCase):
    def test_scan_match_recovers_offset(self):
        world = GridWorld(DEFAULT_WORLD)
        grid = OccupancyGrid(world.width, world.height)
        true_pose = Pose(10.5, 8.5, 0.0)
        for _ in range(8):  # build a confident local map first
            grid.update(true_pose, simulate_scan(world, true_pose))
        scan = simulate_scan(world, true_pose)
        drifted = true_pose.moved(0.3, -0.2, 0.0)
        corrected = scan_match(grid, drifted, scan)
        self.assertLess(corrected.distance_to(true_pose),
                        drifted.distance_to(true_pose))

    def test_full_run_maps_and_stays_localised(self):
        world = GridWorld(DEFAULT_WORLD)
        result = run_slam(world, DEFAULT_WAYPOINTS, seed=7)
        self.assertGreater(result.grid.coverage(), 0.6)
        self.assertLess(result.mean_pose_error, 0.5)
        # A* can plan across the built map.
        path = astar(cost_grid(result.grid),
                     result.grid.cell_of(3.5, 2.5),
                     result.grid.cell_of(20.5, 11.5))
        self.assertIsNotNone(path)

    def test_scan_matching_beats_dead_reckoning(self):
        # Averaged over seeds: on any single run the two can tie.
        world = GridWorld(DEFAULT_WORLD)
        matched = [run_slam(world, DEFAULT_WAYPOINTS, seed=seed,
                            use_scan_matching=True).mean_pose_error
                   for seed in (1, 7, 42)]
        dead = [run_slam(world, DEFAULT_WAYPOINTS, seed=seed,
                         use_scan_matching=False).mean_pose_error
                for seed in (1, 7, 42)]
        self.assertLess(sum(matched) / len(matched),
                        sum(dead) / len(dead))


class TestRender(unittest.TestCase):
    def test_render_and_save_png(self):
        world = GridWorld(ROOM)
        grid = OccupancyGrid(world.width, world.height)
        pose = Pose(2.5, 2.5)
        grid.update(pose, simulate_scan(world, pose))
        image = render_map(grid, scale=2, true_poses=[pose, Pose(3.5, 2.5)],
                           path_cells=[(1, 1), (2, 2), (3, 3)])
        self.assertEqual(image.shape,
                         (grid.height * 2, grid.width * 2, 3))
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "map.png")
            save_image(out, image)
            self.assertGreater(os.path.getsize(out), 0)


if __name__ == "__main__":
    unittest.main()
