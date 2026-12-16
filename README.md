# Python OpenCV SLAM + LiDAR + A*

A simulated 2D robot that builds a map while it moves (SLAM), using a
simulated LiDAR, and then plans a path across the map it built with A*.
Python, NumPy, and OpenCV. Beginner-to-medium level, no ROS, no real
hardware: the world, the sensor, and the odometry noise are all
simulated so the whole loop runs anywhere.

## What it does

1. **LiDAR simulation** (`slam_lidar/lidar.py`): 72 rays over 360
   degrees, raycast against an ASCII grid world, with optional
   Gaussian range noise.
2. **Occupancy grid mapping** (`slam_lidar/occupancy.py`): a log-odds
   grid at 0.25 m per cell. Ray endpoints add occupied evidence, cells
   a ray passes through add free evidence, each cell updated at most
   once per scan.
3. **SLAM loop** (`slam_lidar/slam.py`): the robot drives a waypoint
   loop. Its pose estimate is predicted from noisy odometry, then
   corrected by correlative scan matching: small pose offsets are
   scored by how well the scan endpoints land on mapped wall surfaces,
   using a signed-distance score field built with OpenCV's
   `cv2.distanceTransform`. Only then is the scan written into the map.
4. **A\* pathfinding** (`slam_lidar/astar.py`): plans over the built
   map, not the ground truth. Known-free cells cost 1, unknown cells
   cost 3 (prefer seen ground), occupied cells are blocked and
   inflated by a safety radius with OpenCV `cv2.dilate`. Diagonal
   moves are allowed but cannot cut corners between walls.
5. **OpenCV rendering** (`slam_lidar/render.py`): the map, true vs
   estimated trajectory, and the A* path drawn with `cv2.polylines` /
   `cv2.circle` / `cv2.putText` and saved as a PNG.

## Run it

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py                  # writes output/slam_map.png
python main.py --seed 42        # different noise
python main.py --no-scan-matching   # dead reckoning only, see the drift
python main.py --show           # also open an OpenCV window (needs a display)
```

`opencv-python-headless` is used so it installs and runs on servers
and containers with no display; `--show` needs a desktop OpenCV build
instead.

Example output:

```text
$ python main.py
steps: 122
map coverage: 75.4% of cells observed
mean pose error: 0.388 m
final pose error: 0.118 m
A* path: 75 cells, cost 86.43, expanded 922 cells
map image: output/slam_map.png
```

In the image, green is the true trajectory, red is the SLAM estimate,
and blue is the A* path planned on the built map. Grey cells were
never observed (including wall interiors, which LiDAR cannot see).

## Tests

```bash
python -m unittest discover -s tests -v
```

15 tests: LiDAR raycasting and endpoints, occupancy updates, A*
optimality / no-path / corner-cutting / inflation, scan matching
recovering an offset pose, a full SLAM run that maps most of the
world and stays localised, scan matching beating dead reckoning
averaged over seeds, and PNG rendering.

## Use it as a library

```python
from slam_lidar import (DEFAULT_WAYPOINTS, DEFAULT_WORLD, GridWorld,
                        astar, cost_grid, run_slam)

world = GridWorld(DEFAULT_WORLD)
result = run_slam(world, DEFAULT_WAYPOINTS, seed=7)
print(result.mean_pose_error, result.grid.coverage())

path = astar(cost_grid(result.grid),
             result.grid.cell_of(3.5, 2.5),
             result.grid.cell_of(20.5, 11.5))
print(len(path.cells), path.cost)
```

Your own world is a list of equal-length strings, `#` for wall and
`.` for free, one character per metre (see `DEFAULT_WORLD` in
`slam_lidar/world.py`). Waypoints are `(x, y)` in metres.

## How the scan matching works

Scoring a candidate pose by "endpoints on occupied cells" is a trap:
it rewards pushing the pose deeper into walls, because endpoints
inside a wall still count as hits, and the estimate walks away. This
project instead scores endpoints against a signed distance to the
wall surface (OpenCV distance transform, in metres): best at the
surface, worse both for pulling endpoints away from walls and for
pushing them inside. Corrections are also kept small (at most 0.1 m /
0.05 rad per step), penalised by size, and only accepted when they
clearly beat the uncorrected pose. Even so, on a single seed scan
matching can roughly tie dead reckoning; averaged over seeds it wins,
which is what the test asserts.

## Honest limits

- Simulation only. No real LiDAR, camera, ROS, or robot; the "world"
  is a static ASCII grid and the robot follows fixed waypoints.
- Teaching-size SLAM: no pose graph, no loop closure, no particle
  filter. The map is built from corrected poses and never revised,
  so early mapping errors stay in the map.
- Map size is known in advance and the start pose is exact.
- Odometry heading is reported with noise each step rather than
  integrated, which is kinder than real wheel odometry.
- A* plans on a grid over the built map; unknown cells are passable
  at extra cost, so a path can cross unobserved space.
- OpenCV is used for the distance transform, obstacle inflation, and
  rendering. There is no camera vision (no feature detection) here;
  the sensor is LiDAR.

## Project layout

```text
main.py                 demo CLI
slam_lidar/
  world.py              ASCII grid world, pose, raycasting
  lidar.py              simulated 2D LiDAR scans
  occupancy.py          log-odds occupancy grid + score field
  slam.py               odometry prediction + scan matching + mapping
  astar.py              A* over a cost grid, OpenCV obstacle inflation
  render.py             OpenCV map/trajectory/path rendering
tests/test_slam_lidar.py
requirements.txt
```
