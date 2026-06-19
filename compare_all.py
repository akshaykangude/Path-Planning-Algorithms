"""
Algorithm Comparison — All Planners on the Same Problem
=========================================================
Run this file to see Dijkstra, A*, BFS, DFS, D* Lite, and APF
all solve the same grid problem and compare results.

Usage:
    python compare_all.py

Author: Akshay
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from algorithms.dijkstra       import dijkstra_grid
from algorithms.astar          import astar_grid, heuristic_manhattan, heuristic_euclidean
from algorithms.bfs_dfs        import bfs_grid, dfs_grid
from algorithms.dstar_lite     import DStarLite
from algorithms.potential_field import potential_field_plan

import time


# ─── SHARED TEST SCENARIO ──────────────────────────────────────────────────────

GRID = [
    [0,0,0,1,0,0,0,0,0,0],
    [0,1,0,1,0,1,1,1,1,0],
    [0,1,0,0,0,0,0,0,1,0],
    [0,1,1,1,1,1,1,0,1,0],
    [0,0,0,0,0,0,1,0,0,0],
    [1,1,1,1,0,0,1,1,1,0],
    [0,0,0,1,0,0,0,0,0,0],
    [0,1,0,1,1,1,1,1,0,1],
    [0,1,0,0,0,0,0,1,0,0],
    [0,0,0,1,1,1,0,0,0,0],
]
START = (0, 0)
GOAL  = (9, 9)

# For APF: convert obstacle grid cells to point obstacles
OBSTACLES_APF = [
    (c * 10 + 5, r * 10 + 5)
    for r in range(len(GRID))
    for c in range(len(GRID[0]))
    if GRID[r][c] == 1
]


def path_length_grid(path):
    """Count steps (grid path)."""
    return len(path) - 1 if path else 0


def benchmark(name, fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = (time.perf_counter() - t0) * 1000
    return result, elapsed


def print_grid_path(grid, path, start, goal):
    path_set = set(map(tuple, path))
    for r, row in enumerate(grid):
        line = "  "
        for c, cell in enumerate(row):
            pos = (r, c)
            if pos == start:       line += " S"
            elif pos == goal:      line += " G"
            elif pos in path_set:  line += " *"
            elif cell == 1:        line += " █"
            else:                  line += " ."
        print(line)


# ─── RUN ALL ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 65)
    print("  PATH PLANNING ALGORITHM COMPARISON")
    print("  Same 10×10 maze, Start=(0,0), Goal=(9,9)")
    print("=" * 65)

    results = {}

    # BFS
    (bfs_path, bfs_vis), bfs_time = benchmark(
        "BFS", bfs_grid, GRID, START, GOAL)
    results["BFS"] = (bfs_path, bfs_vis, bfs_time, "Unweighted shortest")

    # DFS
    (dfs_path, dfs_vis), dfs_time = benchmark(
        "DFS", dfs_grid, GRID, START, GOAL)
    results["DFS"] = (dfs_path, dfs_vis, dfs_time, "Not optimal, fast")

    # Dijkstra
    (dijk_path, dijk_cost, dijk_vis), dijk_time = benchmark(
        "Dijkstra", dijkstra_grid, GRID, START, GOAL)
    results["Dijkstra"] = (dijk_path, dijk_vis, dijk_time, "Optimal, uniform cost")

    # A* Manhattan
    (astar4_path, astar4_cost, astar4_vis), astar4_time = benchmark(
        "A* (Manhattan)", astar_grid, GRID, START, GOAL,
        heuristic=heuristic_manhattan, allow_diagonal=False)
    results["A* (4-dir)"] = (astar4_path, astar4_vis, astar4_time, "Optimal, guided")

    # A* Euclidean 8-dir
    (astar8_path, astar8_cost, astar8_vis), astar8_time = benchmark(
        "A* (Euclidean 8)", astar_grid, GRID, START, GOAL,
        heuristic=heuristic_euclidean, allow_diagonal=True)
    results["A* (8-dir)"] = (astar8_path, astar8_vis, astar8_time, "Optimal, diagonal")

    # D* Lite
    def run_dstar():
        planner = DStarLite(GRID, START, GOAL)
        planner.compute_shortest_path()
        path = planner.get_path()
        return path, [], 0  # visited_order not tracked in D* Lite
    (dstar_path, _, _), dstar_time = benchmark("D* Lite", run_dstar)
    results["D* Lite"] = (dstar_path, [], dstar_time, "Dynamic replanning")

    # ── TABLE ─────────────────────────────────────────────────────────────────
    print()
    print(f"  {'Algorithm':<18} {'Steps':>6} {'Explored':>9} {'Time(ms)':>9}  Note")
    print("  " + "-" * 60)

    for name, (path, vis, t, note) in results.items():
        steps    = path_length_grid(path)
        explored = len(vis) if vis else "—"
        print(f"  {name:<18} {steps:>6} {str(explored):>9} {t:>8.3f}  {note}")

    # ── VISUAL PATH OUTPUT ─────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  A* (4-dir) PATH on grid:")
    print("=" * 65)
    print_grid_path(GRID, astar4_path, START, GOAL)

    print()
    print("=" * 65)
    print("  SUMMARY: WHICH ALGORITHM TO USE WHEN?")
    print("=" * 65)
    print("""
  ┌─────────────────┬──────────────┬────────────────────────────────┐
  │ Algorithm       │ Optimal?     │ Best Use Case                  │
  ├─────────────────┼──────────────┼────────────────────────────────┤
  │ BFS             │ Yes*         │ Unweighted grids, simple maps  │
  │ DFS             │ No           │ Connectivity check, maze gen   │
  │ Dijkstra        │ Yes          │ Weighted graphs, road networks │
  │ A* (Manhattan)  │ Yes          │ Grid maps, SLAM costmaps       │
  │ A* (Euclidean)  │ Yes          │ 8-dir grids, smoother paths    │
  │ RRT             │ No           │ Continuous space, robot arms   │
  │ RRT*            │ Asymptotic   │ High-DOF arms, ADAS traject.   │
  │ D* Lite         │ Yes          │ SLAM (map changes, replan)     │
  │ Potential Field │ No           │ Real-time local avoidance      │
  └─────────────────┴──────────────┴────────────────────────────────┘
  * BFS optimal only for unweighted (all edges cost = 1)

  SLAM PIPELINE (typical):
    Global: A* or D* Lite on occupancy grid costmap
    Local:  DWA (Dynamic Window) or APF for real-time avoidance
    ROS:    move_base → global_planner (A*) + local_planner (DWA)

  ADAS PIPELINE (typical):
    Route:  Dijkstra on road network graph
    Lane:   A* on lane-level HD map
    React:  APF or MPC for immediate obstacle response (<50ms)
    Replan: D* Lite when new obstacle blocks route
  """)
