"""
D* Lite — Dynamic A* (Lite version)
=====================================
D* Lite is a REPLANNING algorithm — it plans a path, and then
EFFICIENTLY UPDATES the plan when the environment changes
(new obstacles discovered, map updates in SLAM).

Key Idea
---------
Unlike A* (which replans from scratch every time the map changes),
D* Lite REPAIRS the existing plan incrementally.
Only nodes affected by the change are updated — much faster.

Used in:
  - SLAM: robot is navigating and its map is updating live
  - ADAS: sudden obstacle appears (pedestrian, car braking)
  - Mars rover planning (original D* was used on Spirit/Opportunity)

How it's different from A*
----------------------------
  A*       : plans once, searches start→goal
  D* Lite  : searches goal→start (backward), then
             as robot moves and map updates, efficiently repairs the path

Core data structures
---------------------
  rhs(s) : one-step lookahead cost (best known)
  g(s)   : current cost estimate
  If g(s) ≠ rhs(s), node is "inconsistent" → needs to be in the queue

Author: Akshay
"""

import heapq
import math


class DStarLite:
    """
    D* Lite on a 2-D grid.

    grid  : 2-D list.  0 = free, 1 = obstacle.
    start : (row, col)
    goal  : (row, col)
    """

    INF = float('inf')

    def __init__(self, grid, start, goal):
        self.grid  = [row[:] for row in grid]   # copy — we'll modify dynamically
        self.rows  = len(grid)
        self.cols  = len(grid[0])
        self.start = start
        self.goal  = goal
        self.robot = start   # current robot position (moves along path)

        self.DIRS = [(-1,0),(1,0),(0,-1),(0,1)]

        self.km = 0   # key modifier (accumulates as robot moves)

        # g[s]   : current cost estimate (goal → s)
        # rhs[s] : one-step lookahead cost
        self.g   = {s: self.INF for s in self._all_cells()}
        self.rhs = {s: self.INF for s in self._all_cells()}
        self.rhs[goal] = 0

        # Priority queue: list of (key, node)
        self._heap = []
        self._heap_set = {}   # node → key currently in heap
        self._push(goal, self._calc_key(goal))

    # ── INTERNAL ──────────────────────────────────────────────────────────────

    def _all_cells(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def _heuristic(self, a, b):
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    def _calc_key(self, s):
        g_rhs = min(self.g[s], self.rhs[s])
        return (g_rhs + self._heuristic(self.robot, s) + self.km,
                g_rhs)

    def _push(self, node, key):
        heapq.heappush(self._heap, (key, node))
        self._heap_set[node] = key

    def _pop(self):
        while self._heap:
            key, node = heapq.heappop(self._heap)
            if self._heap_set.get(node) == key:
                del self._heap_set[node]
                return key, node
        return None, None

    def _top_key(self):
        while self._heap:
            key, node = self._heap[0]
            if self._heap_set.get(node) == key:
                return key
            heapq.heappop(self._heap)
        return (self.INF, self.INF)

    def _cost(self, a, b):
        """Edge cost between adjacent cells. INF if obstacle."""
        r, c = b
        if self.grid[r][c] == 1:
            return self.INF
        return 1.0

    def _neighbours(self, s):
        r, c = s
        result = []
        for dr, dc in self.DIRS:
            nr, nc = r+dr, c+dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                result.append((nr, nc))
        return result

    def _update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min(
                self._cost(u, s) + self.g[s]
                for s in self._neighbours(u)
            )
        if u in self._heap_set:
            del self._heap_set[u]   # mark as stale
        if self.g[u] != self.rhs[u]:
            self._push(u, self._calc_key(u))

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def compute_shortest_path(self):
        """Run the main D* Lite computation loop."""
        start = self.robot
        while (self._top_key() < self._calc_key(start)
               or self.rhs[start] != self.g[start]):

            k_old, u = self._pop()
            if u is None:
                break

            k_new = self._calc_key(u)

            if k_old < k_new:
                # Key has changed — re-insert with new key
                self._push(u, k_new)
            elif self.g[u] > self.rhs[u]:
                # Overconsistent: g too high → lower it
                self.g[u] = self.rhs[u]
                for s in self._neighbours(u):
                    self._update_vertex(s)
            else:
                # Underconsistent: g too low → raise it
                self.g[u] = self.INF
                self._update_vertex(u)
                for s in self._neighbours(u):
                    self._update_vertex(s)

    def get_path(self):
        """Extract current best path from robot position to goal."""
        path = [self.robot]
        current = self.robot
        visited = {current}

        while current != self.goal:
            neighbours = self._neighbours(current)
            best = None
            best_cost = self.INF
            for n in neighbours:
                c = self._cost(current, n) + self.g[n]
                if c < best_cost:
                    best_cost = c
                    best = n
            if best is None or best in visited:
                return []   # no path
            path.append(best)
            visited.add(best)
            current = best

        return path

    def update_obstacle(self, cell, is_obstacle: bool):
        """
        Dynamically add or remove an obstacle.
        Call this when the robot discovers a new obstacle in SLAM.
        Then call compute_shortest_path() again to repair the plan.
        """
        r, c = cell
        old_val = self.grid[r][c]
        new_val = 1 if is_obstacle else 0
        if old_val == new_val:
            return

        self.grid[r][c] = new_val
        # Update all affected edges (the cell and its neighbours)
        self._update_vertex(cell)
        for n in self._neighbours(cell):
            self._update_vertex(n)

    def move_robot(self, new_pos):
        """Move the robot to the next position on the path."""
        old = self.robot
        self.robot = new_pos
        # km accumulates the heuristic of robot movement
        self.km += self._heuristic(old, new_pos)


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

def print_state(grid, path, robot, goal, known_obstacles=None):
    path_set = set(map(tuple, path[1:-1]))  # exclude robot and goal
    obs_set  = set(known_obstacles) if known_obstacles else set()
    for r in range(len(grid)):
        row = "  "
        for c in range(len(grid[0])):
            pos = (r, c)
            if pos == robot:          row += " R"
            elif pos == goal:         row += " G"
            elif pos in path_set:     row += " *"
            elif grid[r][c] == 1:     row += " █"
            else:                     row += " ."
        print(row)
    print()


if __name__ == "__main__":

    print("=" * 60)
    print("EXAMPLE 1 — D* Lite: Initial Path Planning")
    print("=" * 60)

    grid = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    START = (0, 0)
    GOAL  = (6, 6)

    planner = DStarLite(grid, START, GOAL)
    planner.compute_shortest_path()

    path = planner.get_path()
    print(f"  Initial path: {path}")
    print(f"  Path length : {len(path)-1} steps\n")
    print_state(grid, path, START, GOAL)

    print("=" * 60)
    print("EXAMPLE 2 — Robot moves 2 steps, then obstacle appears!")
    print("=" * 60)
    print("  Simulating SLAM: robot moves, then detects new obstacle at (2,3)")
    print()

    # Robot moves 2 steps along the path
    planner.move_robot(path[1])
    planner.move_robot(path[2])
    robot_pos = path[2]
    print(f"  Robot moved to: {robot_pos}")

    # Suddenly discovers a new obstacle
    new_obs = (3, 3)
    print(f"  NEW OBSTACLE detected at {new_obs}  ← map update!")
    planner.update_obstacle(new_obs, is_obstacle=True)
    planner.compute_shortest_path()   # REPAIR the plan — much faster than full replan

    new_path = planner.get_path()
    print(f"  Replanned path: {new_path}")
    print(f"  New path length: {len(new_path)-1} steps\n")

    # Show updated grid
    updated_grid = [row[:] for row in grid]
    updated_grid[new_obs[0]][new_obs[1]] = 1
    print_state(updated_grid, new_path, robot_pos, GOAL)

    print("=" * 60)
    print("EXAMPLE 3 — Why D* Lite over A* in SLAM?")
    print("=" * 60)
    print("""
  A* approach (naive):
    - Robot moves, discovers obstacle
    - Discard entire plan
    - Run A* from scratch every time
    - Cost: O((V+E) log V) per update

  D* Lite approach:
    - Robot moves, discovers obstacle
    - Only update AFFECTED nodes (local repair)
    - Cost per update: proportional to CHANGE SIZE, not map size
    - For a 1000x1000 map with a small local change:
        A*      → processes ~1,000,000 nodes
        D* Lite → processes ~dozens of affected nodes

  Real-world use:
    - NASA Mars rovers (Spirit, Opportunity) used D* for replanning
    - ROS's move_base can use D* Lite for dynamic replanning
    - ADAS systems use it when LiDAR suddenly detects a new object
    """)
