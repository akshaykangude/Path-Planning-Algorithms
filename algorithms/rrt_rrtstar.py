"""
RRT & RRT* — Rapidly-exploring Random Trees
=============================================
Sampling-based planners that work in CONTINUOUS space without
needing a grid. Critical for robot arm planning and ADAS.

RRT (Rapidly-exploring Random Tree)
------------------------------------
1. Sample a random point in free space
2. Find nearest node in the tree
3. Extend toward the random point by step_size
4. If no collision → add new node to tree
5. Repeat until goal is reached

Used in:
  - Robot arm motion planning (avoids configuration-space obstacles)
  - ADAS: path planning in continuous road space
  - Drone trajectory planning

RRT* (RRT Star) — Asymptotically Optimal
------------------------------------------
RRT* adds two improvements over RRT:
  1. REWIRING: When adding a new node, check nearby nodes — can we
     reach them cheaper via the new node? If yes, rewire.
  2. Near-node selection: Choose best parent among nearby nodes,
     not just the nearest.
→ As iterations → ∞, RRT* converges to OPTIMAL path.
→ RRT does NOT converge to optimal.

Author: Akshay
"""

import math
import random
from dataclasses import dataclass, field


# ─── NODE ──────────────────────────────────────────────────────────────────────

@dataclass
class Node:
    x: float
    y: float
    parent: 'Node' = field(default=None, repr=False)
    cost: float = 0.0      # total cost from root to this node (RRT* uses this)

    def distance_to(self, other: 'Node') -> float:
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


# ─── OBSTACLE CHECK ────────────────────────────────────────────────────────────

def segment_intersects_rect(x1, y1, x2, y2, rect):
    """Check if line segment (x1,y1)→(x2,y2) intersects axis-aligned rect."""
    rx, ry, rw, rh = rect
    # Sample points along the segment
    dx, dy = x2 - x1, y2 - y1
    steps = max(int(math.sqrt(dx*dx + dy*dy) / 2), 10)
    for i in range(steps + 1):
        t = i / steps
        px, py = x1 + t * dx, y1 + t * dy
        if rx <= px <= rx + rw and ry <= py <= ry + rh:
            return True
    return False

def in_obstacle(x, y, obstacles):
    for (rx, ry, rw, rh) in obstacles:
        if rx <= x <= rx + rw and ry <= y <= ry + rh:
            return True
    return False

def path_clear(n1: Node, n2: Node, obstacles):
    for obs in obstacles:
        if segment_intersects_rect(n1.x, n1.y, n2.x, n2.y, obs):
            return False
    return True


# ─── RRT ───────────────────────────────────────────────────────────────────────

def rrt(start: tuple, goal: tuple, obstacles: list,
        space=(0, 0, 100, 100),
        step_size: float = 5.0,
        goal_radius: float = 5.0,
        max_iter: int = 3000,
        goal_sample_rate: float = 0.1,
        seed: int = 42):
    """
    RRT planner in continuous 2-D space.

    Parameters
    ----------
    start, goal   : (x, y) tuples
    obstacles     : list of (x, y, width, height) axis-aligned rectangles
    space         : (x_min, y_min, x_max, y_max) bounding box
    step_size     : how far to extend toward each sample
    goal_radius   : how close we need to get to declare success
    max_iter      : iteration limit
    goal_sample_rate : probability of sampling the goal directly (biases tree)
    seed          : random seed for reproducibility

    Returns
    -------
    path   : list of (x, y) from start → goal  (empty if failed)
    nodes  : all nodes in the tree (for visualisation)
    edges  : list of (parent, child) Node pairs (for drawing the tree)
    """
    random.seed(seed)
    x_min, y_min, x_max, y_max = space

    root = Node(*start)
    goal_node = Node(*goal)
    nodes = [root]
    edges = []

    for iteration in range(max_iter):
        # ── SAMPLE ──────────────────────────────────────────────────────────
        if random.random() < goal_sample_rate:
            sample = goal_node                   # bias toward goal
        else:
            sx = random.uniform(x_min, x_max)
            sy = random.uniform(y_min, y_max)
            sample = Node(sx, sy)

        # ── NEAREST ─────────────────────────────────────────────────────────
        nearest = min(nodes, key=lambda n: n.distance_to(sample))

        # ── STEER ───────────────────────────────────────────────────────────
        # Move from nearest toward sample by exactly step_size
        dist = nearest.distance_to(sample)
        if dist < 0.001:
            continue
        theta = math.atan2(sample.y - nearest.y, sample.x - nearest.x)
        new_x = nearest.x + step_size * math.cos(theta)
        new_y = nearest.y + step_size * math.sin(theta)
        new_node = Node(new_x, new_y, parent=nearest)

        # ── COLLISION CHECK ─────────────────────────────────────────────────
        if in_obstacle(new_x, new_y, obstacles):
            continue
        if not path_clear(nearest, new_node, obstacles):
            continue

        nodes.append(new_node)
        edges.append((nearest, new_node))

        # ── GOAL CHECK ──────────────────────────────────────────────────────
        if new_node.distance_to(goal_node) <= goal_radius:
            goal_node.parent = new_node
            nodes.append(goal_node)
            edges.append((new_node, goal_node))
            path = _extract_path(goal_node)
            print(f"  RRT: goal reached in {iteration+1} iterations, "
                  f"{len(nodes)} nodes, path length {_path_length(path):.1f}")
            return path, nodes, edges

    print(f"  RRT: FAILED after {max_iter} iterations")
    return [], nodes, edges


# ─── RRT* ──────────────────────────────────────────────────────────────────────

def rrt_star(start: tuple, goal: tuple, obstacles: list,
             space=(0, 0, 100, 100),
             step_size: float = 5.0,
             goal_radius: float = 5.0,
             rewire_radius: float = 10.0,
             max_iter: int = 3000,
             goal_sample_rate: float = 0.1,
             seed: int = 42):
    """
    RRT* planner — adds rewiring for asymptotic optimality.

    Same parameters as rrt(), plus:
    rewire_radius : neighbourhood radius for rewiring (tune with step_size)
    """
    random.seed(seed)
    x_min, y_min, x_max, y_max = space

    root = Node(*start, cost=0.0)
    goal_node = Node(*goal)
    nodes = [root]
    edges = []
    best_goal = None

    for iteration in range(max_iter):
        # SAMPLE
        if random.random() < goal_sample_rate:
            sample = Node(*goal)
        else:
            sample = Node(random.uniform(x_min, x_max),
                          random.uniform(y_min, y_max))

        # NEAREST
        nearest = min(nodes, key=lambda n: n.distance_to(sample))

        # STEER
        dist = nearest.distance_to(sample)
        if dist < 0.001:
            continue
        theta = math.atan2(sample.y - nearest.y, sample.x - nearest.x)
        new_x = nearest.x + min(step_size, dist) * math.cos(theta)
        new_y = nearest.y + min(step_size, dist) * math.sin(theta)
        new_node = Node(new_x, new_y)

        if in_obstacle(new_x, new_y, obstacles):
            continue
        if not path_clear(nearest, new_node, obstacles):
            continue

        # ── CHOOSE BEST PARENT (RRT* addition #1) ───────────────────────────
        near_nodes = [n for n in nodes if n.distance_to(new_node) <= rewire_radius]
        best_parent = nearest
        best_cost   = nearest.cost + nearest.distance_to(new_node)

        for near in near_nodes:
            c = near.cost + near.distance_to(new_node)
            if c < best_cost and path_clear(near, new_node, obstacles):
                best_parent = near
                best_cost   = c

        new_node.parent = best_parent
        new_node.cost   = best_cost
        nodes.append(new_node)
        edges.append((best_parent, new_node))

        # ── REWIRE (RRT* addition #2) ────────────────────────────────────────
        for near in near_nodes:
            c = new_node.cost + new_node.distance_to(near)
            if c < near.cost and path_clear(new_node, near, obstacles):
                near.parent = new_node
                near.cost   = c

        # GOAL CHECK
        if new_node.distance_to(goal_node) <= goal_radius:
            g = Node(*goal, parent=new_node,
                     cost=new_node.cost + new_node.distance_to(goal_node))
            if best_goal is None or g.cost < best_goal.cost:
                best_goal = g

    if best_goal:
        path = _extract_path(best_goal)
        print(f"  RRT*: completed {max_iter} iterations, "
              f"{len(nodes)} nodes, path length {_path_length(path):.1f}")
        return path, nodes, edges

    print(f"  RRT*: FAILED after {max_iter} iterations")
    return [], nodes, edges


# ─── HELPERS ───────────────────────────────────────────────────────────────────

def _extract_path(node: Node):
    path = []
    while node is not None:
        path.append((node.x, node.y))
        node = node.parent
    path.reverse()
    return path

def _path_length(path):
    total = 0
    for i in range(1, len(path)):
        dx = path[i][0] - path[i-1][0]
        dy = path[i][1] - path[i-1][1]
        total += math.sqrt(dx*dx + dy*dy)
    return total


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Shared scenario
    START     = (5.0, 5.0)
    GOAL      = (95.0, 95.0)
    OBSTACLES = [
        (20, 10, 10, 60),   # tall left wall
        (40, 30, 10, 60),   # tall right wall
        (60, 5,  10, 55),   # middle blocker
    ]
    SPACE = (0, 0, 100, 100)

    print("=" * 60)
    print("EXAMPLE 1 — RRT")
    print("=" * 60)
    rrt_path, rrt_nodes, rrt_edges = rrt(
        START, GOAL, OBSTACLES, space=SPACE,
        step_size=5, goal_radius=5, max_iter=5000, seed=7
    )

    print("=" * 60)
    print("EXAMPLE 2 — RRT* (same scenario)")
    print("=" * 60)
    rrtstar_path, rrtstar_nodes, rrtstar_edges = rrt_star(
        START, GOAL, OBSTACLES, space=SPACE,
        step_size=5, goal_radius=5, rewire_radius=12, max_iter=5000, seed=7
    )

    print()
    print("=" * 60)
    print("COMPARISON: RRT vs RRT*")
    print("=" * 60)
    if rrt_path and rrtstar_path:
        rrt_len     = _path_length(rrt_path)
        rrtstar_len = _path_length(rrtstar_path)
        improvement = (rrt_len - rrtstar_len) / rrt_len * 100
        print(f"  RRT  path length : {rrt_len:.2f}")
        print(f"  RRT* path length : {rrtstar_len:.2f}")
        print(f"  Improvement      : {improvement:.1f}%  ← RRT* is shorter")
        print()
        print("  WHY?")
        print("  RRT  takes the FIRST path it finds (greedy).")
        print("  RRT* continuously rewires → improves path quality over time.")

    print()
    print("=" * 60)
    print("EXAMPLE 3 — Where RRT shines: Narrow Passage")
    print("=" * 60)
    print("  A* on a grid would need a fine grid to thread through a narrow gap.")
    print("  RRT works in continuous space — no grid resolution problem.\n")
    narrow_obs = [
        (0,  40, 45, 10),   # wall with gap in the middle
        (55, 40, 45, 10),   # wall continues on right
    ]
    path_narrow, nodes_narrow, _ = rrt(
        (50, 5), (50, 95), narrow_obs,
        space=SPACE, step_size=4, goal_radius=5, max_iter=8000, seed=99
    )
    if path_narrow:
        print(f"  Path waypoints through narrow gap: {len(path_narrow)} points")
        print(f"  Path length: {_path_length(path_narrow):.2f} units")

    print()
    print("=" * 60)
    print("ROBOTICS CONTEXT")
    print("=" * 60)
    print("""
  SLAM:
    - A* / Dijkstra plan on the OCCUPANCY GRID (discrete)
    - RRT plans in CONTINUOUS configuration space
    - For a 6-DOF robot arm, the 'space' has 6 dimensions —
      you CANNOT make a grid for that. RRT scales naturally.

  ADAS:
    - RRT plans candidate trajectories in (x, y, heading) space
    - RRT* refines those trajectories to be smoother/shorter
    - Used in: Waymo's motion planner, Apollo, Autoware
    """)
