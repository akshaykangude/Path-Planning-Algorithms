"""
A* (A-Star) Algorithm — Path Planning
=======================================
A* is Dijkstra + a HEURISTIC. The heuristic guides the search
toward the goal, making it much faster in practice.

Key idea:
    f(n) = g(n) + h(n)
    where:
      g(n) = actual cost from start to node n  (like Dijkstra)
      h(n) = estimated cost from n to goal     (heuristic — your "guess")
      f(n) = total estimated path cost through n

Used in:
  - SLAM: local path planning on costmaps (ROS move_base uses A*)
  - ADAS: on-road path planning, lane-level routing
  - Game AI: NPC navigation (the #1 use case historically)

Optimal?   YES — IF heuristic is admissible (never overestimates)
Complete?  YES
Fast?      Faster than Dijkstra because h(n) prunes unnecessary nodes

Common heuristics:
  - Manhattan distance : abs(dx) + abs(dy)         → grid, 4-directional
  - Euclidean distance : sqrt(dx² + dy²)            → grid, 8-directional
  - Chebyshev distance : max(abs(dx), abs(dy))      → grid, 8-directional
  - Zero heuristic     : h=0 → degenerates to Dijkstra

Author: Akshay
"""

import heapq
import math
from collections import defaultdict


# ─── HEURISTICS ────────────────────────────────────────────────────────────────

def heuristic_manhattan(a: tuple, b: tuple) -> float:
    """Best for 4-directional grids (up/down/left/right only)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def heuristic_euclidean(a: tuple, b: tuple) -> float:
    """Best for 8-directional grids or continuous space."""
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def heuristic_chebyshev(a: tuple, b: tuple) -> float:
    """Best for 8-directional movement where diagonals cost the same."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

def heuristic_zero(a, b) -> float:
    """No heuristic → A* behaves exactly like Dijkstra."""
    return 0.0


# ─── CORE ALGORITHM (Graph version) ───────────────────────────────────────────

def astar_graph(graph: dict, start, goal, heuristic=None):
    """
    A* on a general weighted graph.

    Parameters
    ----------
    graph     : dict.  graph[node] = [(neighbor, cost), ...]
    start     : starting node
    goal      : target node
    heuristic : callable(node, goal) → estimated cost
                If None, defaults to zero (Dijkstra behaviour)

    Returns
    -------
    path          : list of nodes start → goal
    cost          : actual total cost
    visited_order : nodes in settle order (for visualisation)
    """
    if heuristic is None:
        heuristic = heuristic_zero

    # g_cost[n] = actual cost from start to n
    g_cost = defaultdict(lambda: float('inf'))
    g_cost[start] = 0

    # f_cost[n] = g_cost[n] + h(n, goal)
    f_start = heuristic(start, goal)

    # Priority queue: (f_cost, node)
    heap = [(f_start, start)]

    prev = {}
    settled = set()
    visited_order = []

    while heap:
        f, current = heapq.heappop(heap)

        if current in settled:
            continue
        settled.add(current)
        visited_order.append(current)

        if current == goal:
            break

        for neighbor, edge_cost in graph.get(current, []):
            if neighbor in settled:
                continue

            tentative_g = g_cost[current] + edge_cost

            if tentative_g < g_cost[neighbor]:
                g_cost[neighbor] = tentative_g
                prev[neighbor] = current
                f_new = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(heap, (f_new, neighbor))

    path = _reconstruct_path(prev, start, goal)
    return path, g_cost[goal], visited_order


# ─── CORE ALGORITHM (Grid version) ────────────────────────────────────────────

def astar_grid(grid: list[list[int]], start: tuple, goal: tuple,
               heuristic=None, allow_diagonal: bool = False):
    """
    A* on a 2-D occupancy grid.

    Parameters
    ----------
    grid           : 2-D list.  0 = free, 1 = obstacle.
    start          : (row, col)
    goal           : (row, col)
    heuristic      : callable((r,c), (r,c)) → float
    allow_diagonal : if True, 8-directional movement

    Returns
    -------
    path, cost, visited_order
    """
    if heuristic is None:
        heuristic = heuristic_manhattan if not allow_diagonal else heuristic_euclidean

    rows, cols = len(grid), len(grid[0])

    if allow_diagonal:
        # 8-directional: straight cost=1, diagonal cost=√2
        DIRS = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1,-1, 1.414), (-1, 1, 1.414), (1,-1, 1.414), (1, 1, 1.414)
        ]
    else:
        DIRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]

    g = [[float('inf')] * cols for _ in range(rows)]
    g[start[0]][start[1]] = 0

    heap = [(heuristic(start, goal), start)]
    prev = {}
    settled = set()
    visited_order = []

    while heap:
        f, (r, c) = heapq.heappop(heap)

        if (r, c) in settled:
            continue
        settled.add((r, c))
        visited_order.append((r, c))

        if (r, c) == goal:
            break

        for dr, dc, move_cost in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols \
               and grid[nr][nc] == 0 \
               and (nr, nc) not in settled:

                new_g = g[r][c] + move_cost
                if new_g < g[nr][nc]:
                    g[nr][nc] = new_g
                    prev[(nr, nc)] = (r, c)
                    f_new = new_g + heuristic((nr, nc), goal)
                    heapq.heappush(heap, (f_new, (nr, nc)))

    path = _reconstruct_path(prev, start, goal)
    return path, g[goal[0]][goal[1]], visited_order


def _reconstruct_path(prev, start, goal):
    path, node = [], goal
    while node in prev:
        path.append(node)
        node = prev[node]
    if node == start:
        path.append(start)
        path.reverse()
        return path
    return []


def print_grid(grid, path, start, goal, visited=None):
    """Pretty-print the grid with path and visited nodes."""
    path_set = set(map(tuple, path))
    vis_set  = set(map(tuple, visited)) if visited else set()
    symbols  = {0: '.', 1: '█'}
    print()
    for r in range(len(grid)):
        row = "  "
        for c in range(len(grid[0])):
            pos = (r, c)
            if pos == start:        row += " S"
            elif pos == goal:       row += " G"
            elif pos in path_set:   row += " *"
            elif pos in vis_set:    row += " ·"
            elif grid[r][c] == 1:   row += " █"
            else:                   row += " ."
        print(row)
    print("  (* = path, · = visited/explored, █ = wall)")


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Example 1: Graph search ────────────────────────────────────────────────
    print("=" * 60)
    print("EXAMPLE 1 — A* on a weighted graph (with coordinates)")
    print("=" * 60)
    print("""
    Nodes have (x,y) positions for the heuristic.
    Edges have real travel costs.

    A(0,0) ─8─ B(1,2) ─2─ D(3,2)
       \\         |              |
        5        3              4
         \\       |              |
          C(2,0)─────────────── E(3,0)
               ─────────5──────
    """)

    # Node positions for heuristic
    positions = {
        'A': (0, 0), 'B': (1, 2), 'C': (2, 0),
        'D': (3, 2), 'E': (3, 0)
    }
    graph = {
        'A': [('B', 8), ('C', 5)],
        'B': [('A', 8), ('D', 2), ('C', 3)],
        'C': [('A', 5), ('B', 3), ('E', 5)],
        'D': [('B', 2), ('E', 4)],
        'E': [('D', 4), ('C', 5)],
    }

    # Euclidean heuristic using node positions
    def h_graph(node, goal):
        px, py = positions[node]
        gx, gy = positions[goal]
        return math.sqrt((px - gx)**2 + (py - gy)**2)

    path, cost, order = astar_graph(graph, 'A', 'E', heuristic=h_graph)
    print(f"  A* path    : {' → '.join(path)}")
    print(f"  Cost       : {cost}")
    print(f"  Explored   : {order}")

    # Compare with Dijkstra (zero heuristic)
    _, _, dijk_order = astar_graph(graph, 'A', 'E', heuristic=heuristic_zero)
    print(f"\n  Dijkstra explored : {dijk_order}")
    print(f"  A* explored       : {order}")
    print(f"  → A* settled {len(order)} nodes vs Dijkstra's {len(dijk_order)}")

    # ── Example 2: Simple grid ─────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("EXAMPLE 2 — A* on a Grid (4-directional, Manhattan heuristic)")
    print("=" * 60)

    grid = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    start, goal = (0, 0), (6, 6)
    path, cost, visited = astar_grid(grid, start, goal)
    print(f"  Path  : {path}")
    print(f"  Cost  : {cost:.2f} steps")
    print(f"  Nodes explored : {len(visited)}")
    print_grid(grid, path, start, goal, visited)

    # ── Example 3: Diagonal movement (Euclidean heuristic) ────────────────────
    print()
    print("=" * 60)
    print("EXAMPLE 3 — A* with Diagonal Movement (Euclidean heuristic)")
    print("=" * 60)

    path8, cost8, vis8 = astar_grid(
        grid, start, goal,
        heuristic=heuristic_euclidean,
        allow_diagonal=True
    )
    print(f"  Path  : {path8}")
    print(f"  Cost  : {cost8:.2f}")
    print(f"  Nodes explored : {len(vis8)}  (vs {len(visited)} for 4-dir)")
    print_grid(grid, path8, start, goal, vis8)

    # ── Example 4: Heuristic comparison on a large maze ───────────────────────
    print()
    print("=" * 60)
    print("EXAMPLE 4 — Heuristic Comparison (same maze)")
    print("=" * 60)

    maze = [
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
    s, g = (0, 0), (9, 9)

    heuristics = {
        "Manhattan  (4-dir)": (heuristic_manhattan, False),
        "Euclidean  (8-dir)": (heuristic_euclidean, True),
        "Chebyshev  (8-dir)": (heuristic_chebyshev, True),
        "Zero       (Dijkstra)": (heuristic_zero, False),
    }

    for name, (h, diag) in heuristics.items():
        p, c, v = astar_grid(maze, s, g, heuristic=h, allow_diagonal=diag)
        print(f"  {name:25s} | cost={c:5.2f} | explored={len(v):3d} nodes")
