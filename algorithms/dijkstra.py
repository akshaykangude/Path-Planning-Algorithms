"""
Dijkstra's Algorithm — Path Planning
======================================
Finds the SHORTEST PATH from a start node to a goal node in a
weighted graph. Guarantees the optimal (lowest-cost) path.

Used in:
  - SLAM: building cost maps from occupancy grids
  - ADAS: road network routing (GPS navigation)
  - ROS: global_planner (navfn uses Dijkstra under the hood)

Time Complexity  : O((V + E) log V)  where V=vertices, E=edges
Space Complexity : O(V)
Optimal?         : YES (for non-negative edge weights)
Complete?        : YES

Author: Akshay
"""

import heapq
from collections import defaultdict


# ─── CORE ALGORITHM ────────────────────────────────────────────────────────────

def dijkstra(graph: dict, start, goal):
    """
    Find shortest path from `start` to `goal` in a weighted graph.

    Parameters
    ----------
    graph : dict
        Adjacency list.  graph[node] = [(neighbor, cost), ...]
    start : any hashable
        Starting node.
    goal  : any hashable
        Target node.

    Returns
    -------
    path : list of nodes from start → goal (empty if no path exists)
    cost : total cost of the path (float('inf') if no path exists)
    visited_order : list of nodes in the order they were settled
                    (useful for visualisation / understanding)
    """

    # dist[node] = best known cost to reach 'node' from start
    dist = defaultdict(lambda: float('inf'))
    dist[start] = 0

    # prev[node] = which node we came from to reach 'node' on the best path
    prev = {}

    # Min-heap priority queue: (cost, node)
    # Python's heapq is a min-heap, so smallest cost is always popped first
    heap = [(0, start)]

    # Track the order in which nodes are "settled" (finalized)
    visited_order = []

    # Keep track of settled nodes so we don't re-process them
    settled = set()

    while heap:
        # Pop the node with the LOWEST known cost
        current_cost, current_node = heapq.heappop(heap)

        # Skip if already settled (can happen with lazy deletion in heap)
        if current_node in settled:
            continue

        settled.add(current_node)
        visited_order.append(current_node)

        # Early exit: we've settled the goal, so we have the shortest path
        if current_node == goal:
            break

        # Relax all edges from current_node
        for neighbor, edge_cost in graph.get(current_node, []):
            if neighbor in settled:
                continue

            # Candidate cost to reach 'neighbor' via 'current_node'
            new_cost = current_cost + edge_cost

            # If this is better than what we knew, update
            if new_cost < dist[neighbor]:
                dist[neighbor] = new_cost
                prev[neighbor] = current_node
                heapq.heappush(heap, (new_cost, neighbor))

    # Reconstruct path by backtracking through 'prev'
    path = _reconstruct_path(prev, start, goal)
    total_cost = dist[goal]

    return path, total_cost, visited_order


def _reconstruct_path(prev: dict, start, goal) -> list:
    """Walk backwards from goal → start using the prev map."""
    path = []
    node = goal
    while node in prev:
        path.append(node)
        node = prev[node]
    if node == start:
        path.append(start)
        path.reverse()
        return path
    return []   # no path found


# ─── GRID VERSION (for occupancy-grid / map use) ───────────────────────────────

def dijkstra_grid(grid: list[list[int]], start: tuple, goal: tuple):
    """
    Dijkstra on a 2-D grid.

    Parameters
    ----------
    grid  : 2-D list of ints.  0 = free, 1 = obstacle.
    start : (row, col)
    goal  : (row, col)

    Returns
    -------
    path           : list of (row, col) tuples
    cost           : number of steps
    visited_order  : list of (row, col) in settle order
    """
    rows = len(grid)
    cols = len(grid[0])

    # 4-directional movement (up, down, left, right)
    # Use 8-directional for diagonal movement — change to:
    # DIRS = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    dist = [[float('inf')] * cols for _ in range(rows)]
    dist[start[0]][start[1]] = 0

    prev = {}
    heap = [(0, start)]
    settled = set()
    visited_order = []

    while heap:
        cost, (r, c) = heapq.heappop(heap)

        if (r, c) in settled:
            continue
        settled.add((r, c))
        visited_order.append((r, c))

        if (r, c) == goal:
            break

        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                new_cost = cost + 1          # uniform cost on a grid
                if new_cost < dist[nr][nc]:
                    dist[nr][nc] = new_cost
                    prev[(nr, nc)] = (r, c)
                    heapq.heappush(heap, (new_cost, (nr, nc)))

    path = _reconstruct_path(prev, start, goal)
    return path, dist[goal[0]][goal[1]], visited_order


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Example 1: Simple weighted graph ──────────────────────────────────────
    print("=" * 60)
    print("EXAMPLE 1 — Weighted Graph")
    print("=" * 60)
    print("""
    Graph (city roads with distances in km):

        A ──5── B ──3── D
        |       |       |
        2       1       2
        |       |       |
        C ──4── E ──6── F

    Find shortest path: A → F
    """)

    graph = {
        'A': [('B', 5), ('C', 2)],
        'B': [('A', 5), ('D', 3), ('E', 1)],
        'C': [('A', 2), ('E', 4)],
        'D': [('B', 3), ('F', 2)],
        'E': [('B', 1), ('C', 4), ('F', 6)],
        'F': [('D', 2), ('E', 6)],
    }

    path, cost, order = dijkstra(graph, 'A', 'F')
    print(f"  Shortest path : {' → '.join(path)}")
    print(f"  Total cost    : {cost} km")
    print(f"  Settle order  : {order}")
    print()

    # ── Example 2: Grid map (like a robot occupancy grid) ─────────────────────
    print("=" * 60)
    print("EXAMPLE 2 — Grid Map (Occupancy Grid style)")
    print("=" * 60)
    print("""
    Grid: 0=free, 1=wall
    S = Start (0,0)   G = Goal (4,4)

      0 1 2 3 4
    0[S 0 0 0 0]
    1[0 1 1 0 0]
    2[0 1 0 0 0]
    3[0 0 0 1 0]
    4[0 0 0 1 G]
    """)

    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0],
    ]

    start, goal = (0, 0), (4, 4)
    path, cost, order = dijkstra_grid(grid, start, goal)
    print(f"  Path found    : {path}")
    print(f"  Steps         : {int(cost)}")
    print(f"  Cells visited : {len(order)}")

    # Pretty-print path on grid
    path_set = set(map(tuple, path))
    print("\n  Path visualised ('*' = path):")
    for r in range(len(grid)):
        row_str = "  "
        for c in range(len(grid[0])):
            if (r, c) == start:
                row_str += " S"
            elif (r, c) == goal:
                row_str += " G"
            elif (r, c) in path_set:
                row_str += " *"
            elif grid[r][c] == 1:
                row_str += " █"
            else:
                row_str += " ."
        print(row_str)

    # ── Example 3: No path exists ──────────────────────────────────────────────
    print()
    print("=" * 60)
    print("EXAMPLE 3 — No path exists (goal blocked)")
    print("=" * 60)
    blocked_grid = [
        [0, 1],
        [1, 0],
    ]
    path, cost, _ = dijkstra_grid(blocked_grid, (0, 0), (1, 1))
    if path:
        print(f"  Path: {path}")
    else:
        print("  No path found — goal is unreachable.")
