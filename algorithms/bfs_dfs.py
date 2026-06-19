"""
BFS & DFS — Breadth-First and Depth-First Search
==================================================
The two foundational graph search algorithms.
Every other path planner (Dijkstra, A*, RRT...) is an extension of these ideas.

BFS (Breadth-First Search)
--------------------------
Explores layer by layer — all neighbours at distance 1, then distance 2, etc.
Uses a QUEUE (FIFO).
→ Guarantees SHORTEST PATH in an UNWEIGHTED graph.
→ Used in: SLAM frontier detection, robot coverage planning

DFS (Depth-First Search)
------------------------
Goes as deep as possible before backtracking.
Uses a STACK (LIFO).
→ Does NOT guarantee shortest path.
→ Used in: maze generation, connectivity checks, topology mapping

Author: Akshay
"""

from collections import deque


# ─── BFS ───────────────────────────────────────────────────────────────────────

def bfs(graph: dict, start, goal):
    """
    Breadth-First Search on a general graph.

    Uses a deque as a queue. Each entry is (node, path_so_far).
    We expand nodes level by level.

    Returns
    -------
    path         : list of nodes start → goal  (shortest path, unweighted)
    visited_order: nodes in the order BFS visited them
    """
    if start == goal:
        return [start], [start]

    queue = deque([(start, [start])])
    visited = {start}
    visited_order = [start]

    while queue:
        # Pop from the LEFT (FIFO — this is what makes it BFS)
        current, path = queue.popleft()

        for neighbor in graph.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                visited_order.append(neighbor)
                new_path = path + [neighbor]

                if neighbor == goal:
                    return new_path, visited_order

                queue.append((neighbor, new_path))

    return [], visited_order   # no path


def bfs_grid(grid, start, goal):
    """BFS on a 2-D grid. Returns shortest path (fewest steps)."""
    rows, cols = len(grid), len(grid[0])
    DIRS = [(-1,0),(1,0),(0,-1),(0,1)]

    queue = deque([(start, [start])])
    visited = {start}
    visited_order = [start]

    while queue:
        (r, c), path = queue.popleft()

        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols \
               and grid[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                visited_order.append((nr, nc))
                new_path = path + [(nr, nc)]
                if (nr, nc) == goal:
                    return new_path, visited_order
                queue.append(((nr, nc), new_path))

    return [], visited_order


# ─── DFS ───────────────────────────────────────────────────────────────────────

def dfs(graph: dict, start, goal):
    """
    Depth-First Search — recursive version.

    Returns
    -------
    path         : one path from start → goal  (NOT necessarily shortest)
    visited_order: nodes in DFS visit order
    """
    visited = set()
    visited_order = []
    found_path = []

    def _dfs(node, path):
        visited.add(node)
        visited_order.append(node)

        if node == goal:
            found_path.extend(path)
            return True

        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                if _dfs(neighbor, path + [neighbor]):
                    return True
        return False

    _dfs(start, [start])
    return found_path, visited_order


def dfs_grid(grid, start, goal):
    """DFS on a 2-D grid — iterative (avoids recursion limit on large grids)."""
    rows, cols = len(grid), len(grid[0])
    DIRS = [(-1,0),(1,0),(0,-1),(0,1)]

    # Stack stores (position, path)
    stack = [(start, [start])]
    visited = set()
    visited_order = []

    while stack:
        # Pop from the RIGHT (LIFO — this is what makes it DFS)
        (r, c), path = stack.pop()

        if (r, c) in visited:
            continue
        visited.add((r, c))
        visited_order.append((r, c))

        if (r, c) == goal:
            return path, visited_order

        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols \
               and grid[nr][nc] == 0 and (nr, nc) not in visited:
                stack.append(((nr, nc), path + [(nr, nc)]))

    return [], visited_order


# ─── UTILITY ───────────────────────────────────────────────────────────────────

def print_grid(grid, path, start, goal, visited=None):
    path_set = set(map(tuple, path))
    vis_set  = set(map(tuple, visited)) if visited else set()
    for r in range(len(grid)):
        row = "  "
        for c in range(len(grid[0])):
            pos = (r, c)
            if pos == start:       row += " S"
            elif pos == goal:      row += " G"
            elif pos in path_set:  row += " *"
            elif pos in vis_set:   row += " ·"
            elif grid[r][c] == 1:  row += " █"
            else:                  row += " ."
        print(row)
    print("  (* = path, · = explored, █ = wall)")


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Example 1: BFS on an unweighted graph ─────────────────────────────────
    print("=" * 60)
    print("EXAMPLE 1 — BFS on an Unweighted Graph")
    print("=" * 60)
    print("""
    Social network / graph:

        1 ── 2 ── 5
        |    |
        3    4 ── 6
        |
        7 ── 8

    Shortest path (hops) from 1 to 6?
    """)

    graph = {
        1: [2, 3],
        2: [1, 4, 5],
        3: [1, 7],
        4: [2, 6],
        5: [2],
        6: [4],
        7: [3, 8],
        8: [7],
    }
    path, order = bfs(graph, 1, 6)
    print(f"  BFS path         : {path}   ({len(path)-1} hops)")
    print(f"  Visit order      : {order}")
    print()

    # Compare DFS on same graph
    dfs_path, dfs_order = dfs(graph, 1, 6)
    print(f"  DFS path         : {dfs_path}  ({len(dfs_path)-1} hops — NOT guaranteed shortest)")
    print(f"  DFS visit order  : {dfs_order}")
    print()

    # ── Example 2: Grid comparison ─────────────────────────────────────────────
    print("=" * 60)
    print("EXAMPLE 2 — BFS vs DFS on a Grid")
    print("=" * 60)
    print("  Grid: S=start, G=goal, █=wall")

    grid = [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    start, goal = (0, 0), (4, 4)

    bfs_path, bfs_vis = bfs_grid(grid, start, goal)
    dfs_path, dfs_vis = dfs_grid(grid, start, goal)

    print(f"\n  BFS: {len(bfs_path)-1} steps, {len(bfs_vis)} cells explored")
    print_grid(grid, bfs_path, start, goal, bfs_vis)

    print(f"\n  DFS: {len(dfs_path)-1} steps, {len(dfs_vis)} cells explored")
    print_grid(grid, dfs_path, start, goal, dfs_vis)

    print("\n  KEY INSIGHT:")
    print(f"  BFS found a {len(bfs_path)-1}-step path  ← OPTIMAL")
    print(f"  DFS found a {len(dfs_path)-1}-step path  ← not guaranteed optimal")

    # ── Example 3: Frontier detection (BFS use in SLAM) ───────────────────────
    print()
    print("=" * 60)
    print("EXAMPLE 3 — Frontier Detection (BFS use case in SLAM)")
    print("=" * 60)
    print("""
    In SLAM, 'frontier cells' are free cells adjacent to unknown cells.
    BFS from robot position finds the nearest frontier to explore next.
    This is the core of 'frontier-based exploration'.

    Map: 0=free(known), 2=unknown, 1=wall
    R=robot position
    """)

    slam_map = [
        [2, 2, 2, 2, 2, 2, 2],
        [2, 0, 0, 0, 2, 2, 2],
        [2, 0, 0, 0, 0, 2, 2],
        [2, 0, 0, 0, 0, 2, 2],
        [2, 2, 2, 2, 2, 2, 2],
    ]
    robot = (2, 2)

    # Find all frontier cells using BFS
    DIRS = [(-1,0),(1,0),(0,-1),(0,1)]
    frontiers = []
    visited = {robot}
    queue = deque([robot])

    while queue:
        r, c = queue.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(slam_map) and 0 <= nc < len(slam_map[0]):
                cell = slam_map[nr][nc]
                if (nr, nc) not in visited:
                    if cell == 0:
                        visited.add((nr, nc))
                        queue.append((nr, nc))
                    elif cell == 2:
                        frontiers.append((nr, nc))
                        visited.add((nr, nc))

    print(f"  Robot at: {robot}")
    print(f"  Frontier cells (free↔unknown boundary): {list(set(frontiers))}")
    print("\n  Map ('R'=robot, 'F'=frontier):")
    frontier_set = set(frontiers)
    for r in range(len(slam_map)):
        row = "  "
        for c in range(len(slam_map[0])):
            if (r, c) == robot:            row += " R"
            elif (r, c) in frontier_set:   row += " F"
            elif slam_map[r][c] == 0:      row += " ."
            elif slam_map[r][c] == 2:      row += " ?"
            else:                          row += " █"
        print(row)
