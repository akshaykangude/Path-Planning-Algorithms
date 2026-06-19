# 🤖 Path Planning Algorithms — SLAM & ADAS

A clean, well-commented Python implementation of every major **path planning algorithm** used in robotics, SLAM, and ADAS systems.

Each algorithm is a standalone file with:
- Clean implementation with line-by-line comments
- Multiple runnable examples (graph, grid, edge cases)
- Real-world context (where it's used in SLAM / ADAS)

**And a full interactive pygame visualizer** — watch every algorithm explore the grid live, cell by cell.

---

## 🎮 Visualizer

```bash
pip install pygame
python visualizer.py
```

Select any algorithm from the sidebar, draw your own walls, and press SPACE to watch it run.

| Key / Action | Effect |
|---|---|
| `SPACE` | Run animated (step by step) |
| `ENTER` | Run instantly |
| `1`–`7` | Select algorithm |
| `+` / `-` | Speed up / slow down |
| `Left Click` | Draw wall |
| `Right Click` | Erase wall |
| `S + Click` | Move Start |
| `G + Click` | Move Goal |
| `R` | Reset grid |
| `C` | Clear path only |
| `ESC` | Quit |

**D* Lite demo**: press SPACE and watch it plan a path — then it automatically drops an obstacle mid-path and shows the live replan.

### Color legend

| Color | Meaning |
|---|---|
| Green | Start |
| Red | Goal |
| Grey | Wall |
| Blue | Frontier / Open set |
| Dark Blue | Visited / Closed |
| Yellow | Final path |

---

## 📁 Repository Structure

```
path-planning-algorithms/
│
├── visualizer.py           ← ★ Interactive pygame visualizer
├── compare_all.py          ← Run all algorithms, compare in terminal
│
├── algorithms/
│   ├── bfs_dfs.py          ← BFS & DFS (foundational)
│   ├── dijkstra.py         ← Dijkstra's Algorithm
│   ├── astar.py            ← A* with all heuristics
│   ├── rrt_rrtstar.py      ← RRT & RRT* (sampling-based)
│   ├── dstar_lite.py       ← D* Lite (dynamic replanning)
│   └── potential_field.py  ← Artificial Potential Field
│
├── requirements.txt
└── README.md
```

---

## 🧠 Algorithms Covered

| # | Algorithm | Optimal? | Key Use Case |
|---|---|---|---|
| 1 | BFS | Yes (unweighted) | SLAM frontier detection |
| 2 | DFS | No | Connectivity check, maze gen |
| 3 | Dijkstra | Yes | GPS routing, costmaps |
| 4 | A\* Manhattan | Yes | ROS `global_planner`, SLAM |
| 5 | A\* Euclidean | Yes | ADAS lane planning, 8-dir |
| 6 | D\* Lite | Yes (dynamic) | SLAM live replanning |
| 7 | Potential Field | No | ADAS real-time avoidance |
| — | RRT / RRT\* | No / Asymptotic | Robot arm, ADAS trajectories |

---

## 🚀 Quick Start

```bash
pip install pygame

# Interactive visualizer
python visualizer.py

# Run individual algorithm files (printed examples, no display needed)
python algorithms/astar.py
python algorithms/dijkstra.py
python algorithms/bfs_dfs.py
python algorithms/rrt_rrtstar.py
python algorithms/dstar_lite.py
python algorithms/potential_field.py

# Terminal comparison table
python compare_all.py
```

---

## 📖 Algorithm Notes

### BFS & DFS
The two foundational algorithms. BFS uses a queue (layer by layer) — guarantees shortest path on unweighted grids. DFS uses a stack (dive deep first) — not shortest but very fast. Includes a SLAM **frontier detection** example — the core of autonomous exploration.

### Dijkstra
Weighted shortest path using a min-heap. Covers both graph version (road networks) and grid version (occupancy maps).

### A*
Dijkstra + heuristic `f = g + h`. The visualizer shows how the blue frontier is guided *toward* the goal — far fewer cells explored than Dijkstra. Three heuristics implemented: Manhattan (4-dir), Euclidean (8-dir), Chebyshev.

### RRT & RRT*
Sampling-based planners for **continuous space**. Not in the visualizer (works differently from grids) but fully runnable: `python algorithms/rrt_rrtstar.py`. RRT* demonstrates 28% path improvement through rewiring.

### D* Lite
Dynamic replanning. Watch the visualizer: it plans a path, then mid-demo adds an obstacle and the algorithm *repairs* the path — only updating affected nodes. This is why Mars rovers used D*.

### Potential Field
Goal attracts, obstacles repel. Robot follows the gradient. Very fast for real-time use. The visualizer shows the path traced through free space. Includes U-shaped local minimum demo in the script.

---

## 🗺️ Where These Are Used

```
SLAM System (ROS Navigation Stack):
  ├── SLAM (cartographer / gmapping) → builds occupancy grid
  ├── Global Planner (A* / D* Lite)  → plan on full map
  └── Local Planner (DWA / APF)      → avoid dynamic obstacles

ADAS System (Waymo, Apollo, Autoware):
  ├── Dijkstra  → road network routing
  ├── A*        → lane-level HD map planning
  ├── RRT*      → smooth trajectory generation
  ├── APF       → real-time pedestrian avoidance (<1ms)
  └── D* Lite   → replan when road suddenly blocked
```

---

## 📚 References

- Thrun, Burgard, Fox — *Probabilistic Robotics* (MIT Press)
- LaValle — *Planning Algorithms* (free at planning.cs.uiuc.edu)
- Koenig & Likhachev — *D\* Lite* (AAAI 2002)
- Hart, Nilsson, Raphael — *A Formal Basis for the Heuristic Determination...* (1968)

---

## 👤 Author

**Akshay** — Industrial Automation & Robotics Engineer  
Building robotics algorithms from first principles.

⭐ Star this repo if it helped you understand path planning!
