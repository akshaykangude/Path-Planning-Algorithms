"""
Path Planning Visualizer  v3.0
================================
Layout:
  LEFT   - interactive grid
  RIGHT  - tabbed panel: [RUN] | [INFO]

Controls:
  SPACE        → Run animated       ENTER  → Run instant
  1-7          → Select algorithm   TAB    → Toggle RUN/INFO
  R            → Reset grid         C      → Clear path
  +/-          → Speed              ESC    → Quit
  LMB          → Draw wall          RMB    → Erase wall
  S + LMB      → Move Start         G + LMB → Move Goal

Author: Akshay
"""

import pygame, sys, heapq, math, random, time
from collections import deque

# ─── WINDOW ────────────────────────────────────────────────────────────────────
COLS, ROWS = 36, 24
CELL       = 22
PANEL_W    = 420          # wide enough for info content

WIN_W = COLS * CELL + PANEL_W
WIN_H = max(ROWS * CELL, 700)   # at least 700 px tall
FPS   = 60

# ─── COLOURS ───────────────────────────────────────────────────────────────────
BG            = (13,  17,  23)
PANEL_BG      = (17,  22,  33)
PANEL_BORDER  = (34,  44,  66)
DIVIDER       = (28,  38,  56)

CELL_FREE   = (20,  28,  42)
CELL_WALL   = (55,  66,  84)
CELL_START  = (34, 197,  94)
CELL_GOAL   = (239, 68,  68)
CELL_OPEN   = (29,  78, 216)
CELL_CLOSED = (18,  52, 130)
CELL_PATH   = (251, 191,  36)
GRID_LINE   = (26,  34,  50)

CW   = (218, 230, 248)    # white text
CDM  = ( 88, 108, 140)    # dim text
CAC  = ( 88, 166, 255)    # accent blue
CGR  = ( 34, 197,  94)    # green
CRD  = (239,  68,  68)    # red
CYL  = (251, 191,  36)    # yellow
COR  = (249, 115,  22)    # orange

TAB_A_BG = (22,  30,  48)
TAB_I_BG = (17,  22,  33)
TAB_A_FG = CAC
TAB_I_FG = CDM

BTN_IDLE   = (24,  34,  56)
BTN_HOV    = (34,  48,  74)
BTN_ACT    = (25,  72, 200)
BTN_BRD    = (44,  58,  86)

# ─── CELL STATES ───────────────────────────────────────────────────────────────
FREE=0; WALL=1; START=2; GOAL=3; OPEN=4; CLOSED=5; PATH=6
STATE_CLR = {FREE:CELL_FREE, WALL:CELL_WALL, START:CELL_START,
             GOAL:CELL_GOAL, OPEN:CELL_OPEN, CLOSED:CELL_CLOSED, PATH:CELL_PATH}

# ─── ALGO LIST ─────────────────────────────────────────────────────────────────
ALGOS = [
    ("BFS",             "1"),
    ("DFS",             "2"),
    ("Dijkstra",        "3"),
    ("A* Manhattan",    "4"),
    ("A* Euclidean",    "5"),
    ("D* Lite",         "6"),
    ("Potential Field", "7"),
]
ALGO_CLR = {
    "BFS":             ( 56, 189, 248),
    "DFS":             (167, 139, 250),
    "Dijkstra":        (251, 191,  36),
    "A* Manhattan":    ( 34, 197,  94),
    "A* Euclidean":    ( 20, 184, 166),
    "D* Lite":         (249, 115,  22),
    "Potential Field": (236,  72, 153),
}

# ─── INFO DATABASE ─────────────────────────────────────────────────────────────
ALGO_INFO = {
    "BFS": {
        "full_name": "Breadth-First Search",
        "category" : "Uninformed Search",
        "definition": (
            "BFS explores a graph level by level - all neighbours at distance 1 "
            "from start, then distance 2, and so on. It uses a QUEUE (FIFO) as "
            "its core data structure, ensuring the shallowest node is always "
            "processed first."
        ),
        "principle": [
            "1.  Enqueue start node, mark it visited.",
            "2.  Dequeue the front node.",
            "3.  If it is the GOAL - stop and trace back path.",
            "4.  Enqueue all unvisited neighbours, mark them visited.",
            "5.  Repeat from step 2 until queue is empty.",
        ],
        "complexity": [
            ("Time ",  "O(V + E)",  "V = vertices, E = edges"),
            ("Space",  "O(V)    ",  "Entire frontier stored in queue"),
        ],
        "optimal" : "YES - shortest path (fewest hops) on unweighted graphs",
        "complete": "YES - always finds a path if one exists",
        "pros": [
            "Guarantees shortest path (unweighted)",
            "Simple and easy to implement",
            "Complete - never misses a solution",
        ],
        "cons": [
            "High memory: entire frontier is kept in queue",
            "No concept of edge cost or weights",
            "Slower than A* on large weighted maps",
        ],
        "slam_use" : "Frontier-based exploration - BFS finds the nearest unexplored frontier cell from the robot's current position, guiding autonomous map-building.",
        "adas_use" : "Flood-fill occupancy-grid traversal. Free-space reachability checks before route planning.",
        "visual_tip": "Watch the BLUE cells expand outward in concentric rings - each ring is one BFS level. Every cell in a ring is the same number of steps from Start.",
    },
    "DFS": {
        "full_name": "Depth-First Search",
        "category" : "Uninformed Search",
        "definition": (
            "DFS dives as deep as possible along one branch before backtracking "
            "to try another. It uses a STACK (LIFO). Because it commits to one "
            "direction first, the path it finds is NOT guaranteed to be shortest."
        ),
        "principle": [
            "1.  Push start node onto stack.",
            "2.  Pop top node. If GOAL - stop and trace path.",
            "3.  If already visited - skip.",
            "4.  Mark current node visited.",
            "5.  Push all unvisited neighbours onto stack.",
            "6.  Repeat from step 2.",
        ],
        "complexity": [
            ("Time ",  "O(V + E)",  "Same asymptotic as BFS"),
            ("Space",  "O(depth)",  "Only current path kept in memory"),
        ],
        "optimal" : "NO - path found is not guaranteed to be shortest",
        "complete": "YES - in finite graphs without repeated states",
        "pros": [
            "Very low memory (only stores current branch)",
            "Fast when goal is deep along one branch",
            "Foundation of maze generation algorithms",
        ],
        "cons": [
            "Does NOT find shortest path",
            "Can waste time in wrong long branches",
            "Poor choice for optimal path planning",
        ],
        "slam_use" : "Connectivity checks - verifying the map graph stays connected after adding an obstacle. Also used in topological map analysis.",
        "adas_use" : "Rarely used directly in ADAS path planning. Appears in dependency-graph analysis of driving scenarios.",
        "visual_tip": "Notice the BLUE path plunges deep in one direction first, then backtracks. Very different from BFS rings. The final path is often longer than BFS.",
    },
    "Dijkstra": {
        "full_name": "Dijkstra's Shortest Path Algorithm",
        "category" : "Cost-based (Informed) Search",
        "definition": (
            "Dijkstra finds the shortest path in a WEIGHTED graph by maintaining "
            "a priority queue ordered by cumulative cost g(n) from start. It "
            "guarantees the optimal path for any non-negative edge weights, making "
            "it the backbone of GPS navigation worldwide."
        ),
        "principle": [
            "1.  Set dist[start] = 0, dist[all others] = infinity.",
            "2.  Push (0, start) onto a min-heap priority queue.",
            "3.  Pop node with LOWEST cost - this is now 'settled'.",
            "4.  For each neighbour: new_cost = current_cost + edge_cost.",
            "5.  If new_cost < dist[neighbour] → update and push to heap.",
            "6.  Repeat until goal is settled.",
        ],
        "complexity": [
            ("Time ",  "O((V+E) log V)", "With binary min-heap"),
            ("Space",  "O(V)          ", "Distance table + heap"),
        ],
        "optimal" : "YES - for any non-negative edge weights",
        "complete": "YES",
        "pros": [
            "Optimal for any non-negative cost graph",
            "Works on weighted road networks",
            "Foundation of all GPS route planning",
        ],
        "cons": [
            "Explores in all directions - no goal awareness",
            "Slower than A* on grid maps (no heuristic)",
            "On uniform grids: behaves identically to BFS",
        ],
        "slam_use" : "ROS costmap planning - grid cells have cost based on obstacle proximity (inflation radius). Dijkstra finds minimum-cost path through inflated costmap.",
        "adas_use" : "Road network routing (city to city or intersection to intersection). Core of HERE Maps, Google Maps, TomTom routing engines.",
        "visual_tip": "On this uniform-cost grid Dijkstra looks just like BFS - both expand as circles. The real difference appears on weighted maps where roads have different speeds/costs.",
    },
    "A* Manhattan": {
        "full_name": "A* with Manhattan Distance Heuristic",
        "category" : "Heuristic (Informed) Search",
        "definition": (
            "A* extends Dijkstra by adding a HEURISTIC h(n) - an estimate of "
            "remaining cost to the goal. It always expands the node with lowest "
            "f(n) = g(n) + h(n). Manhattan distance h = |dr| + |dc| is "
            "admissible (never overestimates) for 4-directional grid movement, "
            "guaranteeing an optimal path while exploring far fewer nodes."
        ),
        "principle": [
            "1.  f(n) = g(n) + h(n)",
            "    g(n) = actual cost from start to node n",
            "    h(n) = |row_n - row_goal| + |col_n - col_goal|",
            "2.  Push (f(start), start) onto min-heap.",
            "3.  Pop node with LOWEST f. If GOAL - done.",
            "4.  For each neighbour: compute new g and f.",
            "5.  If cheaper than known → update and push.",
            "6.  Heuristic MUST be admissible for optimality.",
        ],
        "complexity": [
            ("Time ",   "O(E log V)   ", "With perfect heuristic: O(path length)"),
            ("Space",   "O(V)         ", "Open set + closed set"),
            ("h(n)  ",  "Admissible?  ", "YES - Manhattan never overestimates 4-dir"),
        ],
        "optimal" : "YES - Manhattan heuristic is admissible for 4-dir movement",
        "complete": "YES",
        "pros": [
            "Much faster than Dijkstra in practice",
            "Heuristic guides search directly toward goal",
            "Industry standard for grid-based robot planning",
        ],
        "cons": [
            "4-directional movement only (no diagonals)",
            "Manhattan h is inadmissible with diagonal moves",
        ],
        "slam_use" : "ROS navigation stack global_planner (navfn package) - A* on the costmap. This is the most common global planner used in real robot deployments.",
        "adas_use" : "Lane-level path planning on HD maps. Grid-based parking lot and campus navigation systems.",
        "visual_tip": "The BLUE frontier forms a DIAMOND shape pointing toward the goal - the heuristic pulls the search in the right direction. Compare how many fewer cells it visits vs Dijkstra.",
    },
    "A* Euclidean": {
        "full_name": "A* with Euclidean Distance + 8-Directional Movement",
        "category" : "Heuristic (Informed) Search",
        "definition": (
            "Same algorithm as A* Manhattan, but uses h = sqrt(dr^2 + dc^2) "
            "and allows 8-directional movement including diagonals. Diagonal moves "
            "cost sqrt(2) ≈ 1.414. This produces shorter, more natural paths that "
            "better approximate how a real robot would move."
        ),
        "principle": [
            "1.  f(n) = g(n) + h(n)",
            "    h(n) = sqrt((r-goal_r)^2 + (c-goal_c)^2)",
            "2.  8 movement directions:",
            "    Straight: cost = 1.0",
            "    Diagonal: cost = 1.414 (sqrt 2)",
            "3.  Euclidean h is admissible for 8-dir movement.",
            "4.  Same expand loop as A* Manhattan.",
        ],
        "complexity": [
            ("Time ",   "O(E log V)   ", "Fewer nodes explored than Manhattan"),
            ("Space",   "O(V)         ", "Open set + closed set"),
            ("h(n)  ",  "Admissible?  ", "YES for 8-dir with diagonal cost sqrt(2)"),
        ],
        "optimal" : "YES - Euclidean heuristic admissible for 8-dir movement",
        "complete": "YES",
        "pros": [
            "Shorter, more natural diagonal paths",
            "Explores even fewer cells than Manhattan A*",
            "Better path quality for real robot motion",
        ],
        "cons": [
            "Slightly more computation per step (sqrt)",
            "Inadmissible if diagonal moves are disallowed",
        ],
        "slam_use" : "Smooth path generation on costmaps for robots that can rotate freely. Better path quality for differential-drive and holonomic robots.",
        "adas_use" : "Continuous-like grid trajectory planning. Autonomous parking systems where diagonal manoeuvres are natural.",
        "visual_tip": "The path takes DIAGONAL shortcuts - compare its length to A* Manhattan on the same maze. Also notice the frontier shape is more circular (Euclidean vs diamond).",
    },
    "D* Lite": {
        "full_name": "D* Lite - Dynamic A* (Lite version)",
        "category" : "Dynamic Replanning Algorithm",
        "definition": (
            "D* Lite solves the same problem as A* but is designed for "
            "environments that CHANGE during navigation. It plans backward "
            "from goal to start, then INCREMENTALLY REPAIRS the plan when "
            "obstacles are discovered - updating only affected nodes rather "
            "than replanning from scratch. Originally developed for Mars rovers."
        ),
        "principle": [
            "1.  Search backward: from GOAL toward START.",
            "2.  Maintain two values per node:",
            "    g(s)   = current cost estimate",
            "    rhs(s) = one-step lookahead (better estimate)",
            "    Node is 'inconsistent' when g(s) ≠ rhs(s).",
            "3.  Robot moves along the plan step by step.",
            "4.  When map changes (new obstacle found):",
            "    a. Mark affected nodes inconsistent.",
            "    b. Re-propagate ONLY changed region.",
            "    c. Full plan is repaired, not rebuilt.",
        ],
        "complexity": [
            ("Initial plan", "O((V+E) log V)", "Same as A*"),
            ("Per replan  ", "O(k log V)    ", "k = affected nodes (often tiny)"),
            ("Replan cost ", "Proportional  ", "to CHANGE SIZE, not map size"),
        ],
        "optimal" : "YES - always optimal given the current known map",
        "complete": "YES",
        "pros": [
            "Far faster replanning than full A* replan",
            "Scales to large maps with local changes",
            "Used on NASA Mars rovers (Spirit, Opportunity)",
        ],
        "cons": [
            "More complex to implement than A*",
            "Overhead of maintaining rhs values",
            "Overkill if the map never changes",
        ],
        "slam_use" : "SLAM live navigation - as LiDAR scans reveal new walls or remove old ones, D* Lite repairs the current plan locally. Standard in ROS navigation with dynamic maps.",
        "adas_use" : "When a pedestrian steps into the lane or a car brakes suddenly - D* Lite instantly repairs the planned trajectory without full recompute.",
        "visual_tip": "WATCH THE DEMO: Yellow path appears, then a NEW WALL (grey) is inserted mid-path. D* Lite clears and repairs the plan - only the affected portion gets re-explored. That's the whole point.",
    },
    "Potential Field": {
        "full_name": "Artificial Potential Field (APF)",
        "category" : "Reactive / Force-based Planning",
        "definition": (
            "APF models the robot as a particle moving in an artificial force "
            "field. The GOAL generates an attractive potential that pulls the "
            "robot toward it. Every OBSTACLE generates a repulsive potential "
            "that pushes the robot away. At each step the robot moves in the "
            "direction of the combined net force - no explicit path is searched."
        ),
        "principle": [
            "1.  Attractive force toward goal:",
            "    F_att = k_att * (goal - position)",
            "    Magnitude grows linearly with distance.",
            "2.  Repulsive force from each obstacle:",
            "    F_rep = k_rep*(1/d - 1/d0)*(1/d^2) * direction",
            "    Only active within influence radius d0.",
            "3.  Net force = F_att + sum(all F_rep)",
            "4.  Normalise force, move one step in that direction.",
            "5.  Repeat until within threshold of goal.",
            "6.  If stuck (|F|=0): add random kick to escape.",
        ],
        "complexity": [
            ("Per step", "O(obstacles)", "Force from each obstacle computed"),
            ("Steps   ", "O(path len) ", "Proportional to path distance"),
            ("Overall ", "< 1ms/step  ", "Real-time capable at 100+ Hz"),
        ],
        "optimal" : "NO - reactive method, not globally optimal",
        "complete": "NO - can get stuck in local minima (valleys in potential)",
        "pros": [
            "Extremely fast: real-time at 100+ Hz",
            "Smooth, natural-looking curved trajectories",
            "No grid needed: works in continuous space",
            "Naturally handles dynamic moving obstacles",
        ],
        "cons": [
            "LOCAL MINIMA: robot can get trapped in potential valleys",
            "Oscillations in narrow corridors",
            "No completeness or optimality guarantee",
            "k_att and k_rep need careful tuning",
        ],
        "slam_use" : "Local planner in ROS move_base - runs at sensor rate (10-50 Hz) to handle dynamic obstacles while A* handles global routing on the static costmap.",
        "adas_use" : "Real-time pedestrian and vehicle avoidance. Runs at 20-100 Hz on live LiDAR/camera detections. Used in Tesla Autopilot, Mobileye, Bosch ADAS systems.",
        "visual_tip": "The YELLOW path curves around obstacles organically - not a discrete grid search, but a continuous force flow. On the default maze it may jitter near dense walls (local minima). Try it on an open grid for the smoothest result.",
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# GRID
# ═══════════════════════════════════════════════════════════════════════════════
class Grid:
    def __init__(self, rows, cols):
        self.rows=rows; self.cols=cols
        self.cells=[[FREE]*cols for _ in range(rows)]
        self.start=(2,2); self.goal=(rows-3,cols-3)
        self.cells[self.start[0]][self.start[1]]=START
        self.cells[self.goal[0]][self.goal[1]]=GOAL

    def reset(self):
        self.cells=[[FREE]*self.cols for _ in range(self.rows)]
        self.cells[self.start[0]][self.start[1]]=START
        self.cells[self.goal[0]][self.goal[1]]=GOAL

    def clear_path(self):
        for r in range(self.rows):
            for c in range(self.cols):
                if self.cells[r][c] in (OPEN,CLOSED,PATH):
                    self.cells[r][c]=FREE
        self.cells[self.start[0]][self.start[1]]=START
        self.cells[self.goal[0]][self.goal[1]]=GOAL

    def is_free(self,r,c):
        return 0<=r<self.rows and 0<=c<self.cols and self.cells[r][c]!=WALL

    def draw(self, surf):
        for r in range(self.rows):
            for c in range(self.cols):
                pygame.draw.rect(surf, STATE_CLR[self.cells[r][c]],
                    (c*CELL+1,r*CELL+1,CELL-2,CELL-2), border_radius=2)
        for r in range(self.rows+1):
            pygame.draw.line(surf,GRID_LINE,(0,r*CELL),(COLS*CELL,r*CELL))
        for c in range(self.cols+1):
            pygame.draw.line(surf,GRID_LINE,(c*CELL,0),(c*CELL,ROWS*CELL))

# ═══════════════════════════════════════════════════════════════════════════════
# GENERATORS
# ═══════════════════════════════════════════════════════════════════════════════
D4=[(-1,0),(1,0),(0,-1),(0,1)]

def _bt(prev,start,goal):
    p,n=[],goal
    while n in prev: p.append(n); n=prev[n]
    if n==start: p.append(start); p.reverse(); return p
    return []

def gen_bfs(g):
    s,gl=g.start,g.goal
    q=deque([(s,[s])]); vis={s}
    while q:
        (r,c),path=q.popleft(); yield("close",(r,c))
        if (r,c)==gl:
            for p in path: yield("path",p)
            return
        for dr,dc in D4:
            nr,nc=r+dr,c+dc
            if g.is_free(nr,nc) and (nr,nc) not in vis:
                vis.add((nr,nc)); yield("open",(nr,nc))
                q.append(((nr,nc),path+[(nr,nc)]))
    yield("fail",None)

def gen_dfs(g):
    s,gl=g.start,g.goal
    stk=[(s,[s])]; vis=set()
    while stk:
        (r,c),path=stk.pop()
        if (r,c) in vis: continue
        vis.add((r,c)); yield("close",(r,c))
        if (r,c)==gl:
            for p in path: yield("path",p)
            return
        for dr,dc in D4:
            nr,nc=r+dr,c+dc
            if g.is_free(nr,nc) and (nr,nc) not in vis:
                yield("open",(nr,nc)); stk.append(((nr,nc),path+[(nr,nc)]))
    yield("fail",None)

def gen_dijkstra(g):
    s,gl=g.start,g.goal
    dist={s:0}; prev={}; hp=[(0,s)]; done=set()
    while hp:
        cost,(r,c)=heapq.heappop(hp)
        if (r,c) in done: continue
        done.add((r,c)); yield("close",(r,c))
        if (r,c)==gl:
            for p in _bt(prev,s,gl): yield("path",p)
            return
        for dr,dc in D4:
            nr,nc=r+dr,c+dc
            if g.is_free(nr,nc) and (nr,nc) not in done:
                nc2=cost+1
                if nc2<dist.get((nr,nc),1e18):
                    dist[(nr,nc)]=nc2; prev[(nr,nc)]=(r,c)
                    yield("open",(nr,nc)); heapq.heappush(hp,(nc2,(nr,nc)))
    yield("fail",None)

def _hm(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
def _he(a,b): return math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2)

def gen_astar(g,h,dirs):
    s,gl=g.start,g.goal
    gv={s:0}; prev={}; hp=[(h(s,gl),s)]; done=set()
    while hp:
        f,(r,c)=heapq.heappop(hp)
        if (r,c) in done: continue
        done.add((r,c)); yield("close",(r,c))
        if (r,c)==gl:
            for p in _bt(prev,s,gl): yield("path",p)
            return
        for step in dirs:
            dr,dc=step[0],step[1]; mc=step[2] if len(step)==3 else 1.0
            nr,nc=r+dr,c+dc
            if g.is_free(nr,nc) and (nr,nc) not in done:
                ng=gv[(r,c)]+mc
                if ng<gv.get((nr,nc),1e18):
                    gv[(nr,nc)]=ng; prev[(nr,nc)]=(r,c)
                    yield("open",(nr,nc)); heapq.heappush(hp,(ng+h((nr,nc),gl),(nr,nc)))
    yield("fail",None)

def gen_astar_m(g): return gen_astar(g,_hm,D4)
def gen_astar_e(g):
    d8=[(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),
        (-1,-1,1.414),(-1,1,1.414),(1,-1,1.414),(1,1,1.414)]
    return gen_astar(g,_he,d8)

def gen_dstar(g):
    from algorithms.dstar_lite import DStarLite
    ig=[[1 if g.cells[r][c]==WALL else 0
         for c in range(g.cols)] for r in range(g.rows)]
    pl=DStarLite(ig,g.start,g.goal)
    pl.compute_shortest_path()
    path=pl.get_path()
    if not path: yield("fail",None); return
    for cell in path: yield("close",cell)
    for p in path:    yield("path",p)
    yield("pause",50)
    if len(path)>4:
        mid=path[len(path)//2]
        if mid!=g.start and mid!=g.goal:
            yield("wall",mid)
            pl.update_obstacle(mid,True)
            pl.compute_shortest_path()
            np2=pl.get_path()
            yield("clear_path",None)
            if np2:
                for cell in np2: yield("close",cell)
                for p in np2:    yield("path",p)
            else: yield("fail",None)

def gen_apf(g):
    """
    Potential Field - works well on open grids.
    Uses finer continuous steps so it actually reaches the goal.
    """
    start,goal=g.start,g.goal
    # Collect obstacle centres (in grid coords)
    obs=[(r,c) for r in range(g.rows) for c in range(g.cols)
         if g.cells[r][c]==WALL]
    pos=[float(start[0]),float(start[1])]
    seen=set(); path_cells=[]

    # Tuning - stronger attraction, moderate repulsion
    K_ATT = 2.0
    K_REP = 150.0
    D0    = 3.5      # influence radius in cells
    STEP  = 0.25
    MAX_IT= 6000

    for iteration in range(MAX_IT):
        cr=int(round(pos[0])); cc=int(round(pos[1]))
        cell=(max(0,min(g.rows-1,cr)), max(0,min(g.cols-1,cc)))
        if cell not in seen:
            seen.add(cell); path_cells.append(cell)
            if cell==goal: yield("close",cell); break
            yield("open",cell)

        # Attractive force
        dr_=goal[0]-pos[0]; dc_=goal[1]-pos[1]
        d_goal=math.sqrt(dr_**2+dc_**2)
        if d_goal<0.4: break
        fr=K_ATT*dr_; fc=K_ATT*dc_

        # Repulsive forces
        for (or_,oc) in obs:
            dr=pos[0]-or_; dc=pos[1]-oc
            d=math.sqrt(dr**2+dc**2)
            if 0<d<D0:
                coeff=K_REP*(1.0/d-1.0/D0)/(d*d)
                fr+=coeff*(dr/d); fc+=coeff*(dc/d)

        mag=math.sqrt(fr**2+fc**2)
        if mag<1e-4:
            # Local minimum - random kick
            angle=random.uniform(0,2*math.pi)
            fr=math.cos(angle); fc=math.sin(angle); mag=1.0

        pos[0]=max(0,min(g.rows-1, pos[0]+STEP*fr/mag))
        pos[1]=max(0,min(g.cols-1, pos[1]+STEP*fc/mag))

    for p in path_cells: yield("path",p)

ALGO_GEN={
    "BFS":gen_bfs,"DFS":gen_dfs,"Dijkstra":gen_dijkstra,
    "A* Manhattan":gen_astar_m,"A* Euclidean":gen_astar_e,
    "D* Lite":gen_dstar,"Potential Field":gen_apf,
}

# ═══════════════════════════════════════════════════════════════════════════════
# TEXT WRAP
# ═══════════════════════════════════════════════════════════════════════════════
def wrap(text, font, max_w):
    words=text.split(); lines=[]; line=""
    for w in words:
        t=(line+" "+w).strip()
        if font.size(t)[0]<=max_w: line=t
        else:
            if line: lines.append(line)
            line=w
    if line: lines.append(line)
    return lines

# ═══════════════════════════════════════════════════════════════════════════════
# PANEL  (RUN + INFO tabs)
# ═══════════════════════════════════════════════════════════════════════════════
class Panel:
    TAB_RUN=0; TAB_INFO=1
    TAB_H  =38
    BTN_H  =32; BTN_G=5; BTN_Y0=84

    def __init__(self,x,w):
        self.x=x; self.w=w
        self.algo_idx=3; self.tab=self.TAB_RUN
        self.speed_idx=2; self.speeds=[1,2,4,8,20,50,150]
        self.info_scroll=0

    def selected(self): return ALGOS[self.algo_idx][0]
    def accel(self):    return self.speeds[self.speed_idx]

    # ── hit tests ──────────────────────────────────────────────────────────────
    def hit_tab(self,pos):
        tw=self.w//2
        if pos[1]<self.TAB_H:
            if self.x<=pos[0]<self.x+tw:    return self.TAB_RUN
            if self.x+tw<=pos[0]<self.x+self.w: return self.TAB_INFO
        return -1

    def hit_algo(self,pos):
        for i in range(len(ALGOS)):
            if self._btn(i).collidepoint(pos): return i
        return -1

    def _btn(self,i):
        return pygame.Rect(self.x+8, self.BTN_Y0+i*(self.BTN_H+self.BTN_G),
                           self.w-16, self.BTN_H)

    def scroll_info(self,dy): self.info_scroll=max(0,self.info_scroll+dy)

    # ── master draw ────────────────────────────────────────────────────────────
    def draw(self,surf,fonts,status,stats,running):
        fb,fm,fs=fonts
        # panel background
        pygame.draw.rect(surf,PANEL_BG,(self.x,0,self.w,WIN_H))
        pygame.draw.line(surf,PANEL_BORDER,(self.x,0),(self.x,WIN_H),2)

        # ── tabs ──
        tw=self.w//2
        for i,lbl in enumerate(["  RUN","  INFO"]):
            tx=self.x+i*tw
            active=(i==self.tab)
            pygame.draw.rect(surf,TAB_A_BG if active else TAB_I_BG,
                             (tx,0,tw,self.TAB_H))
            pygame.draw.line(surf,PANEL_BORDER,(tx,self.TAB_H),(tx+tw,self.TAB_H),1)
            if not active:
                pygame.draw.line(surf,PANEL_BORDER,(tx+tw-1,0),(tx+tw-1,self.TAB_H),1)
            col=TAB_A_FG if active else TAB_I_FG
            ts=fm.render(lbl,True,col)
            surf.blit(ts,(tx+(tw-ts.get_width())//2,(self.TAB_H-ts.get_height())//2))
            if active:
                pygame.draw.line(surf,CAC,(tx+6,self.TAB_H-2),(tx+tw-6,self.TAB_H-2),2)

        if self.tab==self.TAB_RUN:
            self._draw_run(surf,fonts,status,stats,running)
        else:
            self._draw_info(surf,fonts)

    # ── RUN TAB ────────────────────────────────────────────────────────────────
    def _draw_run(self,surf,fonts,status,stats,running):
        fb,fm,fs=fonts
        sx=self.x+12; mouse=pygame.mouse.get_pos()

        y=self.TAB_H+10
        surf.blit(fs.render("SELECT ALGORITHM  (keys 1-7)",True,CDM),(sx,y)); y+=17

        for i,(name,key) in enumerate(ALGOS):
            r=self._btn(i)
            act=(i==self.algo_idx); hov=r.collidepoint(mouse) and not act
            bg=BTN_ACT if act else(BTN_HOV if hov else BTN_IDLE)
            brd=ALGO_CLR[name] if act else BTN_BRD
            tc=CW if act or hov else CDM
            pygame.draw.rect(surf,bg,r,border_radius=5)
            pygame.draw.rect(surf,brd,r,1,border_radius=5)
            pygame.draw.circle(surf,ALGO_CLR[name],(r.x+14,r.centery),4)
            ks=fs.render(key,True,CDM)
            surf.blit(ks,(r.right-18,r.centery-ks.get_height()//2))
            ns=fm.render(name,True,tc)
            surf.blit(ns,(r.x+26,r.centery-ns.get_height()//2))

        y=self.BTN_Y0+len(ALGOS)*(self.BTN_H+self.BTN_G)+10

        def div(yy):
            pygame.draw.line(surf,DIVIDER,(self.x+6,yy),(self.x+self.w-6,yy))
            return yy+10

        y=div(y)

        # Stats
        surf.blit(fs.render("LIVE STATS",True,CDM),(sx,y)); y+=17
        for lbl,val,col in stats:
            surf.blit(fs.render(lbl+":",True,CDM),(sx,y))
            vs=fm.render(str(val),True,col)
            surf.blit(vs,(self.x+self.w-vs.get_width()-14,y))
            y+=17
        y+=4; y=div(y)

        # Speed
        surf.blit(fs.render("ANIMATION SPEED",True,CDM),(sx,y))
        sv=fm.render(f"{self.accel()}x",True,CAC)
        surf.blit(sv,(self.x+self.w-sv.get_width()-14,y)); y+=20
        bw=self.w-28
        pygame.draw.rect(surf,(30,42,64),(sx,y,bw,6),border_radius=3)
        fill=int(bw*self.speed_idx/(len(self.speeds)-1))
        pygame.draw.rect(surf,CAC,(sx,y,fill,6),border_radius=3)
        y+=14
        surf.blit(fs.render("[+] faster   [-] slower",True,CDM),(sx,y)); y+=16
        y=div(y)

        # Controls
        surf.blit(fs.render("CONTROLS",True,CDM),(sx,y)); y+=17
        ctrl=[
            ("SPACE",    "Run animated step-by-step"),
            ("ENTER",    "Run instantly"),
            ("R",        "Reset grid & maze"),
            ("C",        "Clear path only"),
            ("TAB",      "Switch RUN / INFO panel"),
            ("1 - 7",    "Select algorithm"),
            ("ESC",      "Quit"),
            ("",""),
            ("LMB drag", "Draw wall"),
            ("RMB drag", "Erase wall"),
            ("S + LMB",  "Move START (green)"),
            ("G + LMB",  "Move GOAL  (red)"),
        ]
        for k,d in ctrl:
            if k=="":
                y+=4; continue
            ks=fs.render(k,True,CAC)
            surf.blit(ks,(sx,y))
            surf.blit(fs.render(d,True,CDM),(sx+100,y)); y+=16
        y=div(y)

        # Legend
        surf.blit(fs.render("COLOUR LEGEND",True,CDM),(sx,y)); y+=17
        legend=[
            (CELL_START,"Start (S+click to move)"),
            (CELL_GOAL, "Goal  (G+click to move)"),
            (CELL_WALL, "Wall  (click to draw)"),
            (CELL_OPEN, "Frontier / open set"),
            (CELL_CLOSED,"Visited / settled"),
            (CELL_PATH, "Final path"),
        ]
        for col,lbl in legend:
            pygame.draw.rect(surf,col,(sx,y+2,14,13),border_radius=2)
            surf.blit(fs.render(lbl,True,CDM),(sx+20,y)); y+=17

        # Status bar
        by=WIN_H-38
        pygame.draw.rect(surf,(18,26,44),(self.x+6,by,self.w-12,30),border_radius=6)
        pygame.draw.rect(surf,PANEL_BORDER,(self.x+6,by,self.w-12,30),1,border_radius=6)
        if "found" in status.lower() or "done" in status.lower(): sc=CGR
        elif "fail" in status.lower() or "stuck" in status.lower(): sc=CRD
        elif "running" in status.lower(): sc=CYL
        else: sc=CDM
        if running:
            t=(pygame.time.get_ticks()%800)/800
            a=int(150+105*math.sin(t*2*math.pi))
            dot=pygame.Surface((10,10),pygame.SRCALPHA)
            pygame.draw.circle(dot,(*CYL,a),(5,5),4)
            surf.blit(dot,(self.x+12,by+10))
            tx2=self.x+26
        else: tx2=self.x+12
        mxc=(self.w-34)//max(fs.size("A")[0],1)
        st=status if len(status)<=mxc else status[:mxc-2]+".."
        surf.blit(fs.render(st,True,sc),(tx2,by+9))

    # ── INFO TAB ───────────────────────────────────────────────────────────────
    def _draw_info(self,surf,fonts):
        fb,fm,fs=fonts
        name=self.selected()
        info=ALGO_INFO[name]
        ac  =ALGO_CLR[name]

        # ── render onto a tall offscreen surface ──
        IW  = self.w-28          # inner text width
        CSX = 10                 # content surface x offset for text
        CONTENT_H=3000
        cs=pygame.Surface((self.w,CONTENT_H)); cs.fill(PANEL_BG)
        cy=12

        def line_h(font): return font.get_linesize()+2

        def put(text,font,color,indent=0):
            nonlocal cy
            for ln in wrap(text,font,IW-indent):
                s=font.render(ln,True,color)
                cs.blit(s,(CSX+indent,cy))
                cy+=line_h(font)
            cy+=2

        def hdr(title,color=CDM):
            nonlocal cy
            cy+=8
            pygame.draw.line(cs,DIVIDER,(6,cy),(self.w-6,cy))
            cy+=6
            ts=fs.render(title,True,color)
            cs.blit(ts,(CSX,cy)); cy+=line_h(fs)+2

        # ── Header ──
        ns=fb.render(name,True,ac)
        cs.blit(ns,(CSX,cy)); cy+=ns.get_height()+4
        fns=fm.render(info["full_name"],True,CW)
        cs.blit(fns,(CSX,cy)); cy+=fns.get_height()+4
        # category pill
        pill_w=IW; pill_h=22
        pygame.draw.rect(cs,(ac[0]//5,ac[1]//5,ac[2]//5),(CSX,cy,pill_w,pill_h),border_radius=5)
        pygame.draw.rect(cs,ac,(CSX,cy,pill_w,pill_h),1,border_radius=5)
        cats=fs.render(info["category"],True,ac)
        cs.blit(cats,(CSX+(pill_w-cats.get_width())//2,cy+4))
        cy+=pill_h+10

        # ── Definition ──
        hdr("DEFINITION")
        put(info["definition"],fs,CW)

        # ── Working Principle ──
        hdr("WORKING PRINCIPLE")
        for step in info["principle"]:
            put(step,fs,CW,indent=6); cy+=1

        # ── Complexity ──
        hdr("COMPLEXITY")
        for lbl,val,note in info["complexity"]:
            ls=fs.render(lbl,True,CDM)
            vs=fm.render(val,True,CYL)
            cs.blit(ls,(CSX,cy))
            cs.blit(vs,(CSX+90,cy))
            cy+=max(ls.get_height(),vs.get_height())+2
            put(note,fs,CDM,indent=90); cy+=1

        # ── Properties ──
        hdr("PROPERTIES")
        for lbl,val in [("Optimal :",info["optimal"]),("Complete:",info["complete"])]:
            ls=fs.render(lbl,True,CDM)
            cs.blit(ls,(CSX,cy))
            iy=val.startswith("YES"); ay="Asymptotic" in val
            col=CGR if iy else(COR if ay else CRD)
            for ln in wrap(val,fs,IW-80):
                vs=fs.render(ln,True,col)
                cs.blit(vs,(CSX+80,cy)); cy+=line_h(fs)
            cy+=2

        # ── Pros ──
        hdr("PROS",CGR)
        for p in info["pros"]:
            cs.blit(fm.render("✓",True,CGR),(CSX,cy))
            put(p,fs,CW,indent=18); cy-=2
        cy+=4

        # ── Cons ──
        hdr("CONS",CRD)
        for p in info["cons"]:
            cs.blit(fm.render("✗",True,CRD),(CSX,cy))
            put(p,fs,CW,indent=18); cy-=2
        cy+=4

        # ── SLAM use ──
        hdr("SLAM USE")
        put(info["slam_use"],fs,CW)

        # ── ADAS use ──
        hdr("ADAS USE")
        put(info["adas_use"],fs,CW)

        # ── Visual tip ──
        hdr("WHAT TO WATCH ON THE GRID",CAC)
        # Highlighted box
        tip_lines=wrap(info["visual_tip"],fs,IW-16)
        bh=len(tip_lines)*line_h(fs)+10
        pygame.draw.rect(cs,(20,30,52),(CSX,cy,IW,bh),border_radius=5)
        pygame.draw.rect(cs,CAC,(CSX,cy,IW,bh),1,border_radius=5)
        cy+=6
        for ln in tip_lines:
            ts=fs.render(ln,True,CAC)
            cs.blit(ts,(CSX+8,cy)); cy+=line_h(fs)
        cy+=10

        # ── Scroll & blit ──
        clip_h=WIN_H-self.TAB_H
        max_sc=max(0,cy-clip_h+10)
        self.info_scroll=max(0,min(self.info_scroll,max_sc))

        dest=pygame.Surface((self.w,clip_h))
        dest.fill(PANEL_BG)
        dest.blit(cs,(0,-self.info_scroll))
        surf.blit(dest,(self.x,self.TAB_H))

        # scrollbar
        if max_sc>0:
            th=max(30,int(clip_h*clip_h/(cy+1)))
            ty=int((self.info_scroll/max_sc)*(clip_h-th)) if max_sc else 0
            pygame.draw.rect(surf,(28,38,58),(self.x+self.w-7,self.TAB_H,5,clip_h),border_radius=2)
            pygame.draw.rect(surf,CAC,(self.x+self.w-7,self.TAB_H+ty,5,th),border_radius=2)
        # scroll hint
        if max_sc>0 and self.info_scroll<10:
            hs=fs.render("↓ scroll for more",True,CDM)
            surf.blit(hs,(self.x+(self.w-hs.get_width())//2, self.x+self.TAB_H+clip_h-22))

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _apply(grid,et,cell,ec,pl):
    if et=="open" and cell:
        r,c=cell
        if grid.cells[r][c] not in(START,GOAL): grid.cells[r][c]=OPEN
        ec+=1
    elif et=="close" and cell:
        r,c=cell
        if grid.cells[r][c] not in(START,GOAL): grid.cells[r][c]=CLOSED
    elif et=="path" and cell:
        r,c=cell
        if grid.cells[r][c] not in(START,GOAL): grid.cells[r][c]=PATH
        pl+=1
    elif et=="wall" and cell:
        r,c=cell; grid.cells[r][c]=WALL
    elif et=="clear_path":
        grid.clear_path(); pl=0
    return ec,pl

def _draw_cell(grid,pos,keys):
    r,c=pos[1]//CELL,pos[0]//CELL
    if not(0<=r<ROWS and 0<=c<COLS) or pos[0]>=COLS*CELL: return
    if keys[pygame.K_s]:
        if grid.cells[r][c]!=GOAL:
            or_,oc=grid.start; grid.cells[or_][oc]=FREE
            grid.start=(r,c); grid.cells[r][c]=START
    elif keys[pygame.K_g]:
        if grid.cells[r][c]!=START:
            or_,oc=grid.goal; grid.cells[or_][oc]=FREE
            grid.goal=(r,c); grid.cells[r][c]=GOAL
    elif grid.cells[r][c] not in(START,GOAL):
        grid.cells[r][c]=WALL

def _stats(algo,ec,pl,ms):
    return [
        ("Algorithm",algo,    CAC),
        ("Explored", ec,      CW),
        ("Path len", pl,      CGR if pl!="-" else CW),
        ("Time ms",  ms,      CW),
    ]

def _maze(grid):
    segs=[
        [(5,c) for c in range(2,18)],
        [(9,c) for c in range(6,28)],
        [(14,c) for c in range(2,16)],
        [(18,c) for c in range(10,32)],
        [(r,7) for r in range(7,18)],
        [(r,18) for r in range(2,12)],
        [(r,28) for r in range(9,20)],
        [(r,14) for r in range(15,22)],
    ]
    gaps={(5,9),(5,14),(9,11),(9,22),(14,6),(14,13),(18,16),(18,28),
          (12,7),(17,18),(10,28)}
    for seg in segs:
        for(r,c) in seg:
            if(r,c) not in gaps and(r,c)!=grid.start and(r,c)!=grid.goal:
                grid.cells[r][c]=WALL

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    pygame.init()
    screen=pygame.display.set_mode((WIN_W,WIN_H))
    pygame.display.set_caption("Path Planning Visualizer - SLAM & ADAS")
    clock=pygame.time.Clock()

    # Fonts - bigger than before
    fb=pygame.font.SysFont("Consolas",17,bold=True)
    fm=pygame.font.SysFont("Consolas",14,bold=True)
    fs=pygame.font.SysFont("Consolas",13)
    fonts=(fb,fm,fs)

    grid =Grid(ROWS,COLS)
    panel=Panel(COLS*CELL,PANEL_W)
    _maze(grid)

    gen=None; running=False
    status="Pick algorithm → press SPACE to run"
    stats=_stats("-",0,"-","-")
    ec=pl=0; t0=0
    drawing=False; erasing=False

    while True:
        clock.tick(FPS)
        keys=pygame.key.get_pressed()
        mp=pygame.mouse.get_pos()

        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: pygame.quit(); sys.exit()

            if ev.type==pygame.MOUSEWHEEL:
                if mp[0]>=COLS*CELL and panel.tab==Panel.TAB_INFO:
                    panel.scroll_info(-ev.y*28)

            if ev.type==pygame.KEYDOWN:
                if ev.key==pygame.K_ESCAPE: pygame.quit(); sys.exit()
                if ev.key==pygame.K_TAB:
                    panel.tab=Panel.TAB_INFO if panel.tab==Panel.TAB_RUN else Panel.TAB_RUN
                    panel.info_scroll=0
                for i,(name,key) in enumerate(ALGOS):
                    if ev.key==getattr(pygame,"K_"+key,None):
                        panel.algo_idx=i; panel.info_scroll=0
                        running=False; gen=None
                        status=f"Selected: {name}  |  SPACE = run  |  TAB = info"
                if ev.key in(pygame.K_EQUALS,pygame.K_PLUS):
                    panel.speed_idx=min(panel.speed_idx+1,len(panel.speeds)-1)
                if ev.key==pygame.K_MINUS:
                    panel.speed_idx=max(panel.speed_idx-1,0)
                if ev.key==pygame.K_r:
                    grid.reset(); _maze(grid)
                    running=False; gen=None; ec=pl=0
                    stats=_stats("-",0,"-","-"); status="Grid reset."
                if ev.key==pygame.K_c:
                    grid.clear_path(); running=False; gen=None; ec=pl=0
                    stats=_stats(panel.selected(),0,"-","-"); status="Path cleared."
                if ev.key==pygame.K_SPACE and not running:
                    grid.clear_path()
                    algo=panel.selected()
                    gen=ALGO_GEN[algo](grid)
                    running=True; ec=pl=0; t0=time.perf_counter()
                    status=f"Running {algo}..."
                    stats=_stats(algo,0,"-","-")
                    panel.tab=Panel.TAB_RUN
                if ev.key==pygame.K_RETURN and not running:
                    grid.clear_path(); algo=panel.selected()
                    g2=ALGO_GEN[algo](grid); tt=time.perf_counter()
                    ec2=pl2=0
                    for et,cell in g2: ec2,pl2=_apply(grid,et,cell,ec2,pl2)
                    ms=(time.perf_counter()-tt)*1000
                    status=f"{algo} done - {pl2} steps, {ec2} explored"
                    stats=_stats(algo,ec2,pl2,f"{ms:.1f}")
                    running=False; gen=None

            if ev.type==pygame.MOUSEBUTTONDOWN:
                if ev.button==1:
                    t=panel.hit_tab(mp)
                    if t>=0: panel.tab=t; panel.info_scroll=0
                    elif panel.tab==Panel.TAB_RUN:
                        idx=panel.hit_algo(mp)
                        if idx>=0:
                            panel.algo_idx=idx; panel.info_scroll=0
                            running=False; gen=None
                            status=f"Selected: {ALGOS[idx][0]}  |  SPACE = run"
                    drawing=True
                    if mp[0]<COLS*CELL: _draw_cell(grid,mp,keys)
                elif ev.button==3: erasing=True

            if ev.type==pygame.MOUSEBUTTONUP:
                if ev.button==1: drawing=False
                if ev.button==3: erasing=False

        if drawing and not running and mp[0]<COLS*CELL:
            _draw_cell(grid,mp,keys)
        if erasing and not running:
            r,c=mp[1]//CELL,mp[0]//CELL
            if 0<=r<ROWS and 0<=c<COLS and grid.cells[r][c]==WALL:
                grid.cells[r][c]=FREE

        if running and gen:
            done=False
            for _ in range(panel.accel()):
                try:
                    et,cell=next(gen)
                    ec,pl=_apply(grid,et,cell,ec,pl)
                    if et=="pause": break
                except StopIteration:
                    ms=(time.perf_counter()-t0)*1000
                    algo=panel.selected()
                    status=(f"✓ Path found!  {pl} steps  |  {ec} explored"
                            if pl>0 else "✗ No path found!")
                    stats=_stats(algo,ec,pl if pl else "-",f"{ms:.1f}")
                    running=False; gen=None; done=True; break
            if not done and running:
                ms=(time.perf_counter()-t0)*1000
                stats=_stats(panel.selected(),ec,pl if pl else "-",f"{ms:.1f}")
                status=f"Running {panel.selected()}... ({ec} explored)"

        # ── render ──
        screen.fill(BG)
        gs=pygame.Surface((COLS*CELL,ROWS*CELL)); gs.fill(BG)
        grid.draw(gs); screen.blit(gs,(0,0))
        panel.draw(screen,fonts,status,stats,running)
        pygame.display.flip()

if __name__=="__main__":
    main()
