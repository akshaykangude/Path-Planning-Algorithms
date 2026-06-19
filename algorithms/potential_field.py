"""
Artificial Potential Field (APF) — Path Planning
==================================================
The robot is treated like a particle in a force field:
  - GOAL  creates an ATTRACTIVE force  → pulls the robot toward it
  - OBSTACLES create REPULSIVE forces  → push the robot away

The robot follows the gradient of the combined potential downhill
toward the goal while being repelled from obstacles.

Used in:
  - ADAS: real-time obstacle avoidance (fast, runs in milliseconds)
  - Industrial robot arms: online collision avoidance
  - Drone swarm coordination

Pros:
  ✅ Very fast (just compute gradient at current position)
  ✅ Smooth, natural-looking paths
  ✅ Works in continuous space

Cons:
  ❌ Local minima problem (robot can get stuck in a "valley")
  ❌ Oscillations in narrow passages
  ❌ No completeness guarantee

The Local Minima Problem
-------------------------
If there's a valley in the potential field that isn't the goal,
the robot gets stuck. Solutions:
  - Random perturbation (escape randomly, then re-apply APF)
  - Combine with global planner (A* for global, APF for local)
  - Navigation Functions (theoretically guarantee no local minima)

Author: Akshay
"""

import math


# ─── POTENTIAL FUNCTIONS ───────────────────────────────────────────────────────

def attractive_potential(pos, goal, k_att=1.0):
    """
    Simple parabolic attractive potential.
    U_att(q) = 0.5 * k_att * d(q, goal)²
    Gradient (force) points FROM pos TOWARD goal.
    """
    dx = goal[0] - pos[0]
    dy = goal[1] - pos[1]
    dist = math.sqrt(dx*dx + dy*dy)

    # Potential value
    U = 0.5 * k_att * dist**2

    # Gradient (negative gradient = direction to move)
    if dist < 1e-6:
        return U, (0.0, 0.0)
    fx = k_att * dx   # force in x
    fy = k_att * dy   # force in y
    return U, (fx, fy)


def repulsive_potential(pos, obstacle, k_rep=100.0, d0=15.0):
    """
    Repulsive potential from a single obstacle.
    U_rep = 0 if d > d0  (outside influence radius)
    U_rep = 0.5 * k_rep * (1/d - 1/d0)²  if d <= d0

    d0 : influence radius — only repel if closer than this
    """
    dx = pos[0] - obstacle[0]
    dy = pos[1] - obstacle[1]
    dist = math.sqrt(dx*dx + dy*dy)

    if dist > d0:
        return 0.0, (0.0, 0.0)

    if dist < 0.1:
        dist = 0.1   # avoid division by zero

    U = 0.5 * k_rep * (1.0/dist - 1.0/d0)**2

    # Gradient of repulsive potential
    coeff = k_rep * (1.0/dist - 1.0/d0) * (1.0/dist**2)
    fx = coeff * (dx / dist)
    fy = coeff * (dy / dist)

    return U, (fx, fy)


# ─── PLANNER ──────────────────────────────────────────────────────────────────

def potential_field_plan(start, goal, obstacles,
                         k_att=1.0, k_rep=500.0, d0=20.0,
                         step=1.0, max_steps=2000,
                         goal_threshold=3.0):
    """
    Follow the potential field gradient from start to goal.

    Parameters
    ----------
    start, goal   : (x, y)
    obstacles     : list of (x, y) obstacle point positions
    k_att         : attractive gain
    k_rep         : repulsive gain
    d0            : obstacle influence radius
    step          : movement step size per iteration
    max_steps     : safety limit
    goal_threshold: stop when within this distance of goal

    Returns
    -------
    path        : list of (x, y) waypoints
    potentials  : total potential at each step (for plotting)
    stuck       : True if robot got stuck in local minimum
    """
    pos = list(start)
    path = [tuple(pos)]
    potentials = []

    for iteration in range(max_steps):
        # Attractive force
        U_att, (fx_att, fy_att) = attractive_potential(pos, goal, k_att)

        # Sum of all repulsive forces
        fx_rep = fy_rep = U_rep = 0.0
        for obs in obstacles:
            U, (fx, fy) = repulsive_potential(pos, obs, k_rep, d0)
            fx_rep += fx
            fy_rep += fy
            U_rep  += U

        # Total force
        fx_total = fx_att + fx_rep
        fy_total = fy_att + fy_rep
        U_total  = U_att  + U_rep
        potentials.append(U_total)

        # Normalise force to step size
        force_mag = math.sqrt(fx_total**2 + fy_total**2)
        if force_mag < 1e-6:
            print(f"  APF: STUCK at {pos} (iteration {iteration}) — local minimum!")
            return path, potentials, True

        pos[0] += step * fx_total / force_mag
        pos[1] += step * fy_total / force_mag
        path.append(tuple(pos))

        # Check goal
        dx = pos[0] - goal[0]
        dy = pos[1] - goal[1]
        if math.sqrt(dx*dx + dy*dy) < goal_threshold:
            print(f"  APF: Goal reached in {iteration+1} steps!")
            return path, potentials, False

    print(f"  APF: max steps reached ({max_steps})")
    return path, potentials, True


# ─── EXAMPLES ──────────────────────────────────────────────────────────────────

def path_length(path):
    total = 0
    for i in range(1, len(path)):
        dx = path[i][0]-path[i-1][0]
        dy = path[i][1]-path[i-1][1]
        total += math.sqrt(dx*dx+dy*dy)
    return total


if __name__ == "__main__":

    print("=" * 60)
    print("EXAMPLE 1 — Simple obstacle avoidance")
    print("=" * 60)
    print("""
    Start (10,10) → Goal (90,90)
    Two obstacle clusters in between.
    """)

    obstacles = [
        (40, 40), (42, 38), (38, 42), (44, 44), (40, 36),
        (60, 60), (62, 58), (58, 62), (64, 64), (60, 56),
    ]

    path, pots, stuck = potential_field_plan(
        start=(10, 10), goal=(90, 90),
        obstacles=obstacles,
        k_att=1.0, k_rep=400.0, d0=18.0,
        step=1.5, max_steps=500
    )
    print(f"  Path length  : {path_length(path):.1f} units")
    print(f"  Waypoints    : {len(path)}")
    print(f"  Stuck?       : {stuck}")
    print(f"  Start → End  : {path[0]} → {path[-1]}")

    print()
    print("=" * 60)
    print("EXAMPLE 2 — Local Minimum Demo")
    print("=" * 60)
    print("""
    U-shaped obstacle: robot gets trapped in the concavity.
    This is the classic APF failure mode.
    """)

    # U-shape: open end faces the start, goal is behind it
    u_shape = (
        [(30, y) for y in range(20, 70)] +   # left arm
        [(70, y) for y in range(20, 70)] +   # right arm
        [(x, 70) for x in range(30, 71)]     # bottom of U
    )

    path2, pots2, stuck2 = potential_field_plan(
        start=(50, 5), goal=(50, 90),
        obstacles=u_shape,
        k_att=1.0, k_rep=300.0, d0=12.0,
        step=1.0, max_steps=300
    )
    print(f"  Stuck in local min? {stuck2}")
    print(f"  Robot ended up at  : ({path2[-1][0]:.1f}, {path2[-1][1]:.1f})")
    print(f"  Goal was at        : (50, 90)")

    print()
    print("=" * 60)
    print("EXAMPLE 3 — Escaping Local Minima (Random Perturbation)")
    print("=" * 60)

    import random
    random.seed(42)

    def apf_with_escape(start, goal, obstacles, max_restarts=5):
        pos = start
        full_path = []
        for attempt in range(max_restarts):
            path, pots, stuck = potential_field_plan(
                pos, goal, obstacles,
                k_att=1.0, k_rep=300.0, d0=12.0,
                step=1.0, max_steps=300
            )
            full_path.extend(path)
            if not stuck:
                return full_path, False
            # Perturb: add random kick to escape local min
            current = list(path[-1])
            current[0] += random.uniform(-15, 15)
            current[1] += random.uniform(-15, 15)
            pos = tuple(current)
            print(f"  Attempt {attempt+1}: stuck, perturbing to {pos}")
        return full_path, True

    path3, still_stuck = apf_with_escape((50, 5), (50, 90), u_shape)
    print(f"  Escaped? {not still_stuck}")
    print(f"  Total waypoints: {len(path3)}")

    print()
    print("=" * 60)
    print("ADAS CONTEXT — How APF is Used in Cars")
    print("=" * 60)
    print("""
  In ADAS (Advanced Driver Assistance Systems):

  GLOBAL PLANNER (A* / Dijkstra):
    - Plans route on road network (city → city, or lane-level)
    - Runs infrequently (when route is set or road changes)
    - Doesn't need to be real-time

  LOCAL PLANNER (Potential Field / MPC):
    - Runs at 10–100 Hz on the car's sensor data
    - Obstacles = detected pedestrians, cars, cyclists
    - Goal    = next waypoint from global planner
    - APF generates a smooth avoidance trajectory in <1ms
    - Used in: Tesla Autopilot, Mobileye, Bosch systems

  The two work together:
    A* gives the "rough route"
    APF makes it smooth and collision-free in real time
    """)
