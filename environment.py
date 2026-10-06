""" Generate random 25m x 25m environments with rectangular obstacles and robot start/goal pairs.

Run directly to write a benchmark set of environments for every setting in SETTINGS."""

import argparse
import json
import os

import numpy as np
from scipy import ndimage

# Environment rules
SIDE = 25.0
N_OBSTACLES = 6
CORRIDOR = 3.0
MIN_CONTACT = 0.5
P_ATTACH = 0.5
CLEARANCE = 1.0
ROBOT_SEPARATION = 2.0
ROUTE_CLEARANCE = 1.5
MIN_START_GOAL = 10.0
GRID = 0.05
ASPECT = (0.5, 2.0)

SETTINGS = [
    (10, 4, 0.05), (20, 4, 0.05), (30, 4, 0.05), (40, 4, 0.05),
    (10, 2, 0.05), (10, 7, 0.05), (10, 10, 0.05),
    (30, 4, 0.01), (30, 4, 0.025), (30, 4, 0.1)
]

def _separation(a, b):
    dx = abs(a[0] - b[0]) - a[2] - b[2]
    dy = abs(a[1] - b[1]) - a[3] - b[3]
    if dx < -1e-9 and dy < -1e-9:
        return -1.0
    return float(np.hypot(max(dx, 0.0), max(dy, 0.0)))

def _allowed(gap):
    return abs(gap) <= 1e-9 or gap >= CORRIDOR - 1e-9

def _fits(rect, placed):
    cx, cy, w, h = rect
    edges = [cx - w, SIDE - cx - w, cy - h, SIDE - cy - h]
    if min(edges) < -1e-9 or not all(_allowed(g) for g in edges):
        return False
    return all(_allowed(_separation(rect, o)) for o in placed)

def _proposal(rng, w, h, placed):
    if rng.uniform() < P_ATTACH:
        targets = ["edge"] * 4 + [o for o in placed]
        t = targets[rng.integers(len(targets))]
        side = rng.integers(4)
        if isinstance(t, str):
            if side == 0:
                return w, rng.uniform(h, SIDE - h)
            if side == 1:
                return SIDE - w, rng.uniform(h, SIDE - h)
            if side == 2:
                return rng.uniform(w, SIDE - w), h
            return rng.uniform(w, SIDE - w), SIDE - h
        ox, oy, ow, oh = t
        if side < 2:
            cx = ox + (ow + w) * (1 if side == 0 else -1)
            cy = rng.uniform(oy - oh - h + MIN_CONTACT, oy + oh + h - MIN_CONTACT)
        else:
            cy = oy + (oh + h) * (1 if side == 2 else -1)
            cx = rng.uniform(ox - ow - w + MIN_CONTACT, ox + ow + w - MIN_CONTACT)
        return cx, cy
    return rng.uniform(w, SIDE - w), rng.uniform(h, SIDE - h)

def place_obstacles(rng, occupancy):
    total = occupancy / 100.0 * SIDE * SIDE
    for _ in range(2000):
        shares = rng.dirichlet(np.full(N_OBSTACLES, 4.0))
        aspect = np.exp(rng.uniform(np.log(ASPECT[0]), np.log(ASPECT[1]), N_OBSTACLES))
        widths = np.sqrt(total * shares * aspect)
        heights = total * shares / widths
        if widths.max() > SIDE or heights.max() > SIDE:
            continue
        placed = []
        for k in np.argsort(-widths * heights):
            w, h = widths[k] / 2, heights[k] / 2
            for _ in range(1000):
                cx, cy = _proposal(rng, w, h, placed)
                if _fits((cx, cy, w, h), placed):
                    placed.append((float(cx), float(cy), float(w), float(h)))
                    break
            else:
                break
        if len(placed) == N_OBSTACLES:
            return [list(o) for o in placed]
    raise RuntimeError("Could not place obstacles")

def clearance_map(obstacles):
    n = int(round(SIDE / GRID))
    c = (np.arange(n) + 0.5) * GRID
    X, Y = np.meshgrid(c, c, indexing="ij")
    dist = np.minimum.reduce([X, Y, SIDE - X, SIDE - Y])
    for cx, cy, w, h in obstacles:
        dx = np.maximum(np.abs(X - cx) - w, 0.0)
        dy = np.maximum(np.abs(Y - cy) - h, 0.0)
        dist = np.minimum(dist, np.hypot(dx, dy))
    return X, Y, dist

def point_clearance(p, obstacles):
    d = min(p[0], p[1], SIDE - p[0], SIDE - p[1])
    for cx, cy, w, h in obstacles:
        d = min(d, np.hypot(max(abs(p[0] - cx) - w, 0.0), max(abs(p[1] - cy) - h, 0.0)))
    return d

def place_robots(rng, obstacles, n_robots):
    X, Y, dist = clearance_map(obstacles)
    core = dist >= ROUTE_CLEARANCE + GRID
    near_ok = dist >= CLEARANCE
    cells = np.argwhere(dist >= CLEARANCE + GRID)

    def connected(s, g):
        local = near_ok & (((X - s[0]) ** 2 + (Y - s[1]) ** 2 <= CLEARANCE ** 2)
                            | ((X - g[0]) ** 2 + (Y - g[1]) ** 2 <= CLEARANCE ** 2))
        labels, _ = ndimage.label(core | local)
        ls = labels[min(int(s[0] / GRID), len(X) - 1), min(int(s[1] / GRID), len(X) - 1)]
        lg = labels[min(int(g[0] / GRID), len(X) - 1), min(int(g[1] / GRID), len(X) - 1)]
        return ls != 0 and ls == lg

    def sample():
        i, j = cells[rng.integers(len(cells))]
        return (round(float(X[i, j] + rng.uniform(-GRID / 2, GRID / 2)), 2),
                round(float(Y[i, j] + rng.uniform(-GRID / 2, GRID / 2)), 2))

    for _ in range(200):
        points, starts, goals = [], [], []
        for _r in range(n_robots):
            for _try in range(2000):
                s, g = sample(), sample()
                if np.hypot(s[0] - g[0], s[1] - g[1]) < MIN_START_GOAL:
                    continue
                if point_clearance(s, obstacles) < CLEARANCE or point_clearance(g, obstacles) < CLEARANCE:
                    continue
                if any(np.hypot(p[0] - q[0], p[1] - q[1]) < ROBOT_SEPARATION for p in (s, g) for q in points):
                    continue
                if not connected(s, g):
                    continue
                points += [s, g]
                starts.append([s[0], s[1], 0.0, 0.0])
                goals.append([g[0], g[1], 0.0, 0.0])
                break
            else:
                break
        if len(starts) == n_robots:
            return starts, goals
    return None

def make_environment(rng, occupancy, n_robots, noise):
    for _ in range(100):
        obstacles = place_obstacles(rng, occupancy)
        robots = place_robots(rng, obstacles, n_robots)
        if robots is not None:
            starts, goals = robots
            return {
                "occupancy": occupancy, "area": int(SIDE * SIDE), "no_of_robots": n_robots,
                "noise": noise, "obstacles": obstacles, "x_start": starts, "x_end": goals,
            }
    raise RuntimeError(f"could not generate an environment for {occupancy, n_robots, noise}")

def random_environment(occupancy, n_robots, noise, seed=None):
    return make_environment(np.random.default_rng(seed), occupancy, n_robots, noise)

def load_environment(path):
    with open(path) as f:
        return json.load(f)

def save_environment(env, path):
    with open(path, "w") as f:
        json.dump(env, f, indent=4)

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="environments")
    ap.add_argument("--per-value", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    index = []
    n = 0
    for occupancy, n_robots, noise in SETTINGS:
        for _ in range(args.per_value):
            n += 1
            env = make_environment(rng, occupancy, n_robots, noise)
            with open(os.path.join(args.out, f"env_{n}.json"), "w") as f:
                json.dump(env, f, indent=4)
            index.append({"env": n, "occupancy": occupancy, "robots": n_robots, "noise": noise})
            print(f"env_{n}: occupancy {occupancy}%, {n_robots} robots, noise {noise}", flush=True)
        info = {"seed": args.seed, "per value": args.per_value, "side_m": SIDE,
                "obstacles_per_env": N_OBSTACLES, "corridor_m": CORRIDOR, "min_contact_m": MIN_CONTACT,
                "p_attach": P_ATTACH, "clearance_m": CLEARANCE, "robot_separation_m": ROBOT_SEPARATION, "route_clearance_m": ROUTE_CLEARANCE,
                "min_start_goal_m": MIN_START_GOAL, "reachability_grid_m": GRID, "obstacle_aspect_range": ASPECT, "environments": index}
        with open(os.path.join(args.out, "generation.json"), "w") as f:
            json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()