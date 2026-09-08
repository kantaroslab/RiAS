#!/usr/bin/env python3
"""Run the risk-aware multi-agent planner on a single environment.

Usage:
    python run_single_env.py 7
    python run_single_env.py 7 --print-path
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from system import systemDescription as SystemDescription
from local_planner import LocalOptimalPlanner

MIN_INTER_AGENT_DIST = 0.5
ROLLOUT_HORIZON = 10
MAX_REITERATE = 5


# ----------------------------------------------------------------------
# Collision checking
# ----------------------------------------------------------------------
def position(x):
    """First two entries of a state, regardless of whether it is (4,) or (1, 4)."""
    return np.asarray(x).ravel()[:2]


def inter_agent_collision(x_check, min_dist=MIN_INTER_AGENT_DIST):
    for i in range(len(x_check)):
        for j in range(i + 1, len(x_check)):
            if np.linalg.norm(position(x_check[i]) - position(x_check[j])) < min_dist:
                return True
    return False


def obstacle_collision(x_check, obstacles):
    for x in x_check:
        px, py = position(x)
        for obs in obstacles:
            cx, cy, w, h = obs
            if cx - w <= px <= cx + w and cy - h <= py <= cy + h:
                return True
    return False


def check_correctness(x_check, obstacles):
    return not (
        inter_agent_collision(x_check) or obstacle_collision(x_check, obstacles)
    )


def roll_out(u, x_val, systems, obstacles, W0, horizon=ROLLOUT_HORIZON):
    """Propagate every agent for `horizon` steps under the tracking controller."""
    x = x_val
    for t in range(horizon):
        x_check = []
        for j in range(len(u)):
            val = x[j] - np.array(u[j][3])[:, t]
            inp = -np.array(u[j][4])[:, :, t] @ val.flatten()
            x_check.append(
                systems[j].A @ x[j].flatten()
                + systems[j].B @ inp
                + np.random.multivariate_normal([0, 0, 0, 0], W0, 1)
            )

        if not check_correctness(x_check, obstacles):
            return None, True
        x = x_check
    return x_check, False


# ----------------------------------------------------------------------
# Planning + simulation for one environment
# ----------------------------------------------------------------------
def load_environment(env_dir, env_no):
    env_file = Path(env_dir) / f"env_{env_no}.json"
    if not env_file.is_file():
        raise FileNotFoundError(f"No environment file at {env_file}")
    with open(env_file, "r") as f:
        return json.load(f)


def plan(data, risk_threshold):
    N = data["no_of_robots"]
    bound_val = np.sqrt(data["area"])
    bounds = [0, 0, bound_val, bound_val]
    obstacles = data["obstacles"]
    x_start = data["x_start"]
    x_end = data["x_end"]
    noise_level = data["noise"]
    coll_model = data["obs_collision"]
    inter_model = data["inter_collision"]

    Cov0 = noise_level * np.eye(4)
    W0 = noise_level * np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 2, 1],
            [0, 0, 1, 2],
        ]
    )

    systems = []
    agents = []
    for j in range(N):
        system = SystemDescription(x_start[j], x_end[j], Cov0, W0, dt=0.1)
        systems.append(system)
        agents.append(
            LocalOptimalPlanner(j, system, bounds, obstacles, coll_model, inter_model)
        )

    iteration_no = 0
    trees = []
    paths = []
    risk_agent = []

    init_compute_time = 0
    time_to_del = 0
    for j in range(N):
        start = time.time()
        tree, path, risk = agents[j].init_path()
        end = time.time()
        init_compute_time = max(init_compute_time, end - start)
        trees.append(tree)
        paths.append(path)
        risk_agent.append(risk)

    iteration_no += 1
    risk_agent = []
    paths_add = []
    for j in range(N):
        pth, risk = agents[j].recompute_delta(paths)
        paths_add.append(pth)
        risk_agent.append(risk)

    paths = paths_add.copy()
    overall_time = init_compute_time

    done = False
    reiterate = 0
    flag = True
    while True:
        iteration_no += 1
        if flag and sum(risk_agent) < risk_threshold:
            done = True
            time_to_del = overall_time
            flag = False

        if reiterate >= MAX_REITERATE:
            break

        prev_risk_agent = risk_agent.copy()
        trees_new = []
        paths_set = []
        risk_set = []
        max_time = 0

        for j in range(N):
            start = time.time()
            tree, path, risk = agents[j].build_tree(paths, agents)
            trees_new.append(tree)
            paths_set.append(path)
            risk_set.append(risk)
            end = time.time()
            max_time = max(max_time, end - start)

        overall_time += max_time

        start = time.time()
        idx_check = [sum(v) for v in risk_set]
        min_idx = int(np.argmin(idx_check))

        current_PPI = sum(prev_risk_agent) - idx_check[min_idx]
        if current_PPI > 0:
            reiterate = 0
            paths = copy.deepcopy(paths_set[min_idx])
            risk_agent = risk_set[min_idx].copy()
            trees[min_idx] = trees_new[min_idx]
        else:
            reiterate += 1
        overall_time += time.time() - start

    return {
        "N": N,
        "obstacles": obstacles,
        "x_start": x_start,
        "Cov0": Cov0,
        "W0": W0,
        "systems": systems,
        "paths": paths,
        "trees": trees,
        "risk_agent": risk_agent,
        "overall_time": overall_time,
        "time_to_del": time_to_del,
        "done": done,
        "iteration_no": iteration_no,
    }


def simulate(result, trials, progress=True):
    N = result["N"]
    paths = result["paths"]
    systems = result["systems"]
    obstacles = result["obstacles"]
    x_start = result["x_start"]
    Cov0 = result["Cov0"]
    W0 = result["W0"]

    def sample_initial_states():
        return [
            np.random.multivariate_normal(x_start[j], Cov0, 1) for j in range(N)
        ]

    max_length = int(np.max([len(p) for p in paths]))
    x_val = sample_initial_states()
    failures = 0

    iterator = range(trials)
    if progress:
        iterator = tqdm(iterator, desc="Simulating", unit="trial")

    for _ in iterator:
        for j in range(1, max_length):
            u = []
            for k in range(N):
                if j >= len(paths[k]):
                    u.append(paths[k][-1])
                else:
                    u.append(paths[k][j])
            x_val, failed = roll_out(u, x_val, systems, obstacles, W0)
            if failed:
                failures += 1
                break
        x_val = sample_initial_states()

    return failures / trials if trials else float("nan")


# ----------------------------------------------------------------------
# Visualization (visualizer.py)
# ----------------------------------------------------------------------
def plot_paths(result):
    from visualizer import Visualizer

    visual = Visualizer(result["obstacles"])
    visual.plot_path_and_tree(result["paths"])


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def report(env_no, data, result, empirical_failure):
    paths = result["paths"]
    path_lengths = [len(p) for p in paths]

    print()
    print("=" * 58)
    print(f" Environment {env_no}")
    print("=" * 58)
    print(f" area                     : {data['area']}")
    print(f" robots                   : {data['no_of_robots']}")
    print(f" noise                    : {data['noise']}")
    print(f" occupancy                : {data.get('occupancy', 'n/a')}")
    print(f" obstacles                : {len(result['obstacles'])}")
    print("-" * 58)
    print(f" path found               : {result['done']}")
    print(f" iterations               : {result['iteration_no']}")
    print(f" time taken               : {result['overall_time']:.4f} s")
    print(f" time to feasible path    : {result['time_to_del']:.4f} s")
    print(f" risk consumed            : {sum(result['risk_agent']):.6f}")
    print(f" empirical failure rate   : {empirical_failure:.4f}")
    print("-" * 58)
    

# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run the planner on a single environment and print the results."
    )
    parser.add_argument("env", type=int, help="environment number, e.g. 7 for env_7.json")
    parser.add_argument(
        "--env-dir",
        default=str(Path(__file__).resolve().parent / "environments"),
        help="directory holding env_<n>.json (default: ./environments next to this script)",
    )
    parser.add_argument(
        "--trials", type=int, default=1000, help="Monte Carlo rollouts (default: 1000)"
    )
    parser.add_argument(
        "--risk-threshold",
        type=float,
        default=0.1,
        help="total risk below which the plan counts as feasible (default: 0.1)",
    )
    parser.add_argument("--seed", type=int, default=None, help="numpy random seed")
    parser.add_argument(
        "--print-path",
        action="store_true",
        help="plot the robot paths with visualizer.py",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="disable the simulation progress bar"
    )
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    data = load_environment(args.env_dir, args.env)

    print(f"Planning environment {args.env} ({data['no_of_robots']} robots)...")
    result = plan(data, args.risk_threshold)

    print("Done with planning. Switching to simulation...")
    empirical_failure = simulate(result, args.trials, progress=not args.no_progress)

    report(args.env, data, result, empirical_failure)

    if args.print_path:
        plot_paths(result)


if __name__ == "__main__":
    main()
