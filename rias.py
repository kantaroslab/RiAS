""" Every robot plans its own path with the local planner parallely.
Then, at every iteration, each robot replans against the others' current paths; of
the candidate plan sets, the one with the lowest risk is adopted if it lowers the overall risk.
A plan is feasible if the overall risk is less than the defined budget. Planning continues till
the algorithm can no longer reduce the overall risk over 5 iterations."""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PATIENCE = 10            # iterations without improvement before stopping

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

from local_planner import LocalOptimalPlanner
from system import systemDescription

def noise_matrices(noise):
    cov0 = noise * np.eye(4)
    w0 = noise * np.array([[0, 0, 0, 0],
                           [0, 0, 0, 0],
                           [0, 0, 2, 1],
                           [0, 0, 1, 2]])
    return cov0, w0

def make_agents(env, goal_tolerance, robot_separation, planner_options):
    n = env["no_of_robots"]
    side = float(np.sqrt(env["area"]))
    bounds = [0, 0, side, side]
    cov0, w0 = noise_matrices(env["noise"])
    systems = [systemDescription(env["x_start"][j], env["x_end"][j], cov0, w0, dt=0.1) for j in range(n)]
    agents = [LocalOptimalPlanner(j, systems[j], bounds, env["obstacles"], 
                                  goal_tolerance=goal_tolerance, robot_separation=robot_separation, **planner_options) 
              for j in range(n)]
    return systems, agents

_AGENTS = None

# Build every robot's local planner and keep them in this process's module-level _AGENTS.
def _init_worker(env, goal_tolerance, robot_separation, planner_options):
    global _AGENTS
    _AGENTS = make_agents(env, goal_tolerance, robot_separation, planner_options)[1]

def _warm_up(_):
    time.sleep(0.2)

def _seed(seed, iteration_no, robot):
    return int(np.random.SeedSequence([seed, iteration_no, robot]).generate_state(1)[0])

def _initial_path(job):
    robot, seed = job
    np.random.seed(seed)
    start = time.perf_counter()
    _, path, _ = _AGENTS[robot].init_path()
    return path, time.perf_counter() - start

def _risk(job):
    robot, paths = job
    start = time.perf_counter()
    path, risk = _AGENTS[robot].recompute_delta(paths)
    return path, risk, time.perf_counter() - start

def _replan(job):
    robot, paths, seed = job
    np.random.seed(seed)
    start = time.perf_counter()
    _, cand_paths, cand_risk = _AGENTS[robot].build_tree(paths, _AGENTS)
    return cand_paths, cand_risk, time.perf_counter() - start

def plan(env, risk_budget, patience=PATIENCE, seed=None, workers=None, goal_tolerance=1.0, robot_separation=0.5, 
         verbose=True, **planner_options):

    """ Plan a set of plans for all robots

    workers: number of processes the robots plan in, default is one per robot.
    planner_options go to LocalOptimalPlanner.

    Return:                dict with the following fields
    paths:                 one list of path nodes per robot
    systems:               the robots' system model
    risk:                  total risk of the constructed plan
    risk_per_robot:        each robot's share of the risk
    feasible:              True if risk is below delta
    time_taken:            planning time (s)
    time_to_feasible:      planning time (s) when risk fell below delta, None if it never did
    iterations:            number of replanning iterations
    seed, workers:         as used
    """

    n = env['no_of_robots']
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**32)
    if workers is None:
        workers = min(n, os.cpu_count() or 1)
    systems, agents = make_agents(env, goal_tolerance, robot_separation, planner_options)

    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                   initargs=(env, goal_tolerance, robot_separation, planner_options))
        list(pool.map(_warm_up, range(workers)))     # Start all workers before clock starts
    else:
        global _AGENTS
        _AGENTS = agents
    run = pool.map if pool else map

    try:
        clock = time.perf_counter()

        # Robots plans alone initially
        out = list(run(_initial_path, [(j, _seed(seed, 0, j)) for j in range(n)]))
        paths = [p for p, _ in out]

        # Compute the risk initially with other robots' risk included
        out = list(run(_risk, [(j, paths) for j in range(n)]))
        paths = [p for p, _, _ in out]
        risk_agent = [r for _, r, _ in out]

        # Replanning interations: all robots replan based on the current plans of all others
        feasible, time_to_feasible, stalled, iterations = False, None, 0, 0
        while True:
            if not feasible and sum(risk_agent) < risk_budget:
                feasible, time_to_feasible = True, time.perf_counter() - clock
                if verbose:
                    print(f"   feasible after {iterations} iteration(s): risk {sum(risk_agent):.4f}, "
                          f"{time_to_feasible:.2f} s")
            if stalled >= patience:
                break
            iterations += 1
            candidates = list(run(_replan, [(j, paths, _seed(seed, iterations, j)) for j in range(n)]))

            totals = [sum(r) for _, r, _ in candidates]
            best = int(np.argmin(totals))

            if sum(risk_agent) - totals[best] > 0:
                stalled = 0
                paths = [list(p) for p in candidates[best][0]]
                risk_agent = list(candidates[best][1])
            else:
                stalled += 1
        elapsed = time.perf_counter() - clock
    finally:
        if pool:
            pool.shutdown()

    if verbose:
        print(f"  stopped after {iterations} iteration(s): risk {sum(risk_agent):.4f}, "
              f"{'feasible' if feasible else 'NOT feasible'}, {elapsed:.2f} s"
              f"({workers} worker(s))")
    
    return {"paths": paths, "systems": systems, "risk": float(sum(risk_agent)),
            "risk_per_robot": [float(r) for r in risk_agent], "feasible": feasible,
            "time_taken": elapsed, "time_to_feasible": time_to_feasible,
            "iterations": iterations, "seed": seed, "workers": workers}