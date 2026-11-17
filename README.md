# Safe Multi-Robot Navigation under Uncertainty with User-Specified Risk Budget

The proposed algorithm plans control policies for multiple robots which are
described by discrete-time stochastic systems so that the total probability
of collision, with obstacles and each other, along with the probability
of reaching the goal stays below a risk budget. Each robot plans with its
own risk-aware planner' the robots then repeatedly replan against each
other's plans, and the best improvement is adopted, until the total risk
stops falling or falls under the budget.

This repository contains the planner, a generator for random 25m x 25m
environments, a Monte-Carlo check of the plans, and an animated viewer.

## Installation

Python 3.8 or newer.

First, create a virtual environment to ensure that installations here do
not influence your system's local installations (Optional but recommended)

```bash
python3 -m venv RiAS && source RiAS/bin/activate
```

Run the following to download any dependencies needed

```bash
pip install -r requirements.txt
```

## Quick start
Generate a random environment from its parameters, plan, and watch the result:

```bash
python3 plan.py --occupancy 20 --robots 4 --noise 0.05
```

You can also use the --seed argument to recreate an experiment.
An example output for the command here is given below it.

```bash
python3 plan.py --occupancy 20 --robots 4 --noise 0.05 --seed 921927097
```

```text
Seed 2554793031 (run again with --seed 2554793031 to repeat this run)
Environment: 20.0% occupancy, 4 robots, m_noise 0.05, 6 obstacles, 25m x 25m
Goal region: within 1.0 m of each robot's goal.
Robot separation: robots closer than 0.5 violate safety
Planning...
   feasible after 20 iteration(s): risk 0.0901, 2.41 s
  stopped after 30 iteration(s): risk 0.0557, feasible, 3.44 s(4 worker(s))
Total risk 0.0557 (budget 0.1): feasible
Computation time 3.44 s, first feasible plan after 2.41 s
Collision rate in 1000 simulated executions: 0.0670
```

A window then shows each robot's mean path and its 2σ uncertainty 
ellipses.

### Planning several times in parallel

The planner is randomized, so different planner seeds give different plans
in the same environment. The --q argument plans Q times in the same
environment with the planner seeds seed, seed + 1, ..., seed + Q - 1, and
runs several of these plans at the same time:

```bash
python3 plan.py --occupancy 20 --robots 4 --noise 0.05 --seed 1 --q 12
```

Each run plans with --workers processes (1 by default with --q), and as many
runs as the CPU cores allow run at once. A table with each run's risk,
feasibility, iterations, computation time and collision rate is printed, and
the plan with the lowest risk is shown. With --save-plan, every run is saved.
When more processes run at once than the computer has fast cores, the
computation times include the time spent waiting for a core, so use --q to
compare plans, and a single run to measure computation time.

For more details on the arguments you can add to the command, run

```bash
python3 plan.py --help
```

## Files

| File | Contents |
|---|---|
| 'plan.py' | command-line entry point |
| 'rias.py' | the multi-robot planner |
| 'local_planner.py | single-robot risk-aware tree search |
| 'risk_models.py' | exact per-step collision and goal-miss probabilities |
| 'system.py' | robot, dynamics, LQR steering and covariance propagation |
| 'environment.py' | random environment generator, loading and saving |
| 'visualizer.py' | animated plot of the plan |