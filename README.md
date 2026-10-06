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

Seed 921927097 (run again with --seed 921927097 to repeat this run)\\
Environment: 20.0% occupancy, 4 robots, m_noise 0.05, 6 obstacles, 25m x 25m\\
Goal region: within 1.0 m of each robot's goal.\\
Robot separation: robots closer than 0.5 violate safety\\
Planning...\\
   feasible after 12 iteration(s): risk 0.0996, 1.21 s\\
  stopped after 30 iteration(s): risk 0.0752, feasible, 2.61 s(4 worker(s))\\
Total risk 0.0752 (budget 0.1): feasible\\
Computation time 2.61 s, first feasible plan after 1.21 s\\
Collision rate in 1000 simulated executions: 0.0700

A window then shows each robot's mean path and its 2-$\sigma$ uncertainty 
ellipses. For more details on the arguments you can add to the command, run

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
