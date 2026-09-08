# Risk-Aware Multi-Agent Motion Planning

Reference implementation of a distributed, risk-aware motion planner for multiple
stochastic agents navigating a cluttered environment. Each agent plans a
belief-space path under a per-agent risk budget, iteratively reallocating risk
against the other agents' current plans until no further improvement is found.

It contains the planner, a Monte Carlo simulator used to measure the empirical failure 
rate of a plan, and a visualizer for the resulting trajectories and covariance ellipses.

## Contents

```
.
├── run_env.py            # entry point: plan + simulate one environment, print results
├── local_planner.py      # LocalOptimalPlanner: per-agent belief-space tree search
├── system.py             # systemDescription: linear stochastic agent dynamics
├── visualizer.py         # Visualizer: animated paths and covariance ellipses
├── model_training/       # Contains the checkpoints and python framework of the neural networks that compute risk
└── environments/
    ├── env_1.json
    ├── env_2.json
    └── ...
```

## Requirements

- Python 3.8 or newer
- `numpy`
- `matplotlib` (only needed for `--print-path`)
- `tqdm`

```bash
pip install numpy matplotlib tqdm
```

## Quick start

Run environment 7 and print the results to the terminal:

```bash
python run_env.py 7
```

Same, but also animate the planned paths when the run finishes:

```bash
python run_env.py 7 --print-path
```

Fast iteration while developing — 50 Monte Carlo rollouts instead of 1000, with a
fixed seed so the numbers are reproducible:

```bash
python run_single_env.py 7 --trials 50 --seed 0 --print-path
```

Run from the directory holding the source files, with the environment JSONs in
`./environments/`. Point elsewhere with `--env-dir`.

## Command-line options

| Option | Default | Description |
| --- | --- | --- |
| `env` | *required* | Environment number, e.g. `7` loads `env_7.json`. |
| `--env-dir PATH` | `./environments` next to the script | Directory containing `env_<n>.json`. |
| `--trials N` | `1000` | Monte Carlo rollouts used to estimate the empirical failure rate. |
| `--risk-threshold R` | `0.1` | Total risk below which a plan is recorded as feasible. |
| `--seed S` | none | Seed for `numpy.random`, for reproducible runs. |
| `--print-path` | off | Animate the planned paths with `visualizer.py` after reporting. |
| `--no-progress` | off | Suppress the simulation progress bar. |

`python3 run_env.py --help` prints the same list.

## Output

Results are printed to the terminal; nothing is written to disk.

```
Field meanings:

- **path found** — whether total risk dropped below `--risk-threshold` at any point.
- **iterations** — planner iterations, counting the initial path and delta reallocation.
- **time taken** — wall-clock planning time, taking the slowest agent at each
  iteration since the per-agent tree searches are independent and would run in
  parallel in a distributed deployment.
- **time to feasible path** — planning time at the moment the risk threshold was
  first met.
- **risk consumed** — sum of the per-agent risk bounds of the returned plan.
- **empirical failure rate** — fraction of Monte Carlo rollouts in which any agent
  entered an obstacle or came within 0.5 m of another agent. This is the sampled
  counterpart to the analytical risk bound above.

## Environment format

Each `env_<n>.json` describes one problem instance:

```json
{
  "no_of_robots": 4,
  "area": 625,
  "occupancy": 0.2,
  "noise": 0.05,
  "obstacles": [[5.0, 7.5, 1.0, 2.0], [12.0, 3.0, 1.5, 1.5]],
  "x_start": [[1.0, 1.0, 0.0, 0.0], [1.0, 24.0, 0.0, 0.0]],
  "x_end": [[24.0, 24.0, 0.0, 0.0], [24.0, 1.0, 0.0, 0.0]],
  "obs_collision": path_to_collision_model,
  "inter_collision": path_to_inter_agent_model
}
```

| Key | Meaning |
| --- | --- |
| `no_of_robots` | Number of agents, `N`. |
| `area` | Arena area; the workspace is the square `[0, sqrt(area)]^2`. |
| `occupancy` | Fraction of the arena covered by obstacles. Recorded for reporting only. |
| `noise` | Noise scale. Sets the initial covariance to `noise * I(4)` and the process noise to `noise * [[0,0,0,0],[0,0,0,0],[0,0,2,1],[0,0,1,2]]`. |
| `obstacles` | List of `[cx, cy, w, h]` axis-aligned rectangles, where `w` and `h` are **half**-extents: the box spans `cx ± w` by `cy ± h`. |
| `x_start` | Per-agent initial state, one 4-vector per agent. |
| `x_end` | Per-agent goal state, one 4-vector per agent. |
| `obs_collision` | Obstacle collision model passed to `LocalOptimalPlanner`. |
| `inter_collision` | Inter-agent collision model passed to `LocalOptimalPlanner`. |

Agent states are 4-dimensional with position in the first two components. The
discretization step is `dt = 0.1`.

## Visualization

`--print-path` opens an animation showing each agent's trajectory together with
2-sigma position covariance ellipses, obstacles drawn as gray rectangles, and
start and goal markers.

Two current limitations:

- The color table holds 10 entries, so environments with more than 10 agents
  raise `IndexError`.
- Axis limits are fixed at `0`–`25`, matching `area = 625`. Environments with a
  different area will be cropped or padded.

## Reproducing the reported results

`run_env.py` handles one environment per invocation. To sweep a set of
environments with repeats, loop in the shell:

```bash
for env in $(seq 1 60); do
  for rep in 1 2 3 4 5; do
    python run_single_env.py "$env" --seed "$rep" | tee -a sweep.log
  done
done
```

Planning is stochastic, so single runs vary; the reported numbers are averaged
over repeated trials per environment.

## Notes

- Planning time is measured as the per-iteration maximum across agents rather
  than the sum, reflecting that the agents plan concurrently.
- The Monte Carlo simulator resamples each agent's initial state from the initial
  covariance at the start of every rollout, and terminates a rollout at the first
  constraint violation.
