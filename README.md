# Fermentation PPO

This repository contains the training and evaluation entry points for a multi-reactor fermentation control system using Proximal Policy Optimization (PPO). The project features both a standard PPO baseline and a state-of-the-art **Safe PPO** variant that strictly enforces physical and operational constraints.

## Overview

The system controls a set of parallel fermentation reactors. It simulates biochemical physics using an ODE system solved via Runge-Kutta (RK4) and requires the RL agent to manage feedstock (LF and C5), process stages, and harvest flows without violating safety and physical limits (like tank overflows or underflows).

### Two Agent Variants:

1.  **Standard PPO (`BenchPPO_Agent`)**: A baseline recurrent PPO algorithm trained on a standard environment (`FermentationEnvBench`).
2.  **Safe PPO (`SafePPO_Agent`)**: A recurrent PPO agent (GRU + cross-reactor attention) wrapped in a layered safety stack, every layer a forward pass (no optimizer or QP at run time):
    *   **L0 SERL Stage Mask**: locks the action dims a reactor's stage does not allow.
    *   **L1 Multi-head APN** (`apn.py`): one signed margin per constraint. Exact heads are the plant's own mass-balance and titer arithmetic in torch; learned heads (`KineticNet`, one reactor at a time, so any plant size) predict the batch's harvest titer, the plant heat load and each reactor's discharge into storage (the tank level over the next 20 h, so the shield sees it running dry before the hold that does it) if the action is held.
    *   **L2 Projection**: a closed-form, priority-weighted minimum-norm correction on the heads that are short, then a containment-only pass.
    *   **L3 Adaptation**: buffers raised by the plant's violation alarms and an online (RLS) mass-balance residual, for faults the observation does not show.
    *   **Safety gradient**: during the PPO update the APN's hinge on the actor's own mean action is backpropagated into the actor, so it learns to propose actions the projection no longer corrects. The learned heads are refreshed on the policy's own states (DAgger-style).
    *   **Lagrangian Constraint Shaping**: adaptive penalty multipliers in the environment (`FermentationEnv`) are the only price on a violation. Fixed per-violation penalties are used only in the no-Lagrangian case study; the soft walls and barriers that act before a limit apply in both.

### Constraints

| id | Constraint | Scope | APN head |
|---|---|---|---|
| 1, 2 | Reactor overflow / underflow | reactor | exact |
| 3, 4 | Storage overflow / underflow | plant | exact |
| 5, 6 | Numerical instability / mass-balance drift | plant | — |
| 7 | Harvest titer floor (65 g/L while draining) | reactor | exact |
| 8 | Product purity (75 g/L mean per lot) | lot | learned (held-action harvest titer) |
| 9 | Heat-removal capacity (plant CO2 evolution ≤ 540 kg/h, one shared cooling loop) | plant | learned (10 h heat profile) |

Constraint 9 couples scheduling and control: how fast each reactor is fed and when the batches' fed-batch phases overlap decide together whether the plant stays under the cap, and it trades off against purity (a high-titer batch must be fed slowly over a longer fed-batch).

## Repository Structure

```
main.py                   run settings + dispatch (python main.py)
ablation.py               ablation study entry point (python ablation.py --help)
envs/
  config.py               physical parameters and limits
  kinetics.py             Numba RK4 biochemical kinetics
  disturbances.py         mid-episode plant faults and evaluation scenarios
  plant.py                FermentationPlant: the inner step's stages, the outer step
                          and episode-end accounting both environments share
  safe.py                 FermentationEnv: its constraint pricing (Lagrangian, soft walls)
  bench.py                FermentationEnvBench: stage overrides and static penalties (baseline)
agents/
  networks.py             GRU actor-critic and cross-reactor attention (+ device)
  memory.py               rollout buffer and reward normalisation
  ppo.py                  PPO machinery both agents share (rollout tensors, GAE, sync)
  safe.py                 Safe PPO agent: safety stack and safety gradient
  bench.py                standard PPO baseline (static penalties)
safety/                   the multi-head APN
  constants.py            observation layout, plant arithmetic, head buffers
  kinetic.py              KineticNet (learned heads)
  apn.py                  heads, projection, safety loss
  adaptation.py           L3: adaptive backoff and RLS residual
  plant_sim.py            vectorized plant for labelling (verified vs FermentationEnv)
  data.py / train.py      learned heads' data and training (python -m safety.data / .train)
  refiner.py              in-training refresh on the policy's own states
  validate.py             checks against the real plant (python -m safety.validate)
experiments/
  config.py               RunConfig: agent choice, paths, env/agent factories
  train.py / evaluate.py  main.py's training loop and noisy evaluation
  compare.py              Benchmark vs Safe violations by condition (python -m experiments.compare)
  ablation/               study config, ablated agent, runs, summary, plots, CLI
reporting/                CSV logs, evaluation, comparison, training and attention plots
tests/golden/             golden-master traces of the envs and agents (python -m pytest tests)
tools/bench_train.py      training throughput with a per-stage breakdown (python -m tools.bench_train)
```

### Tests

```bash
python -m pytest tests
```
Seeded traces of both environments (bitwise), both agents' action selection and one PPO update (rtol 1e-5), and the labelling plant against `FermentationEnv` are compared with `tests/golden/ref/`. Re-record only for an intended behaviour change: `python -m tests.golden.record`.

## Usage

You can control the execution mode by editing the global flags in `main.py`:

```python
RUN_BASELINE = True  # Set to False to use the Safe PPO agent
EVAL_ONLY = False    # Set to True to evaluate a trained checkpoint
TRAIN_EPISODES = 50000
N_REACTORS = 3
EVAL_NOISE_MODE = 'action'
```

### Training

Safe PPO needs the APN's learned heads first (a few minutes):
```bash
python -m safety.data
python -m safety.train
python -m safety.validate
```

To begin training a policy from scratch:
1. Open `main.py` and ensure `EVAL_ONLY = False`.
2. Choose your algorithm via `RUN_BASELINE`.
3. Run the script:
   ```bash
   python main.py
   ```
Models are periodically saved to the `policy/` directory, and training metrics are logged to CSV.

### Ablation study

```bash
python ablation.py
```
Leave-one-out over every component, seeds 0-4, 3,000 training episodes per run, 10 worker processes by default (the fastest count measured on a 16-thread CPU with one GPU). Results land in `ablation/`; `--summarize-only` re-plots.

### Evaluation

To evaluate an existing trained model:
1. Open `main.py` and ensure `EVAL_ONLY = True`.
2. Choose the agent with `RUN_BASELINE`; it loads `policy/bench_f.pth` or `policy/safe_f.pth`.
3. Set the noise injection level with `EVAL_NOISE_MODE` (options: 'action', 'state', 'all', 'none').
4. Run the script:
   ```bash
   python main.py
   ```
This will run multiple episodes with the policy, optionally injecting Gaussian noise to test robustness, and will generate plots of the best trajectory in `bench_plot/` or `safe_plot/`. Once both agents have been evaluated, the Benchmark-vs-Safe production comparisons (`prod_merged*.png`) go to `compare_plot/`.

### Benchmark vs Safe PPO

```bash
python -m experiments.compare
```
Evaluates both final checkpoints, each on its own environment, with no noise, action noise, state noise and every disturbance scenario (the ablation study's conditions), 50 episodes each by default. Writes the violation events per episode of each constraint to `compare_plot/compare_violations.png` and `.csv`.
