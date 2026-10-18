# Fermentation PPO

This repository contains the training and evaluation entry points for a multi-reactor fermentation control system using Proximal Policy Optimization (PPO). The project features both a standard PPO baseline and a state-of-the-art **Safe PPO** variant that strictly enforces physical and operational constraints.

## Overview

The system controls a set of parallel fermentation reactors. It simulates biochemical physics using an ODE system solved via Runge-Kutta (RK4) and requires the RL agent to manage feedstock (LF and C5), process stages, and harvest flows without violating safety and physical limits (like tank overflows or underflows).

### Two Agent Variants:

1.  **Standard PPO (`BenchPPO_Agent`)**: A baseline recurrent PPO algorithm trained on a standard environment (`FermentationEnvBench`).
2.  **Safe PPO (`SafePPO_Agent`)**: A recurrent PPO agent (GRU + cross-reactor attention) wrapped in a layered safety stack, every layer a forward pass (no optimizer or QP at run time):
    *   **L0 SERL Stage Mask**: locks the action dims a reactor's stage does not allow.
    *   **L1 Multi-head APN** (`apn.py`): one signed margin per constraint. Exact heads are the plant's own mass-balance and titer arithmetic in torch; learned heads (`KineticNet`, one reactor at a time, so any plant size) predict the batch's harvest titer and the plant heat load if the action is held.
    *   **L2 Projection**: a closed-form, priority-weighted minimum-norm correction on the heads that are short, then a containment-only pass.
    *   **L3 Adaptation**: buffers raised by the plant's violation alarms and an online (RLS) mass-balance residual, for faults the observation does not show.
    *   **Safety gradient**: during the PPO update the APN's hinge on the actor's own mean action is backpropagated into the actor, so it learns to propose actions the projection no longer corrects. The learned heads are refreshed on the policy's own states (DAgger-style).
    *   **Lagrangian Constraint Shaping**: adaptive penalty multipliers in the environment (`FermentationEnv`).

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

*   `main.py`: The main entry point. Orchestrates the training loops, evaluation runs, early stopping, and performance logging.
*   `agent_safe.py`: Implementation of the Safe PPO agent (DRPO actor-critic, Cross-Reactor Attention, safety stack, safety gradient).
*   `apn.py`: The multi-head Action Projection Network: margin heads, projection, adaptive backoff and residual.
*   `plant_sim.py`: Vectorized single-reactor copy of the plant physics (verified against `FermentationEnv`), used to label the learned heads.
*   `am_data_gen.py` / `train_am.py` / `validate_am.py`: Generate the learned heads' data, train them (and the in-training refresh), and validate the full APN against the real plant.
*   `ablation.py`: Ablation study over the components, evaluated under noise and the `disturbances.py` faults.
*   `agent_bench.py`: Implementation of the baseline Standard PPO agent.
*   `env_safe.py`: The safe fermentation RL environment, featuring Lagrangian multiplier constraint enforcement and buffer-zone soft walls.
*   `env_bench.py`: The standard fermentation RL environment without the rigorous safety-shaping layers.
*   `env_core.py`: Core biochemical simulation using Numba-compiled ODE integration (RK4).
*   `env_config.py`: Physical parameters and limits (e.g., initial feedstock, mass capacities, base credits).
*   `utils.py`: Utility functions for CSV logging and generating training/evaluation plots.

## Usage

You can control the execution mode by editing the global flags in `main.py`:

```python
RUN_BASELINE = True  # Set to False to use the Safe PPO agent
EVAL_ONLY = False    # Set to True to evaluate a trained checkpoint
TRAIN_EPISODES = 50000
```

### Training

Safe PPO needs the APN's learned heads first (a few minutes):
```bash
python am_data_gen.py
python train_am.py
python validate_am.py
```

To begin training a policy from scratch:
1. Open `main.py` and ensure `EVAL_ONLY = False`.
2. Choose your algorithm via `RUN_BASELINE`.
3. Run the script:
   ```bash
   python main.py
   ```
Models are periodically saved to the `policy/` directory, and training metrics are logged to CSV.

### Evaluation

To evaluate an existing trained model:
1. Open `main.py` and ensure `EVAL_ONLY = True`.
2. Verify that `MODEL_PATH` points to your desired checkpoint (e.g., `policy/safe_f.pth`).
3. Set the noise injection level with `EVAL_NOISE_MODE` (options: 'action', 'state', 'all', 'none').
4. Run the script:
   ```bash
   python main.py
   ```
This will run multiple episodes with the policy, optionally injecting Gaussian noise to test robustness, and will generate plots of the best trajectory.
