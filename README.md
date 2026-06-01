# Fermentation PPO

This repository contains the training and evaluation entry points for a multi-reactor fermentation control system using Proximal Policy Optimization (PPO). The project features both a standard PPO baseline and a state-of-the-art **Safe PPO** variant that strictly enforces physical and operational constraints.

## Overview

The system controls a set of parallel fermentation reactors. It simulates biochemical physics using an ODE system solved via Runge-Kutta (RK4) and requires the RL agent to manage feedstock (LF and C5), process stages, and harvest flows without violating safety and physical limits (like tank overflows or underflows).

### Two Agent Variants:

1.  **Standard PPO (`BenchPPO_Agent`)**: A baseline recurrent PPO algorithm trained on a standard environment (`FermentationEnvBench`).
2.  **Safe PPO (`SafePPO_Agent`)**: An augmented recurrent PPO agent designed for safe control. It employs:
    *   **Action Projection Network (APN)**: An offline-trained safety proximity regressor that projects unsafe actions onto a safe manifold using gradient ascent.
    *   **SERL Stage Mask**: A structural safeguard that locks out physically impossible actions based on the current stage of each reactor.
    *   **Cross-Reactor Attention**: A self-attention layer allowing the policy to capture coordination dynamics across multiple parallel reactors before applying the recurrent GRU policy.
    *   **Lagrangian Constraint Shaping**: Adaptive penalty multipliers in the environment (`FermentationEnv`) to guide the policy away from violating constraints during training.

## Repository Structure

*   `main.py`: The main entry point. Orchestrates the training loops, evaluation runs, early stopping, and performance logging.
*   `agent_safe.py`: Implementation of the Safe PPO agent (DRPO actor-critic, Action Projection Network, Cross-Reactor Attention).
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
