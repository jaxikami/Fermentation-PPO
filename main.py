"""Training and evaluation entry point for the multi-reactor PPO setup.

Edit the run configuration below, then:  python main.py
"""

import os

# Suppress library warnings BEFORE importing heavy libraries
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from experiments.config import RunConfig  # noqa: E402
from experiments.evaluate import evaluate_only  # noqa: E402
from experiments.train import train  # noqa: E402

# ---------------- Run configuration ----------------
# If True, trains and evaluates the baseline PPO without safety layer or projection network.
RUN_BASELINE = False
EVAL_ONLY = False
TRAIN_EPISODES = 50000
N_REACTORS = 3
EVAL_NOISE_MODE = 'action'  # Options: 'action', 'state', 'all', 'none'


if __name__ == "__main__":
    cfg = RunConfig(baseline=RUN_BASELINE, train_episodes=TRAIN_EPISODES,
                    n_reactors=N_REACTORS, eval_noise_mode=EVAL_NOISE_MODE)
    if EVAL_ONLY:
        evaluate_only(cfg)
    else:
        train(cfg)
