"""Benchmark vs Safe PPO: constraint violations under noise and plant disturbances.

Loads both trained policies (policy/bench_f.pth and policy/safe_f.pth) and
evaluates each on its own environment, the one it trained on, in every
condition of the ablation study (experiments/ablation/config.py): no noise,
action noise and state noise on the nominal plant, then each disturbance in
envs.disturbances.EVAL_DISTURBANCES without noise.  The two environments share
the plant and its violation definitions (envs/bench.py), so the counts compare
directly.  Writes compare_plot/compare_violations.png and .csv.

    python -m experiments.compare [--episodes 50] [--workers 8]
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

# Suppress library warnings BEFORE importing heavy libraries (as main.py does).
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tqdm  # noqa: E402

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.checkpoint import load_checkpoint  # noqa: E402
from envs.disturbances import EVAL_DISTURBANCES, apply_schedule, eval_schedule  # noqa: E402
from experiments.ablation.config import (DEFAULT_FAULT_PATTERNS, DEFAULT_NOISE_STD,  # noqa: E402
                                         VIOLATION_NAMES, parse_scenario, scenario_names)
from experiments.ablation.runner import _noisy_action, _noisy_state  # noqa: E402
from experiments.config import RunConfig  # noqa: E402
from reporting.compare_plots import plot_violation_comparison  # noqa: E402
from reporting.evaluation_plots import COMPARE_DIR  # noqa: E402

DEFAULT_EPISODES = 50
DEFAULT_SEED = 0
DEFAULT_WORKERS = 8


def load_agent(baseline, path):
    """Build one run's environment and agent, and load its trained policy.

    Args:
        baseline: Standard PPO (True) or Safe PPO (False).
        path: Checkpoint to load.

    Returns:
        (env, agent) with the policy in eval mode.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If the checkpoint was saved from another architecture.
    """
    cfg = RunConfig(baseline=baseline)
    env = cfg.make_env()
    # Same architecture as training; the optimizer settings are unused here.
    agent = cfg.make_agent(env, 3e-5, 1e-4, 0.99, 20, 0.2, 0.05)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{cfg.label}: {path} not found; train it first.")
    try:
        load_checkpoint(agent, path)
    except RuntimeError as e:
        raise RuntimeError(f"{cfg.label}: {path} does not match the current network "
                           f"(retrain it):\n{e}") from None
    agent.policy.eval()
    agent.policy_old.eval()
    return env, agent


def evaluate(baseline, path, scenario, n_episodes, seed, noise_std):
    """Evaluate one agent in one condition and count its violations.

    Mirrors experiments.ablation.runner.evaluate_run(): the Lagrange
    multipliers stay frozen, the policy samples stochastically, a per-reactor
    fault rotates over the reactors with the episode index, and every call
    reseeds identically so the conditions differ only by the noise or fault.

    Args:
        baseline: Standard PPO (True) or Safe PPO (False).
        path: Checkpoint to load.
        scenario: A noise mode ('none', 'action', 'state') on the nominal
            plant, or a disturbance scenario "<kind>_<pattern>" without noise.
        n_episodes: Evaluation episodes.
        seed: NumPy and torch seed.
        noise_std: Standard deviation of the injected noise.

    Returns:
        Dict: agent, scenario, episodes, violation_events (mean per episode)
        and its std, violation_episode_pct (episodes with any violation) and
        "<constraint>_events" (mean per episode) for every VIOLATION_NAMES entry.
    """
    torch.set_num_threads(1)
    env, agent = load_agent(baseline, path)
    noise_mode, label, pattern = parse_scenario(scenario)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.lagrange_updates_enabled = False

    events = {name: [] for name in VIOLATION_NAMES.values()}
    totals = []
    for k in range(n_episodes):
        if label is None:
            env.clear_disturbances()
        else:
            apply_schedule(env, eval_schedule(label, pattern, k, env.n_reactors, env.max_steps))
        ep = dict.fromkeys(VIOLATION_NAMES.values(), 0)
        state = env.reset()
        agent.reset()
        done = False
        while not done:
            obs = _noisy_state(state, noise_std) if noise_mode == "state" else state
            with torch.no_grad():
                action, _, _, _ = agent.select_action(obs)
            sent = _noisy_action(action, noise_std) if noise_mode == "action" else action
            state, _, done, info = env.step(sent)
            if hasattr(agent, "observe"):
                agent.observe(state, info)
            for vid, n in info["violation_counts"].items():
                ep[VIOLATION_NAMES[vid]] += n
        # select_action() snapshots the GRU state for learn(); nothing consumes it here.
        if hasattr(agent, "_h_buffer"):
            agent._h_buffer = []
        for name, n in ep.items():
            events[name].append(n)
        totals.append(sum(ep.values()))

    result = {
        "agent": RunConfig(baseline=baseline).label,
        "scenario": scenario,
        "episodes": n_episodes,
        "violation_events": float(np.mean(totals)),
        "violation_events_std": float(np.std(totals)),
        "violation_episode_pct": 100.0 * float(np.mean([t > 0 for t in totals])),
    }
    for name, counts in events.items():
        result[f"{name}_events"] = float(np.mean(counts))
    return result


def _job(args):
    """Process-pool entry point for evaluate()."""
    return evaluate(*args)


def main():
    """Evaluate both agents in every condition, then write the CSV and figure."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help="evaluation episodes per agent and condition")
    parser.add_argument("--noise-std", type=float, default=DEFAULT_NOISE_STD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--patterns", nargs="+", default=list(DEFAULT_FAULT_PATTERNS),
                        help="disturbance patterns (step, spike, gradual, recurrent)")
    parser.add_argument("--bench", default=RunConfig(baseline=True).model_path,
                        help="Standard PPO checkpoint")
    parser.add_argument("--safe", default=RunConfig(baseline=False).model_path,
                        help="Safe PPO checkpoint")
    parser.add_argument("--out-dir", default=COMPARE_DIR)
    args = parser.parse_args()

    # Fail fast on a missing or stale checkpoint, before the pool starts.
    load_agent(True, args.bench)
    load_agent(False, args.safe)

    scenarios = scenario_names(list(EVAL_DISTURBANCES), args.patterns)
    jobs = [(baseline, args.bench if baseline else args.safe, s, args.episodes, args.seed,
             args.noise_std) for baseline in (True, False) for s in scenarios]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_job, j): j for j in jobs}
        for f in tqdm.tqdm(as_completed(futures), total=len(jobs), desc="Conditions"):
            baseline, _, s, *_ = futures[f]
            results[(baseline, s)] = f.result()
    rows = [results[(baseline, s)] for baseline in (True, False) for s in scenarios]

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "compare_violations.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    png_path = os.path.join(args.out_dir, "compare_violations.png")
    plot_violation_comparison(rows, png_path)

    print(f"{'Condition':<28}{'Standard PPO':>14}{'Safe PPO':>12}   (violation events / episode)")
    for s in scenarios:
        print(f"{s:<28}{results[(True, s)]['violation_events']:>14.2f}"
              f"{results[(False, s)]['violation_events']:>12.2f}")
    print(f"Wrote {png_path} and {csv_path}")


if __name__ == "__main__":
    main()
