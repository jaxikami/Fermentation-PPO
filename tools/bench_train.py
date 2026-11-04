"""Wall-clock benchmark of a short training run, with a per-stage breakdown.

Runs experiments.train's loop (select_action -> env.step -> observe -> memory,
learn() every 10 episodes) for a few episodes of one agent and reports
episodes/s, per-step and learn() time, and where the time went.  Stages are
timed by wrapping the functions that implement them, so nothing in the code
under test changes.

Usage:
    python -m tools.bench_train safe --episodes 30
    python -m tools.bench_train bench --episodes 30 --cprofile prof_bench.txt
    python -m tools.bench_train safe --episodes 20 --torch-profile
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import cProfile
import io
import json
import os
import pstats
import time
from collections import defaultdict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.memory import PPOMemory
from agents.networks import device
from experiments.config import RunConfig

TIMES = defaultdict(float)
CALLS = defaultdict(int)


def _sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(owner, attr, label, sync=False):
    """Replace owner.attr with a wrapper that accumulates its wall time under ``label``."""
    fn = getattr(owner, attr)

    def wrapper(*a, **k):
        t = time.perf_counter()
        out = fn(*a, **k)
        if sync:
            _sync()
        TIMES[label] += time.perf_counter() - t
        CALLS[label] += 1
        return out

    setattr(owner, attr, wrapper)


def instrument(agent):
    """Wrap the stages of the step and the update (module functions and methods)."""
    import envs.bench
    import envs.plant
    import envs.safe
    import safety.plant_sim
    # Wherever the environments import the RK4 kernel from.
    for mod in (envs.plant, envs.safe, envs.bench, safety.plant_sim):
        if hasattr(mod, "integrate_rk4"):
            timed(mod, "integrate_rk4", "numba_rk4" if mod is not safety.plant_sim
                  else "estimator_rk4")
    for mod in (envs.plant, safety.plant_sim):
        timed(mod, "calculate_rates_numba", "numba_rates")
    if hasattr(agent, "_project"):
        timed(agent, "_project", "apn_projection")
    if getattr(agent, "estimator", None) is not None:
        timed(agent.estimator, "update", "estimator")
        timed(agent.estimator, "predict", "estimator")
    if getattr(agent, "residual", None) is not None or hasattr(agent, "use_adaptation"):
        import safety.adaptation
        timed(safety.adaptation.AdaptiveResidual, "update", "l3_residual")
    timed(agent.policy_old, "act", "agent_forward", sync=True)
    for name, label in (("_prepare_tensors", "learn_prepare"),
                        ("_compute_advantages", "learn_gae"),
                        ("_build_tbptt_chunks", "learn_tbptt_chunks")):
        if hasattr(agent, name):
            timed(agent, name, label, sync=True)
    if getattr(agent, "refiner", None) is not None:
        timed(agent.refiner, "step", "learn_refiner")
        timed(agent.refiner, "add", "learn_refiner")


def run(kind, episodes, seed=0, profile_learn=False):
    """Train ``kind`` ('safe' or 'bench') for ``episodes`` episodes; returns the report."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = RunConfig(baseline=(kind == "bench"), train_episodes=50000, n_reactors=3)
    env = cfg.make_env()
    agent = cfg.make_agent(env, 5e-5, 1e-4, 0.95, 3, 0.2, 0.05)
    update_timestep = int(env.max_steps / env.control_action_interval) * 10
    memory = PPOMemory()
    memory.reserve(update_timestep, env.n_reactors, getattr(agent, 'obs_dim', env.stateDim),
                   env.actionDim)
    instrument(agent)

    steps = 0
    learn_times = []
    t0 = time.perf_counter()
    for _ in range(episodes):
        state = env.reset()
        agent.reset()
        done = False
        while not done:
            t = time.perf_counter()
            action, latent_z, log_prob, state_aug = agent.select_action(state)
            TIMES["select_action"] += time.perf_counter() - t
            t = time.perf_counter()
            state, reward, done, info = env.step(action)
            TIMES["env_step"] += time.perf_counter() - t
            t = time.perf_counter()
            if kind == "safe":
                agent.observe(state, info)
            memory.append(state_aug, latent_z, np.atleast_1d(log_prob), action, reward, done)
            TIMES["observe_memory"] += time.perf_counter() - t
            steps += 1
            if steps % update_timestep == 0:
                t = time.perf_counter()
                if profile_learn and not learn_times:
                    from torch.profiler import ProfilerActivity, profile
                    acts = [ProfilerActivity.CPU] + (
                        [ProfilerActivity.CUDA] if device.type == "cuda" else [])
                    with profile(activities=acts) as prof:
                        agent.learn(memory)
                        _sync()
                    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
                else:
                    agent.learn(memory)
                    _sync()
                learn_times.append(time.perf_counter() - t)
                memory.clear()
    total = time.perf_counter() - t0
    learn_total = sum(learn_times)
    return {
        "kind": kind, "episodes": episodes, "steps": steps, "seconds": total,
        "episodes_per_s": episodes / total,
        "rollout_ms_per_step": 1e3 * (total - learn_total) / steps,
        "learn_s_each": learn_times,
        "stages_s": dict(sorted(TIMES.items(), key=lambda kv: -kv[1])),
        "calls": dict(CALLS),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("safe", "bench"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cprofile", metavar="PATH", help="write cProfile stats (text) here")
    parser.add_argument("--torch-profile", action="store_true",
                        help="torch.profiler table of the first learn()")
    parser.add_argument("--json", metavar="PATH", help="write the report as JSON")
    args = parser.parse_args()
    if args.cprofile:
        prof = cProfile.Profile()
        report = prof.runcall(run, args.kind, args.episodes, args.seed, args.torch_profile)
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(60)
        s.write("\n\n==== by tottime ====\n")
        pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(60)
        with open(args.cprofile, "w") as f:
            f.write(s.getvalue())
    else:
        report = run(args.kind, args.episodes, args.seed, args.torch_profile)
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
