"""Training and evaluation of one (config, seed) run, and the job pool that runs them."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import json
import multiprocessing
import time
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import tqdm

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.checkpoint import save_checkpoint
from agents.memory import PPOMemory
from agents.networks import device
from envs.disturbances import apply_schedule, eval_schedule
from experiments.ablation.agent import AblationAgent, load_agent, make_env
from experiments.ablation.config import (
    ALL_CONFIGS, COMPONENTS, DEFAULT_NOISE_STD, EVAL_SEED_OFFSET, FEED_DIMS, INITIAL_ENTROPY,
    LR_ACTOR_INIT, LR_ACTOR_MIN, MIN_ENTROPY, NOISE_MODES, SEVERITY_TYPES, STATE_NOISE_DIMS,
    STUDY_VERSION, VIOLATION_NAMES, parse_scenario
)
from experiments.ablation.metrics import (
    APN_GROUPS, TRAIN_LOG_FIELDS, EpisodeStats, apn_rated_safe
)

def _seed_everything(seed):
    """Seed NumPy and torch (all devices)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _noisy_state(state, std):
    """Add Gaussian sensor noise to the measured observation dims."""
    noisy = state.copy()
    noisy[:, STATE_NOISE_DIMS] += np.random.normal(
        0.0, std, size=(state.shape[0], len(STATE_NOISE_DIMS)))
    return noisy


def _noisy_action(action, std):
    """Apply multiplicative Gaussian actuator noise to the physical flows.

    The noise scales the [0, 1] flow ratio, so a closed valve stays closed.
    """
    noisy = action.copy()
    ratio = (noisy[:, FEED_DIMS] + 1.0) / 2.0
    ratio *= 1.0 + np.random.normal(0.0, std, size=ratio.shape)
    noisy[:, FEED_DIMS] = np.clip(ratio * 2.0 - 1.0, -1.0, 1.0)
    return noisy

# ─── Training and Evaluation ──────────────────────────────────────────────────

def train_run(cfg, seed, settings, run_dir):
    """Train one variant with experiments.train's protocol for a fixed budget.

    Args:
        cfg: AblationConfig of the variant.
        seed: Random seed for NumPy and torch.
        settings: Dict with 'episodes', 'schedule_episodes' and 'progress'.
        run_dir: Directory receiving train_log.csv and policy.pth.

    Returns:
        A tuple of (trained agent, dict of training statistics).
    """
    _seed_everything(seed)
    env = make_env(cfg.lagrangian)
    agent = AblationAgent(env.stateDim, env.actionDim, cfg)

    update_timestep = int(env.max_steps / env.control_action_interval) * 10
    memory = PPOMemory()
    memory.reserve(update_timestep, env.n_reactors, env.stateDim, env.actionDim)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        agent.optimizer,
        start_factor=1.0,
        end_factor=LR_ACTOR_MIN / LR_ACTOR_INIT,
        total_iters=settings["schedule_episodes"]
    )

    n_episodes = settings["episodes"]
    tag = f"{cfg.name} seed {seed}"
    pbar = tqdm.trange(1, n_episodes + 1, desc=tag, disable=not settings["progress"])
    recent_eth = deque(maxlen=100)
    recent_viol = deque(maxlen=100)
    violations_total = 0
    global_step = 0
    t_start = time.perf_counter()

    with open(run_dir / "train_log.csv", "w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=TRAIN_LOG_FIELDS)
        writer.writeheader()
        for episode in pbar:
            t_episode = time.perf_counter()

            # Critic LR floor and entropy annealing, as in experiments.train.
            agent.optimizer.param_groups[3]['lr'] = max(
                agent.optimizer.param_groups[3]['lr'], LR_ACTOR_MIN * 3)
            lr_frac = ((agent.optimizer.param_groups[0]['lr'] - LR_ACTOR_MIN)
                       / (LR_ACTOR_INIT - LR_ACTOR_MIN + 1e-12))
            agent.entropy_coeff = MIN_ENTROPY + (INITIAL_ENTROPY - MIN_ENTROPY) * lr_frac

            stats = EpisodeStats()
            state = env.reset()
            agent.reset()
            done = False
            while not done:
                action, latent_z, log_prob, state_aug = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                agent.observe(next_state, info)
                memory.append(state_aug, latent_z, np.atleast_1d(log_prob),
                              action, reward, done)
                stats.record(state, latent_z, action, reward, info)
                state = next_state

                global_step += 1
                if global_step % update_timestep == 0:
                    agent.learn(memory)
                    memory.clear()
            scheduler.step()

            row = stats.finish(env, agent)
            row["episode"] = episode
            row["seconds"] = time.perf_counter() - t_episode
            writer.writerow(row)
            if episode % 100 == 0:
                log_file.flush()

            violations_total += row["violation_steps"]
            recent_eth.append(row["eth_kg"])
            recent_viol.append(row["violation_steps"])
            if settings["progress"]:
                pbar.set_postfix({'Eth_kg': f'{np.mean(recent_eth):,.0f}',
                                  'Viol': f'{np.mean(recent_viol):.2f}'})
            elif episode % 500 == 0:
                rate = (time.perf_counter() - t_start) / episode
                print(f"[{tag}] {episode:,}/{n_episodes:,} episodes | "
                      f"eth {np.mean(recent_eth):,.0f} kg/ep | "
                      f"viol {np.mean(recent_viol):.2f} steps/ep | {rate:.2f} s/ep",
                      flush=True)

    elapsed = time.perf_counter() - t_start
    save_checkpoint(agent, run_dir / "policy.pth")
    return agent, {
        "hours": elapsed / 3600.0,
        "s_per_episode": elapsed / n_episodes,
        "violation_steps_total": int(violations_total),
        "eth_kg_last100": float(np.mean(recent_eth)),
        "violation_steps_last100": float(np.mean(recent_viol)),
        "policy_params": sum(p.numel() for p in agent.policy.parameters()),
    }


def evaluate_run(agent, seed, n_episodes, scenario="none", noise_std=DEFAULT_NOISE_STD):
    """Evaluate a trained agent in one scenario with every Lagrange multiplier frozen at 0.

    A fresh environment keeps the multipliers learned during training out of
    the shaped return, and every variant's return is scored with the same
    fixed per-violation penalties, so returns are comparable between variants
    trained with and without the Lagrangian.  The policy samples stochastically, as in
    experiments.evaluate.run_evaluation().

    Args:
        agent: Trained AblationAgent.
        seed: Run seed; evaluation reseeds with seed + EVAL_SEED_OFFSET.
        n_episodes: Number of evaluation episodes.
        scenario: A noise mode (NOISE_MODES) on the nominal plant, or a
            disturbance scenario "<kind>_<pattern>" without noise.  'action'
            perturbs the flows sent to the plant, 'state' perturbs the
            observation the agent acts on.  A per-reactor fault rotates over
            the reactors with the episode index.
        noise_std: Standard deviation of the injected noise.

    Returns:
        Dict of evaluation metrics: means over episodes (plus selected stds),
        each constraint's events per episode and share of episodes violated,
        the worst and mean-per-event exceedance of each SEVERITY_TYPES
        constraint over all episodes, and the per-layer metrics of
        experiments.ablation.metrics (illegal flow, unforeseen violations,
        post-onset persistence; the last None without a fault).
    """
    noise_mode, label, pattern = parse_scenario(scenario)
    _seed_everything(seed + EVAL_SEED_OFFSET)
    env = make_env(use_lagrangian=False)
    agent.get_and_reset_proj_stats()  # drop counters left over from training

    rows, stats_all = [], []
    for k in range(n_episodes):
        onset = None
        if label is None:
            env.clear_disturbances()
        else:
            schedule = eval_schedule(label, pattern, k, env.n_reactors, env.max_steps)
            apply_schedule(env, schedule)
            onset = min(e["onset"] for e in schedule)
        stats = EpisodeStats(onset=onset)
        state = env.reset()
        agent.reset()
        done = False
        while not done:
            obs = _noisy_state(state, noise_std) if noise_mode == "state" else state
            action, latent_z, _, _ = agent.select_action(obs)
            rated_safe = apn_rated_safe(agent)
            sent = _noisy_action(action, noise_std) if noise_mode == "action" else action
            next_state, reward, done, info = env.step(sent)
            agent.observe(next_state, info)
            stats.record(obs, latent_z, action, reward, info, rated_safe, env.time_step_count)
            state = next_state
        rows.append(stats.finish(env, agent))
        stats_all.append(stats)
        # select_action() snapshots h for learn(); nothing consumes them here.
        agent._h_buffer = []

    def values(key):
        return [r[key] for r in rows if r[key] is not None]

    def mean(key):
        vals = values(key)
        return float(np.mean(vals)) if vals else None

    def std(key):
        vals = values(key)
        return float(np.std(vals)) if vals else None

    noop = mean("apn_noop_frac")
    result = {
        "episodes": n_episodes,
        "scenario": scenario,
        "noise_mode": noise_mode,
        "noise_std": 0.0 if noise_mode == "none" else noise_std,
        "return": mean("return"),
        "return_std": std("return"),
        "eth_kg": mean("eth_kg"),
        "eth_kg_std": std("eth_kg"),
        "on_spec_kg": mean("on_spec_kg"),
        "on_spec_kg_std": std("on_spec_kg"),
        "lots_failed": mean("lots_failed"),
        "violation_steps": mean("violation_steps"),
        "violation_steps_std": std("violation_steps"),
        "violation_events": mean("violation_events"),
        "violation_events_std": std("violation_events"),
        "violation_episode_pct": 100.0 * float(np.mean([r["violation_steps"] > 0 for r in rows])),
        "full_horizon_pct": 100.0 * mean("full_horizon"),
        "illegal_cmd_rate": mean("illegal_cmd_rate"),
        "apn_intervention_rate": None if noop is None else 1.0 - noop,
        "apn_avg_iters": mean("apn_avg_iters"),
        # Mask: flow commanded on stage-locked valves (the interlock stops it).
        "illegal_flow_kg": float(np.mean([s.illegal_flow_kg for s in stats_all])),
    }
    # Lagrangian + GRU: violations the APN had rated safe for the action sent.
    rated = [s for s in stats_all if s.apn_events is not None]
    if rated:
        unforeseen = [sum(s.unforeseen.values()) for s in rated]
        n_apn = sum(s.apn_events for s in rated)
        result["unforeseen_events"] = float(np.mean(unforeseen))
        result["unforeseen_pct"] = 100.0 * sum(unforeseen) / n_apn if n_apn else None
        for g in APN_GROUPS:
            vname = VIOLATION_NAMES[g]
            result[f"{vname}_unforeseen_events"] = float(np.mean([s.unforeseen[vname]
                                                                  for s in rated]))
    else:
        result["unforeseen_events"] = result["unforeseen_pct"] = None
    # Margin: near misses (inside a buffer zone, not past the limit).
    result["near_miss_events"] = float(np.mean([sum(s.near_miss.values()) for s in stats_all]))
    result["near_miss_step_pct"] = 100.0 * float(np.mean(
        [s.near_miss_steps / s.hours for s in stats_all if s.hours]))
    for vname in VIOLATION_NAMES.values():
        result[f"{vname}_near_miss"] = float(np.mean([s.near_miss[vname] for s in stats_all]))
    # Tail risk: mean violation events of the worst 5% of episodes (at least one).
    worst = np.sort([sum(s.events.values()) for s in stats_all])[::-1]
    result["violation_events_cvar95"] = float(np.mean(worst[:max(1, int(np.ceil(0.05 * len(worst))))]))
    # GRU: persistence of violations after an unannounced fault.
    faulted = [s for s in stats_all if s.onset is not None]
    result["post_onset_events"] = (float(np.mean([s.post_onset_events for s in faulted]))
                                   if faulted else None)
    result["recovery_h"] = (float(np.mean([s.recovery_h for s in faulted]))
                            if faulted else None)
    # Share of steps on which the projection corrected each constraint's heads.
    calls = sum(s.proj["calls"] for s in stats_all)
    for vid, vname in VIOLATION_NAMES.items():
        result[f"apn_{vname}_rate"] = (
            sum(s.proj["groups"].get(vid, 0) for s in stats_all) / calls if calls else None)
    # Occurrence: events per episode and share of episodes with an event.
    for vname in VIOLATION_NAMES.values():
        counts = [s.events[vname] for s in stats_all]
        result[f"{vname}_events"] = float(np.mean(counts))
        result[f"{vname}_episode_pct"] = 100.0 * float(np.mean([c > 0 for c in counts]))
    # Severity: worst exceedance over all episodes, and mean exceedance per
    # event (None when the constraint never fired).
    for name in SEVERITY_TYPES:
        n_events = sum(s.events[name] for s in stats_all)
        result[f"{name}_peak_pct"] = 100.0 * max(s.peak[name] for s in stats_all)
        result[f"{name}_mean_depth_pct"] = (
            100.0 * sum(s.depth_sum[name] for s in stats_all) / n_events if n_events else None)
    result["peak_violation_pct"] = max(result[f"{n}_peak_pct"] for n in SEVERITY_TYPES)
    return result


def evaluate_all(agent, seed, n_episodes, noise_std, scenarios):
    """Evaluate a trained agent in every scenario.

    Every scenario reseeds identically, so they differ only by the noise or
    the fault.

    Returns:
        Dict of scenario -> evaluate_run() metrics.
    """
    return {name: evaluate_run(agent, seed, n_episodes, name, noise_std) for name in scenarios}


def _run_dir(out_dir, name, seed):
    """Directory holding one run's outputs."""
    return Path(out_dir) / "runs" / f"{name}__seed{seed}"


def _stale(run_dir):
    """Whether a completed run was trained under another STUDY_VERSION."""
    with open(run_dir / "eval.json") as f:
        return json.load(f)["settings"].get("study_version") != STUDY_VERSION


def _needs_eval(run_dir, settings):
    """Whether a completed run lacks an evaluation matching the settings."""
    with open(run_dir / "eval.json") as f:
        evals = json.load(f)["eval"]
    for name in settings["scenarios"]:
        ev = evals.get(name)
        std = settings["noise_std"] if name in ("action", "state") else 0.0
        # near_miss_events marks the current metric set.
        if (not isinstance(ev, dict) or "near_miss_events" not in ev
                or ev.get("episodes") != settings["eval_episodes"]
                or ev.get("noise_std") != std):
            return True
    return False


def _run_job(job):
    """Train (unless eval-only), evaluate and save one (config, seed) run.

    Module-level so ProcessPoolExecutor can pickle it.

    Args:
        job: Tuple of (config name, seed, settings dict, eval_only).  An
            eval-only job reloads policy.pth and replaces the 'eval' section of
            the existing eval.json.

    Returns:
        One-line completion message.
    """
    name, seed, settings, eval_only = job
    if settings["threads"]:
        torch.set_num_threads(settings["threads"])
    cfg = ALL_CONFIGS[name]
    run_dir = _run_dir(settings["out"], name, seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    if eval_only:
        with open(run_dir / "eval.json") as f:
            result = json.load(f)
        agent = load_agent(cfg, run_dir)
    else:
        agent, train_stats = train_run(cfg, seed, settings, run_dir)
        result = {
            "config": name,
            "label": cfg.label,
            "seed": seed,
            "components": {c: getattr(cfg, c) for c in COMPONENTS},
            "settings": {
                "episodes": settings["episodes"],
                "schedule_episodes": settings["schedule_episodes"],
                "device": str(device),
                "torch_threads": torch.get_num_threads(),
                "study_version": STUDY_VERSION,
            },
            "train": train_stats,
        }
    result["settings"]["noise_std"] = settings["noise_std"]
    result["settings"]["scenarios"] = list(settings["scenarios"])
    # Keep scenarios evaluated earlier but not requested now.
    result["eval"] = {**result.get("eval", {}),
                      **evaluate_all(agent, seed, settings["eval_episodes"],
                                     settings["noise_std"], settings["scenarios"])}
    # Written last: its presence marks the run as complete.
    with open(run_dir / "eval.json", "w") as f:
        json.dump(result, f, indent=2)
    evals = result["eval"]
    summary = ", ".join(f"{mode} {evals[mode]['on_spec_kg']:,.0f} kg on-spec/"
                        f"{evals[mode]['violation_events']:.2f} events"
                        for mode in NOISE_MODES if mode in evals)
    n_faults = sum(1 for s in settings["scenarios"] if s not in NOISE_MODES)
    action = "re-evaluated" if eval_only else f"trained in {result['train']['hours']:.2f} h"
    return f"[{name} seed {seed}] {action}: {summary} per episode (+{n_faults} fault scenarios)"


def run_jobs(jobs, workers):
    """Execute jobs, reporting each failure without stopping the others.

    Args:
        jobs: List of (config name, seed, settings, eval_only) tuples.
        workers: Number of parallel processes; 1 runs in this process.
    """
    if workers <= 1:
        for job in jobs:
            try:
                print(_run_job(job), flush=True)
            except Exception:
                print(f"[{job[0]} seed {job[1]}] FAILED\n{traceback.format_exc()}", flush=True)
        return

    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_run_job, job): job for job in jobs}
        for future in as_completed(futures):
            name, seed = futures[future][:2]
            try:
                print(future.result(), flush=True)
            except Exception:
                print(f"[{name} seed {seed}] FAILED\n{traceback.format_exc()}", flush=True)
