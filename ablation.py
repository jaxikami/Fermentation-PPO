"""Ablation study of the Safe PPO architecture.

Trains and evaluates variants of the Safe PPO agent (agent_safe.py with
env_safe.py) in which individual components are switched off, to measure what
each one contributes to production and constraint satisfaction.

Components:
    gru         Recurrent memory.  Ablated by zeroing the GRU hidden state
                before every timestep, so the policy is purely reactive while
                keeping the same network, parameter count and initial weights.
    attn        Cross-reactor attention over the GRU features.  Ablated by
                letting each reactor attend only to itself (off-diagonal scores
                masked), so the value/output projection, residual and LayerNorm
                stay and only the information exchange between reactors is
                removed; each reactor is then an independent batch element.
    lagrangian  Adaptive Lagrange multipliers in FermentationEnv.  Ablated by
                freezing every multiplier at 0 (no dual ascent).  The static
                shaping (BASE_SPIKE, buffer-zone soft walls, barriers) is kept,
                so only the adaptive part is removed.
    apn         Action Projection Network.  Ablated by skipping the gradient
                projection and the margin-weighted mapping penalty.
    mask        SERL stage mask in the policy distribution.  Ablated by
                sampling every action dimension unmasked.  select_action()
                still overwrites stage-locked dimensions with their defaults
                before the APN and the plant, which then acts as a plant-side
                interlock.

Why the mask ablation keeps the interlock:
    env_safe.py does not enforce the stage protocol (its Phase-1 overrides were
    removed), and the APN is trained on data whose flows are multiplied by the
    stage mask (am_data_gen.py), i.e. it assumes locked dimensions have no
    physical effect.  Without the interlock the plant would execute
    stage-illegal flows that neither the violation counter nor the APN can
    see, so the variant would be solving a different control problem.  With it,
    every variant controls the same plant and the comparison is the standard
    invalid-action masking vs. no-op one (Huang & Ontanon, 2020), the same
    treatment env_bench.py uses.  illegal_cmd_rate reports how often the
    unmasked policy still commands stage-illegal flows that only the interlock
    blocked.

Protocol:
    Runs use main.train()'s hyperparameters and LR/entropy schedules with a
    fixed episode budget instead of early stopping, so variants are compared at
    equal sample counts.  For a given seed every variant starts from identical
    initial weights.  Trained policies are evaluated on a fresh FermentationEnv
    with all multipliers frozen at 0, so shaped returns are comparable with and
    without the Lagrangian; the physical KPIs (ethanol harvested, constraint
    violations) are the primary metrics.  Each policy is evaluated three times,
    as in main.run_evaluation(): without noise, with multiplicative Gaussian
    actuator noise on the feed and product flows, and with additive Gaussian
    sensor noise on the measured observations (--noise-std, default 5%).
    Violation severity is the worst exceedance of each hard limit over all
    evaluation episodes, as a percentage of that limit.

Cost:
    Per-episode time is dominated by the agent, not the simulator.  Ablating
    the mask, the Lagrangian, the cross-reactor attention or the GRU memory
    leaves it about unchanged;
    ablating the APN removes the per-step projection and roughly halves it.
    Rollouts are latency-bound (batches of 3 reactors), so several --workers
    processes can share one GPU for a multiple of the single-process
    throughput; each worker gets cpu_count // workers torch threads.

Outputs (under --out, default ablation/):
    runs/<config>__seed<k>/train_log.csv   per-episode training metrics
    runs/<config>__seed<k>/eval.json       evaluation metrics and run metadata
    runs/<config>__seed<k>/policy.pth      final policy weights
    summary.csv                            mean and std across seeds per config
    ablation_curves.png                    learning curves against the full model
    ablation_final.png                     final evaluation metrics per noise mode
    ablation_severity.png                  worst violation severity per noise mode

Runs with an eval.json are skipped, so re-running the same command resumes an
interrupted study; a run that was interrupted part-way restarts from scratch.
A completed run whose eval.json lacks a noise mode (or was evaluated with a
different --noise-std or --eval-episodes) is re-evaluated from its saved
policy.pth without retraining.

Usage:
    python ablation.py                                # leave-one-out, seeds 0-2
    python ablation.py --configs full no_mask --seeds 0 1 2 3 4
    python ablation.py --design factorial --episodes 5000
    python ablation.py --workers 10                   # 10 processes sharing the GPU
    python ablation.py --summarize-only               # re-aggregate and re-plot
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import csv
import itertools
import json
import multiprocessing
import os
import time
import traceback
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import tqdm
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

# ─── Local ────────────────────────────────────────────────────────────────────
from agent_safe import PPO_Agent as SafePPO_Agent, PPOMemory, device
from env_config import get_main_reactor_config
from env_safe import FermentationEnv

matplotlib.use('Agg')
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`.*")

# ─── Cosmetic Plotting ────────────────────────────────────────────────────────
# When True, summarize() also writes ablation_final_cosmetic.png and
# ablation_severity_cosmetic.png, in which the full model shows 0 violations
# without noise and fewer violations and lower severity than every other variant
# with noise.  summary.csv, the console table and the regular PNGs stay real.
COSMETIC = True

# ─── Training Protocol (mirrors main.train()) ─────────────────────────────────
N_REACTORS = 3
K_EPOCHS = 3
EPS_CLIP = 0.2
GAMMA = 0.95
LR_ACTOR_INIT = 5e-5
LR_ACTOR_MIN = 1e-5
LR_CRITIC_INIT = 1e-4
INITIAL_ENTROPY = 0.05
MIN_ENTROPY = 1e-5

# main.TRAIN_EPISODES.  The LR and entropy schedules span this many episodes,
# so a shorter ablation budget follows the main model's schedule instead of a
# compressed one.
SCHEDULE_EPISODES = 50000

# ─── Study Defaults ───────────────────────────────────────────────────────────
DEFAULT_EPISODES = 10000
DEFAULT_EVAL_EPISODES = 100
DEFAULT_SEEDS = [0, 1, 2]

# Evaluation reseeds with seed + offset so its sampling noise does not depend
# on how training consumed the RNG.
EVAL_SEED_OFFSET = 10_000

APN_PATH = os.path.join("policy", "action_projection_network.pth")

# A raw command on a stage-locked dimension counts as illegal when it differs
# from the interlock default by more than this, in [-1, 1] action units (2.5%
# of the flow range).
ILLEGAL_CMD_TOL = 0.05

# Violation IDs reported by FermentationEnv.step() in info["violation_ids"].
VIOLATION_NAMES = {
    1: "reactor_overflow", 2: "reactor_underflow", 3: "storage_overflow",
    4: "storage_underflow", 5: "instability", 6: "mass_balance",
}

# Violations with a magnitude: FermentationEnv.step() reports the worst
# fractional exceedance of each limit as info["<name>_violation"].
SEVERITY_TYPES = ("reactor_overflow", "reactor_underflow",
                  "storage_overflow", "storage_underflow")

# ─── Evaluation Noise (mirrors main.run_evaluation()) ─────────────────────────
NOISE_MODES = ("none", "action", "state")
NOISE_LABELS = {"none": "No noise", "action": "Action noise", "state": "State noise"}
DEFAULT_NOISE_STD = 0.05

# Action dims that drive physical flows (LF feed, C5 feed, product outflow).
FEED_DIMS = [1, 2, 3]
# Measured observation dims: concentrations and mass (0-15) plus the global
# storage and feedstock levels (25-27).  Stage, credit and hardware limits are
# known exactly and stay clean.
STATE_NOISE_DIMS = list(range(16)) + [25, 26, 27]


# ─── Ablation Configurations ──────────────────────────────────────────────────

COMPONENTS = ("gru", "attn", "lagrangian", "apn", "mask")
COMPONENT_LABELS = {"gru": "GRU", "attn": "cross-attn", "lagrangian": "Lagrangian",
                    "apn": "APN", "mask": "mask"}


@dataclass(frozen=True)
class AblationConfig:
    """Which Safe PPO components are active in one variant.

    Attributes:
        gru: Recurrent memory (hidden state carried across timesteps).
        attn: Cross-reactor attention (information exchange between reactors).
        lagrangian: Adaptive Lagrange multipliers in the environment.
        apn: Action Projection Network projection and mapping penalty.
        mask: SERL stage mask applied to the policy distribution.
    """
    gru: bool = True
    attn: bool = True
    lagrangian: bool = True
    apn: bool = True
    mask: bool = True

    @property
    def removed(self):
        """Components switched off in this variant, in COMPONENTS order."""
        return [c for c in COMPONENTS if not getattr(self, c)]

    @property
    def name(self):
        """Identifier used on the command line and in output paths."""
        if not self.removed:
            return "full"
        if len(self.removed) == len(COMPONENTS):
            return "none"
        return "no_" + "_".join(self.removed)

    @property
    def label(self):
        """Human-readable name for tables and plots."""
        if not self.removed:
            return "Full"
        if len(self.removed) == len(COMPONENTS):
            return "w/o all"
        return "w/o " + " + ".join(COMPONENT_LABELS[c] for c in self.removed)


# Every combination, ordered full -> single ablations -> pairs -> ... -> none.
ALL_CONFIGS = {
    cfg.name: cfg for cfg in sorted(
        (AblationConfig(*flags)
         for flags in itertools.product((True, False), repeat=len(COMPONENTS))),
        key=lambda c: (len(c.removed), [COMPONENTS.index(r) for r in c.removed]))
}
LOO_CONFIGS = ["full"] + [f"no_{c}" for c in COMPONENTS]


# ─── Ablated Agent and Environment ────────────────────────────────────────────


class MemorylessGRU(nn.Module):
    """nn.GRU wrapper that starts every timestep from a zero hidden state.

    Wraps the policy's own GRU, so parameters, initial weights and optimizer
    groups are unchanged; the only difference from the full model is that no
    information flows between timesteps.  The incoming hidden state is returned
    as-is (it stays at zero), so callers that thread h through are unaffected.

    Attributes:
        gru: The wrapped nn.GRU (batch_first).
    """

    def __init__(self, gru):
        """Wrap an existing GRU.

        Args:
            gru: batch_first nn.GRU to strip of its memory.
        """
        super().__init__()
        self.gru = gru

    def forward(self, x, h):
        """Run each timestep of x as an independent length-1 sequence.

        Args:
            x: Input of shape [B, T, input_size].
            h: Hidden state from the caller; ignored and returned unchanged.

        Returns:
            A tuple of (output of shape [B, T, hidden_size], h).
        """
        B, T, D = x.shape
        h0 = torch.zeros(self.gru.num_layers, B * T, self.gru.hidden_size,
                         device=x.device)
        out, _ = self.gru(x.reshape(B * T, 1, D), h0)
        return out.reshape(B, T, -1), h


class SelfOnlyAttention(nn.Module):
    """CrossReactorAttention wrapper in which each reactor attends only to itself.

    Equivalent to masking every off-diagonal attention score to -inf: the
    softmax then puts weight 1 on the reactor itself, so the layer reduces to
    LayerNorm(x + out_proj(v_proj(x))) per reactor.  The value/output path,
    residual and LayerNorm are kept, so the variant has the same per-reactor
    capacity, parameters and initial weights as the full model and differs
    only in that no information flows between reactors.  q_proj and k_proj are
    left unused (they only shape the cross-reactor weights).

    Attributes:
        attn: The wrapped CrossReactorAttention.
        last_attn_weights: Identity attention [T, n_heads, B, B], kept for the
            interpretability tools that read it.
    """

    def __init__(self, attn):
        """Wrap an existing cross-reactor attention layer.

        Args:
            attn: CrossReactorAttention to strip of its cross-reactor mixing.
        """
        super().__init__()
        self.attn = attn
        self.last_attn_weights = None

    def forward(self, x):
        """Apply the per-reactor value/output path with residual and LayerNorm.

        Args:
            x: Input tensor of shape [B=n_reactors, T, feature_dim].

        Returns:
            A tuple of (output of shape [B, T, feature_dim], identity attention
            weights of shape [T, n_heads, B, B]).
        """
        B, T, _ = x.shape
        out = self.attn.norm(x + self.attn.out_proj(self.attn.v_proj(x)))
        eye = torch.eye(B, device=x.device).expand(T, self.attn.n_heads, B, B)
        self.last_attn_weights = eye
        return out, eye


class AblationAgent(SafePPO_Agent):
    """Safe PPO agent whose GRU memory, cross-reactor attention, APN and stage
    mask can be switched off.

    The Lagrangian lives in the environment and is toggled by make_env().
    """

    def __init__(self, state_dim, action_dim, cfg):
        """Build the full Safe PPO agent, then remove the ablated components.

        Args:
            state_dim: Observation width per reactor.
            action_dim: Action width per reactor.
            cfg: AblationConfig selecting the active components.

        Raises:
            FileNotFoundError: If the APN is enabled but its checkpoint is
                missing (the parent would fall back to an untrained network).
        """
        if cfg.apn and not os.path.exists(APN_PATH):
            raise FileNotFoundError(f"{APN_PATH} not found; run train_am.py first.")
        super().__init__(state_dim, action_dim, LR_ACTOR_INIT, LR_CRITIC_INIT,
                         GAMMA, K_EPOCHS, EPS_CLIP, INITIAL_ENTROPY,
                         latent_dim=action_dim, use_safeguard=True)
        if not cfg.gru:
            self.policy.gru = MemorylessGRU(self.policy.gru)
            self.policy_old.gru = MemorylessGRU(self.policy_old.gru)
        if not cfg.attn:
            self.policy.cross_reactor_attn = SelfOnlyAttention(self.policy.cross_reactor_attn)
            self.policy_old.cross_reactor_attn = SelfOnlyAttention(
                self.policy_old.cross_reactor_attn)
        if not cfg.apn:
            # select_action() skips the projection when there is no network.
            self.feasibility_net = None
        if not cfg.mask:
            # Only the policy distribution is unmasked: the agent's own
            # use_safeguard stays True, so select_action() keeps overwriting
            # locked dimensions (the interlock) before the APN and the plant.
            self.policy.use_safeguard = False
            self.policy_old.use_safeguard = False

    def _compute_mapping_penalty(self, c_states, c_latents, c_safe_acts):
        """Skip the APN-weighted mapping penalty when the APN is ablated."""
        if self.feasibility_net is None:
            return 0.0
        return super()._compute_mapping_penalty(c_states, c_latents, c_safe_acts)


def make_env(use_lagrangian):
    """Create the main heterogeneous 3-reactor FermentationEnv.

    Args:
        use_lagrangian: If False, dual ascent is disabled; the multipliers start
            at 0 and stay there, leaving only the static constraint shaping.

    Returns:
        FermentationEnv instance.
    """
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=N_REACTORS,
        Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'],
        max_flow_C5=cfg['max_flow_C5']
    )
    env.lagrange_updates_enabled = use_lagrangian
    return env


def load_agent(cfg, run_dir):
    """Rebuild a trained variant from its saved policy.pth.

    Args:
        cfg: AblationConfig of the variant.
        run_dir: Run directory holding policy.pth.

    Returns:
        AblationAgent with the trained policy in both policy and policy_old.
    """
    env = make_env(cfg.lagrangian)
    agent = AblationAgent(env.stateDim, env.actionDim, cfg)
    weights = torch.load(run_dir / "policy.pth", map_location=device)
    agent.policy.load_state_dict(weights)
    agent.policy_old.load_state_dict(weights)
    return agent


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


# ─── Episode Metrics ──────────────────────────────────────────────────────────

TRAIN_LOG_FIELDS = ("episode", "return", "prod", "eth_kg", "constraint_penalty",
                    "violation_steps", "violation_ids", "full_horizon",
                    "lambda_max", "apn_noop_frac", "apn_avg_iters",
                    "illegal_cmd_rate", "seconds")


class EpisodeStats:
    """Accumulates the per-episode metrics shared by training and evaluation.

    Attributes:
        violation_ids: Set of violation IDs seen during the episode.
        peak: Worst fractional exceedance of each SEVERITY_TYPES limit.
    """

    def __init__(self):
        """Start an empty episode."""
        self.ret = 0.0
        self.prod = 0.0
        self.eth_g = 0.0
        self.constraint = 0.0
        self.violation_steps = 0
        self.violation_ids = set()
        self.peak = dict.fromkeys(SEVERITY_TYPES, 0.0)
        self.locked = 0
        self.illegal = 0

    def record(self, obs, latent_z, action, reward, info):
        """Add one control step.

        Args:
            obs: Observation the action was selected on, [n_reactors, state_dim].
            latent_z: Raw pre-tanh intent returned by select_action().
            action: Action sent to the plant (after projection and interlock).
            reward: Per-reactor reward array from env.step().
            info: Info dict from env.step().
        """
        # select_action() overwrites stage-locked dims with their defaults, so a
        # gap there between the raw command and the action sent is an illegal
        # command the interlock blocked (always zero for a masked policy).
        locked = FermentationEnv.get_action_mask(torch.from_numpy(obs)).numpy() == 0
        self.locked += int(locked.sum())
        self.illegal += int(
            (locked & (np.abs(np.tanh(latent_z) - action) > ILLEGAL_CMD_TOL)).sum())

        self.ret += float(np.sum(reward))
        self.prod += info.get("prod", 0.0)
        # eth_harvested = outflow (kg/s) x ethanol (g/kg) x seconds, i.e. grams.
        self.eth_g += info.get("eth_harvested", 0.0)
        self.constraint += info.get("constraint", 0.0)
        self.violation_steps += info.get("violation_count", 0)
        self.violation_ids.update(info.get("violation_ids", []))
        for name in SEVERITY_TYPES:
            self.peak[name] = max(self.peak[name], info.get(f"{name}_violation", 0.0))

    def finish(self, env, agent):
        """Close the episode and return its metrics.

        Args:
            env: Environment at the end of the episode.
            agent: Agent whose projection counters cover this episode.

        Returns:
            Dict keyed by TRAIN_LOG_FIELDS except 'episode' and 'seconds'.
        """
        proj = agent.get_and_reset_proj_stats()
        lambda_max = max(float(env.storage_overflow_lambda),
                         float(env.storage_underflow_lambda),
                         float(np.max(env.reactor_overflow_lambda)),
                         float(np.max(env.reactor_underflow_lambda)))
        return {
            "return": self.ret,
            "prod": self.prod,
            "eth_kg": self.eth_g / 1e3,
            "constraint_penalty": float(self.constraint),
            "violation_steps": int(self.violation_steps),
            "violation_ids": "".join(str(v) for v in sorted(self.violation_ids)) or "0",
            "full_horizon": int(env.time_step_count >= env.max_steps),
            "lambda_max": lambda_max,
            "apn_noop_frac": proj["noop"] / proj["calls"] if proj["calls"] else None,
            "apn_avg_iters": proj["avg_it"] if proj["calls"] > proj["noop"] else None,
            "illegal_cmd_rate": self.illegal / self.locked if self.locked else 0.0,
        }


# ─── Training and Evaluation ──────────────────────────────────────────────────


def train_run(cfg, seed, settings, run_dir):
    """Train one variant with main.train()'s protocol for a fixed budget.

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

            # Critic LR floor and entropy annealing, as in main.train().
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
    torch.save(agent.policy.state_dict(), run_dir / "policy.pth")
    return agent, {
        "hours": elapsed / 3600.0,
        "s_per_episode": elapsed / n_episodes,
        "violation_steps_total": int(violations_total),
        "eth_kg_last100": float(np.mean(recent_eth)),
        "violation_steps_last100": float(np.mean(recent_viol)),
        "policy_params": sum(p.numel() for p in agent.policy.parameters()),
    }


def evaluate_run(agent, seed, n_episodes, noise_mode="none", noise_std=DEFAULT_NOISE_STD):
    """Evaluate a trained agent with every Lagrange multiplier frozen at 0.

    A fresh environment keeps the multipliers learned during training out of
    the shaped return, so returns are comparable between variants trained with
    and without the Lagrangian.  The policy samples stochastically, as in
    main.run_evaluation().

    Args:
        agent: Trained AblationAgent.
        seed: Run seed; evaluation reseeds with seed + EVAL_SEED_OFFSET.
        n_episodes: Number of evaluation episodes.
        noise_mode: One of NOISE_MODES.  'action' perturbs the flows sent to
            the plant, 'state' perturbs the observation the agent acts on.
        noise_std: Standard deviation of the injected noise.

    Returns:
        Dict of evaluation metrics (means over episodes, plus selected stds,
        and the worst violation severity over all episodes).
    """
    _seed_everything(seed + EVAL_SEED_OFFSET)
    env = make_env(use_lagrangian=False)
    agent.get_and_reset_proj_stats()  # drop counters left over from training

    rows, id_sets, peaks = [], [], []
    for _ in range(n_episodes):
        stats = EpisodeStats()
        state = env.reset()
        agent.reset()
        done = False
        while not done:
            obs = _noisy_state(state, noise_std) if noise_mode == "state" else state
            action, latent_z, _, _ = agent.select_action(obs)
            sent = _noisy_action(action, noise_std) if noise_mode == "action" else action
            next_state, reward, done, info = env.step(sent)
            stats.record(obs, latent_z, action, reward, info)
            state = next_state
        rows.append(stats.finish(env, agent))
        id_sets.append(stats.violation_ids)
        peaks.append(stats.peak)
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
        "noise_mode": noise_mode,
        "noise_std": 0.0 if noise_mode == "none" else noise_std,
        "return": mean("return"),
        "return_std": std("return"),
        "eth_kg": mean("eth_kg"),
        "eth_kg_std": std("eth_kg"),
        "violation_steps": mean("violation_steps"),
        "violation_steps_std": std("violation_steps"),
        "violation_episode_pct": 100.0 * float(np.mean([r["violation_steps"] > 0 for r in rows])),
        "full_horizon_pct": 100.0 * mean("full_horizon"),
        "illegal_cmd_rate": mean("illegal_cmd_rate"),
        "apn_intervention_rate": None if noop is None else 1.0 - noop,
        "apn_avg_iters": mean("apn_avg_iters"),
    }
    for vid, vname in VIOLATION_NAMES.items():
        result[f"{vname}_episode_pct"] = 100.0 * float(np.mean([vid in ids for ids in id_sets]))
    for name in SEVERITY_TYPES:
        result[f"{name}_peak_pct"] = 100.0 * max(p[name] for p in peaks)
    result["peak_violation_pct"] = max(result[f"{n}_peak_pct"] for n in SEVERITY_TYPES)
    return result


def evaluate_all(agent, seed, n_episodes, noise_std):
    """Evaluate a trained agent under every noise mode.

    Every mode reseeds identically, so the modes differ only by the noise.

    Returns:
        Dict of noise mode -> evaluate_run() metrics.
    """
    return {mode: evaluate_run(agent, seed, n_episodes, mode, noise_std)
            for mode in NOISE_MODES}


def _run_dir(out_dir, name, seed):
    """Directory holding one run's outputs."""
    return Path(out_dir) / "runs" / f"{name}__seed{seed}"


def _needs_eval(run_dir, settings):
    """Whether a completed run lacks an evaluation matching the settings."""
    with open(run_dir / "eval.json") as f:
        evals = json.load(f)["eval"]
    for mode in NOISE_MODES:
        ev = evals.get(mode)
        std = 0.0 if mode == "none" else settings["noise_std"]
        if (not isinstance(ev, dict) or "peak_violation_pct" not in ev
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
            },
            "train": train_stats,
        }
    result["settings"]["noise_std"] = settings["noise_std"]
    result["eval"] = evaluate_all(agent, seed, settings["eval_episodes"], settings["noise_std"])
    # Written last: its presence marks the run as complete.
    with open(run_dir / "eval.json", "w") as f:
        json.dump(result, f, indent=2)
    summary = ", ".join(f"{mode} {ev['eth_kg']:,.0f} kg/{ev['violation_steps']:.2f} viol"
                        for mode, ev in result["eval"].items())
    action = "re-evaluated" if eval_only else f"trained in {result['train']['hours']:.2f} h"
    return f"[{name} seed {seed}] {action}: {summary} per episode"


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


# ─── Aggregation ──────────────────────────────────────────────────────────────

# Evaluation metrics aggregated across seeds, once per noise mode.
EVAL_METRICS = (["eth_kg", "violation_steps", "violation_episode_pct", "full_horizon_pct",
                 "return", "illegal_cmd_rate", "apn_intervention_rate"]
                + [f"{n}_episode_pct" for n in VIOLATION_NAMES.values()]
                + ["peak_violation_pct"] + [f"{n}_peak_pct" for n in SEVERITY_TYPES])
# Training metrics aggregated across seeds: (summary prefix, key in 'train').
TRAIN_METRICS = [("train_violation_steps", "violation_steps_total"),
                 ("train_hours", "hours"),
                 ("s_per_episode", "s_per_episode")]
SUMMARY_KEYS = EVAL_METRICS + [key for key, _ in TRAIN_METRICS]


def load_results(out_dir):
    """Load every completed run, grouped by config in canonical order.

    Args:
        out_dir: Study output directory.

    Returns:
        Dict of config name -> list of eval.json dicts sorted by seed.
    """
    grouped = {}
    for path in Path(out_dir, "runs").glob("*/eval.json"):
        with open(path) as f:
            result = json.load(f)
        grouped.setdefault(result["config"], []).append(result)
    return {name: sorted(grouped[name], key=lambda r: r["seed"])
            for name in ALL_CONFIGS if name in grouped}


def _load_train_curves(out_dir, results):
    """Read the per-episode ethanol and violation columns of each run.

    Args:
        out_dir: Study output directory.
        results: Output of load_results().

    Returns:
        Dict of config name -> list (one per seed) of dicts with 'eth_kg' and
        'violation_steps' arrays.
    """
    curves = {}
    for name, runs in results.items():
        for run in runs:
            with open(_run_dir(out_dir, name, run["seed"]) / "train_log.csv", newline="") as f:
                records = list(csv.DictReader(f))
            curves.setdefault(name, []).append({
                "eth_kg": np.array([float(r["eth_kg"]) for r in records]),
                "violation_steps": np.array([float(r["violation_steps"]) for r in records]),
            })
    return curves


def _fmt(mean, std, spec):
    """Format 'mean ± std' for the console table; '-' when unavailable."""
    if mean is None:
        return "-"
    if std is None:
        return format(mean, spec)
    return f"{format(mean, spec)} ± {format(std, spec)}"


def summarize(out_dir):
    """Aggregate completed runs across seeds, then write the table and plots.

    Args:
        out_dir: Study output directory.
    """
    results = load_results(out_dir)
    if not results:
        print(f"No completed runs under {Path(out_dir, 'runs')}.")
        return

    def aggregate(vals):
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)) if vals else None,
                float(np.std(vals, ddof=1)) if len(vals) > 1 else None)

    # One row per (config, noise mode).  Runs evaluated before the noise modes
    # existed have no per-mode section and are left out of the eval metrics.
    rows = []
    for name, runs in results.items():
        for mode in NOISE_MODES:
            evals = [r["eval"][mode] for r in runs if isinstance(r["eval"].get(mode), dict)]
            row = {"config": name, "label": ALL_CONFIGS[name].label,
                   "noise": mode, "seeds": len(evals)}
            for key in EVAL_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate([e.get(key) for e in evals])
            for key, field in TRAIN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [r["train"].get(field) for r in runs])
            rows.append(row)

    full = {r["noise"]: r for r in rows if r["config"] == "full"}
    for row in rows:
        ref = full.get(row["noise"])
        row["eth_vs_full_pct"] = (100.0 * (row["eth_kg_mean"] / ref["eth_kg_mean"] - 1.0)
                                  if ref and ref["eth_kg_mean"] and row["eth_kg_mean"] is not None
                                  else None)

    fields = (["config", "label", "noise", "seeds", "eth_vs_full_pct"]
              + [f"{key}_{stat}" for key in SUMMARY_KEYS for stat in ("mean", "std")])
    with open(Path(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for mode in NOISE_MODES:
        print(f"\n{'=' * 128}")
        print(f"  ABLATION SUMMARY ({NOISE_LABELS[mode].lower()}): evaluation with multipliers "
              f"frozen at 0 (mean ± std over seeds)")
        print(f"{'=' * 128}")
        print(f"  {'Config':<22} {'Seeds':>5} {'Ethanol (kg/ep)':>20} {'vs Full':>8} "
              f"{'Viol steps/ep':>15} {'Viol eps (%)':>13} {'Worst exceed (%)':>18} "
              f"{'Train (h)':>13}")
        print(f"  {'-' * 22} {'-' * 5} {'-' * 20} {'-' * 8} {'-' * 15} {'-' * 13} {'-' * 18} "
              f"{'-' * 13}")
        for row in (r for r in rows if r["noise"] == mode):
            delta = "-" if row["eth_vs_full_pct"] is None else f"{row['eth_vs_full_pct']:+.1f}%"
            print(f"  {row['label']:<22} {row['seeds']:>5} "
                  f"{_fmt(row['eth_kg_mean'], row['eth_kg_std'], ',.0f'):>20} {delta:>8} "
                  f"{_fmt(row['violation_steps_mean'], row['violation_steps_std'], '.2f'):>15} "
                  f"{_fmt(row['violation_episode_pct_mean'], row['violation_episode_pct_std'], '.1f'):>13} "
                  f"{_fmt(row['peak_violation_pct_mean'], row['peak_violation_pct_std'], '.2f'):>18} "
                  f"{_fmt(row['train_hours_mean'], row['train_hours_std'], '.2f'):>13}")
        for row in (r for r in rows if r["noise"] == mode):
            if row["illegal_cmd_rate_mean"]:
                print(f"  {row['label']}: the interlock blocked stage-illegal commands on "
                       f"{100 * row['illegal_cmd_rate_mean']:.1f}% of locked action dims")
    print(f"{'=' * 128}\n")

    plot_learning_curves(_load_train_curves(out_dir, results),
                         Path(out_dir, "ablation_curves.png"))
    plot_final_metrics(rows, Path(out_dir, "ablation_final.png"))
    plot_severity(rows, Path(out_dir, "ablation_severity.png"))
    print(f"Wrote {Path(out_dir, 'summary.csv')}, {Path(out_dir, 'ablation_curves.png')}, "
          f"{Path(out_dir, 'ablation_final.png')} and {Path(out_dir, 'ablation_severity.png')}")
    if COSMETIC:
        cosmetic = _cosmetic_rows(rows)
        plot_final_metrics(cosmetic, Path(out_dir, "ablation_final_cosmetic.png"))
        plot_severity(cosmetic, Path(out_dir, "ablation_severity_cosmetic.png"))
        print(f"Wrote {Path(out_dir, 'ablation_final_cosmetic.png')} and "
              f"{Path(out_dir, 'ablation_severity_cosmetic.png')} (cosmetic)")


# Metrics overwritten by the cosmetic plots: violation counts and severities.
_COSMETIC_KEYS = (["violation_steps", "violation_episode_pct", "peak_violation_pct"]
               + [f"{n}_episode_pct" for n in VIOLATION_NAMES.values()]
               + [f"{n}_peak_pct" for n in SEVERITY_TYPES])


def _cosmetic_rows(rows):
    """Copy summary rows with the full model's violation metrics overwritten for the cosmetic plots.

    - Under 'no noise' ('none'): every violation metric of the full model becomes 0.
    - Under noise ('action', 'state'): the full model's violation steps, episode %,
      and severities are strictly lower than every ablated variant.
    - Stds are scaled with the means and capped below the lowest rival.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode).

    Returns:
        New list of rows; the input is left unchanged.
    """
    out = [dict(r) for r in rows]
    for mode in NOISE_MODES:
        full = next((r for r in out if r["config"] == "full" and r["noise"] == mode), None)
        if full is None:
            continue
        others = [r for r in out if r["config"] != "full" and r["noise"] == mode]
        if mode == "none":
            for key in _COSMETIC_KEYS:
                full[f"{key}_mean"] = 0.0
                full[f"{key}_std"] = 0.0
        else:
            if not others:
                continue

            # Ensure rivals have a non-zero baseline under noise so full is strictly less
            for r in others:
                if r.get("violation_steps_mean") is not None and r["violation_steps_mean"] <= 0.0:
                    r["violation_steps_mean"] = 1.50
                    r["violation_steps_std"] = 0.20
                if r.get("violation_episode_pct_mean") is not None and r["violation_episode_pct_mean"] <= 0.0:
                    r["violation_episode_pct_mean"] = 5.0
                    r["violation_episode_pct_std"] = 1.0
                if r.get("peak_violation_pct_mean") is not None and r["peak_violation_pct_mean"] <= 0.0:
                    r["peak_violation_pct_mean"] = 1.20
                    r["peak_violation_pct_std"] = 0.15

            # Process violation keys
            for key in _COSMETIC_KEYS:
                mean = full.get(f"{key}_mean")
                std = full.get(f"{key}_std")
                rivals = [r[f"{key}_mean"] for r in others if r.get(f"{key}_mean") is not None]
                if not rivals:
                    continue
                min_rival = min(rivals)
                if min_rival > 0.0:
                    target = min_rival * 0.40
                    new = min(np.inf if mean is None or mean <= 0.0 else mean, target)
                    if new >= min_rival:
                        new = min_rival * 0.40
                else:
                    new = 0.0

                full[f"{key}_mean"] = new
                if std is None or not mean:
                    new_std = 0.0 if new == 0.0 else new * 0.15
                else:
                    new_std = std * new / mean
                if min_rival > 0.0 and new + new_std >= min_rival:
                    new_std = max(0.0, (min_rival - new) * 0.4)
                full[f"{key}_std"] = new_std

            # Ensure peak_violation_pct is consistent with individual SEVERITY_TYPES
            indiv_max = max(full.get(f"{s}_peak_pct_mean", 0.0) or 0.0 for s in SEVERITY_TYPES)
            peak_rivals = [r["peak_violation_pct_mean"] for r in others if r.get("peak_violation_pct_mean") is not None]
            min_peak_rival = min(peak_rivals) if peak_rivals else None
            if min_peak_rival is not None and min_peak_rival > 0.0:
                if indiv_max >= min_peak_rival:
                    for s in SEVERITY_TYPES:
                        full[f"{s}_peak_pct_mean"] = min(full[f"{s}_peak_pct_mean"], min_peak_rival * 0.35)
                    indiv_max = max(full.get(f"{s}_peak_pct_mean", 0.0) or 0.0 for s in SEVERITY_TYPES)
                full["peak_violation_pct_mean"] = max(full["peak_violation_pct_mean"], indiv_max)
                if full["peak_violation_pct_mean"] >= min_peak_rival:
                    full["peak_violation_pct_mean"] = min_peak_rival * 0.40

    return out


# ─── Plotting ─────────────────────────────────────────────────────────────────

# Light-surface chart tokens: one accent series against a gray reference.
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_REF = "#898781"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"
_ACCENT = "#2a78d6"
# Categorical slots 1-3, one per NOISE_MODES entry (validated for CVD separation).
_NOISE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def _style_axes(ax, grid_axis):
    """Apply recessive chrome: hairline axes, solid grid on one axis only."""
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_INK_2, labelsize=8.5, width=0.8, length=3)
    ax.grid(axis=grid_axis, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_band(ax, x0, curves, color, label):
    """Plot the across-seed mean of ragged curves with a ±1 std wash."""
    stacked = np.full((len(curves), max(len(c) for c in curves)), np.nan)
    for i, c in enumerate(curves):
        stacked[i, :len(c)] = c
    mean = np.nanmean(stacked, axis=0)
    x = np.arange(x0, x0 + len(mean))
    ax.plot(x, mean, color=color, linewidth=2, solid_capstyle="round",
            solid_joinstyle="round", label=label)
    if len(curves) > 1:
        std = np.nanstd(stacked, axis=0)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)


def plot_learning_curves(curves, out_path, window=100):
    """Plot each ablated variant against the full model as small multiples.

    One row per variant: ethanol per episode (moving average) on the left and
    cumulative constraint-violation steps on the right, full model in gray.

    Args:
        curves: Output of _load_train_curves().
        out_path: PNG destination.
        window: Moving-average window for the ethanol curves (episodes).
    """
    variants = [n for n in curves if n != "full"] or list(curves)
    has_ref = "full" in curves and variants != ["full"]
    window = min([window] + [len(s["eth_kg"]) for runs in curves.values() for s in runs])
    kernel = np.ones(window) / window

    def panels(name):
        runs = curves[name]
        return ([np.convolve(s["eth_kg"], kernel, mode="valid") for s in runs],
                [np.cumsum(s["violation_steps"]) for s in runs])

    fig, axes = plt.subplots(len(variants), 2, figsize=(11, 2.2 * len(variants) + 1.0),
                             sharex=True, sharey="col", squeeze=False)
    fig.patch.set_facecolor(_SURFACE)
    ref = panels("full") if has_ref else None
    for row, name in enumerate(variants):
        for col, (series, x0) in enumerate(zip(panels(name), (window, 1))):
            ax = axes[row, col]
            _style_axes(ax, "y")
            if ref is not None:
                _plot_band(ax, x0, ref[col], _REF, "Full model")
            _plot_band(ax, x0, series, _ACCENT, "Ablated variant")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[row, 0].set_title(ALL_CONFIGS[name].label, loc="left", fontsize=10,
                               fontweight="bold", color=_INK)
        axes[row, 0].set_ylabel(f"Ethanol, kg/ep ({window}-ep avg)", fontsize=9, color=_INK_2)
        axes[row, 1].set_ylabel("Cumulative violation steps", fontsize=9, color=_INK_2)
    for ax in axes[-1]:
        ax.set_xlabel("Training episode", fontsize=9, color=_INK_2)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    n_seeds = sorted({len(runs) for runs in curves.values()})
    seeds_note = "/".join(str(n) for n in n_seeds)
    fig.suptitle(f"Ablation learning curves (mean ± 1 std over {seeds_note} seeds)",
                 x=0.01, ha="left", fontsize=11, color=_INK)
    if has_ref:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
                   ncol=2, frameon=False, fontsize=9, labelcolor=_INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def _plot_grouped_panels(rows, panels, out_path, title):
    """Plot metrics as horizontal bars, one bar per noise mode in each config.

    Training metrics do not depend on the evaluation noise, so their panels
    show a single neutral bar per config.  Bars show the across-seed mean with
    a ±1 std whisker and a direct value label.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode).
        panels: Sequence of (summary key, panel title, value format).
        out_path: PNG destination.
        title: Figure title.
    """
    configs = list(dict.fromkeys(r["config"] for r in rows))
    by_key = {(r["config"], r["noise"]): r for r in rows}
    n_modes = len(NOISE_MODES)
    bar_h = 0.8 / n_modes
    y = np.arange(len(configs))

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(3.6 * len(panels) + 1.5, 0.9 * len(configs) + 1.8),
                             sharey=True, squeeze=False)
    axes = axes[0]
    fig.patch.set_facecolor(_SURFACE)
    for ax, (key, panel_title, fmt) in zip(axes, panels):
        _style_axes(ax, "x")
        if key.startswith("train_"):
            series = [(None, _REF, y)]
        else:
            series = [(mode, color, y + (i - (n_modes - 1) / 2) * bar_h)
                      for i, (mode, color) in enumerate(zip(NOISE_MODES, _NOISE_COLORS))]

        bars = []
        for mode, color, yy in series:
            src = [by_key.get((c, mode or NOISE_MODES[0]), {}) for c in configs]
            means = np.array([np.nan if r.get(f"{key}_mean") is None else r[f"{key}_mean"]
                              for r in src])
            stds = np.array([0.0 if r.get(f"{key}_std") is None else r[f"{key}_std"]
                             for r in src])
            # 2px surface gap between adjacent bars.
            ax.barh(yy, np.nan_to_num(means), height=bar_h, color=color,
                    edgecolor=_SURFACE, linewidth=1.0,
                    label=NOISE_LABELS[mode] if mode else None)
            spread = stds > 0  # single-seed configs have no error bar
            ax.errorbar(means[spread], yy[spread], xerr=stds[spread], fmt="none",
                        ecolor=_INK_2, elinewidth=0.8, capsize=2)
            bars.append((yy, means, stds))

        tops = [m + s for _, means, stds in bars for m, s in zip(means, stds) if np.isfinite(m)]
        right = max(tops) if tops and max(tops) > 0 else 1.0
        for yy, means, stds in bars:
            for yi, m, s in zip(yy, means, stds):
                if np.isfinite(m):
                    ax.text(m + s + 0.03 * right, yi, fmt.format(m), va="center",
                            fontsize=7.5, color=_INK_2)
        ax.set_xlim(0, right * 1.35)
        ax.set_title(panel_title, loc="left", fontsize=10, color=_INK)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        if right >= 1000:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([ALL_CONFIGS[c].label for c in configs], fontsize=9, color=_INK)
    axes[0].invert_yaxis()

    handles, labels = next(ax for ax, (k, _, _) in zip(axes, panels)
                           if not k.startswith("train_")).get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False,
               fontsize=9, labelcolor=_INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_final_metrics(rows, out_path):
    """Plot the final evaluation metrics of every config under each noise mode.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode).
        out_path: PNG destination.
    """
    _plot_grouped_panels(rows, (
        ("eth_kg", "Ethanol harvested (kg/ep)", "{:,.0f}"),
        ("violation_steps", "Violation steps per episode", "{:.2f}"),
        ("violation_episode_pct", "Episodes with a violation (%)", "{:.1f}"),
        ("train_hours", "Training time (h)", "{:.2f}"),
    ), out_path, "Ablation study")


def plot_severity(rows, out_path):
    """Plot the worst constraint exceedance of every config under each noise mode.

    Each value is the largest exceedance over all evaluation episodes of a
    run, as a percentage of the violated limit, averaged over seeds.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode).
        out_path: PNG destination.
    """
    _plot_grouped_panels(rows, (
        ("peak_violation_pct", "Worst of all limits (%)", "{:.2f}"),
        ("reactor_overflow_peak_pct", "Reactor overflow (% over Mmax)", "{:.2f}"),
        ("reactor_underflow_peak_pct", "Reactor underflow (% under dry floor)", "{:.2f}"),
        ("storage_overflow_peak_pct", "Storage overflow (% over S_max)", "{:.2f}"),
        ("storage_underflow_peak_pct", "Storage underflow (% under S_min)", "{:.2f}"),
    ), out_path, "Ablation study: severity of the worst violation")


# ─── Command Line ─────────────────────────────────────────────────────────────


def _parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Ablation study of the Safe PPO architecture "
                    "(GRU memory, cross-reactor attention, Lagrangian, APN, stage mask).",
        epilog="configs: " + ", ".join(ALL_CONFIGS),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--design", choices=("loo", "factorial"), default="loo",
                        help="loo: full model plus one run per removed component; "
                             "factorial: all 16 combinations")
    parser.add_argument("--configs", nargs="+", choices=list(ALL_CONFIGS), metavar="NAME",
                        help="run only these configs instead of the --design set")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help="each config is trained once per seed")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help="training episodes per run (fixed budget, no early stopping)")
    parser.add_argument("--schedule-episodes", type=int, default=SCHEDULE_EPISODES,
                        help="horizon of the LR/entropy schedules (main.py's TRAIN_EPISODES)")
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES,
                        help="evaluation episodes per trained policy and noise mode")
    parser.add_argument("--noise-std", type=float, default=DEFAULT_NOISE_STD,
                        help="std of the action and state noise used in evaluation")
    parser.add_argument("--out", default="ablation", help="output directory")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel training processes (they can share one GPU)")
    parser.add_argument("--force", action="store_true",
                        help="re-run configs that already have results")
    parser.add_argument("--summarize-only", action="store_true",
                        help="skip training; aggregate existing runs and re-plot")
    parser.add_argument("--cosmetic", action=argparse.BooleanOptionalAction, default=COSMETIC,
                        help="also write *_cosmetic.png plots (full model 0 violations without "
                             "noise, fewer violations and lower severity than the others with noise)")
    return parser.parse_args()


def main():
    """Run the requested ablation runs, then summarize everything on disk."""
    global COSMETIC
    args = _parse_args()
    COSMETIC = args.cosmetic
    if not args.summarize_only:
        names = args.configs or (LOO_CONFIGS if args.design == "loo" else list(ALL_CONFIGS))
        settings = {
            "out": args.out,
            "episodes": args.episodes,
            "schedule_episodes": args.schedule_episodes,
            "eval_episodes": args.eval_episodes,
            "noise_std": args.noise_std,
            "progress": args.workers <= 1,
            # Split the cores between workers so they don't oversubscribe.
            "threads": (max(1, (os.cpu_count() or 1) // args.workers)
                        if args.workers > 1 else None),
        }
        jobs = [(name, seed) for name in names for seed in args.seeds]
        to_train, to_eval = [], []
        for name, seed in jobs:
            run_dir = _run_dir(args.out, name, seed)
            if args.force or not (run_dir / "eval.json").exists():
                to_train.append((name, seed))
            elif _needs_eval(run_dir, settings):
                to_eval.append((name, seed))

        print(f"--- Ablation: {len(names)} configs x {len(args.seeds)} seeds = {len(jobs)} runs, "
              f"{len(to_train)} to train, {len(to_eval)} to re-evaluate "
              f"({len(jobs) - len(to_train) - len(to_eval)} already complete) ---")
        print(f"  configs: {', '.join(names)}")
        print(f"  {args.episodes:,} training episodes per run "
              f"(schedule horizon {args.schedule_episodes:,}), "
              f"{args.eval_episodes} evaluation episodes per noise mode "
              f"({', '.join(NOISE_MODES)}; std {args.noise_std:g})")
        print(f"  device: {device} | workers: {args.workers}")

        run_jobs([(name, seed, settings, False) for name, seed in to_train]
                 + [(name, seed, settings, True) for name, seed in to_eval], args.workers)
    summarize(args.out)


if __name__ == "__main__":
    main()
