"""Seeded traces of the environments and agents, the golden master's raw material.

Every function seeds NumPy and torch itself, runs a fixed scenario and returns
plain Python / NumPy data (no tensors), ending with RNG probes: draws taken
from every generator after the scenario, so a change in how many numbers the
code consumes, or in what order, shows up as a different probe.

    env_trace          FermentationEnv / FermentationEnvBench under seeded
                       random actions, with and without a multi-fault schedule
    agent_trace        select_action() / observe() rollout of an agent
    learn_trace        one learn() update on a small rollout buffer
    plant_sim_trace    safety.plant_sim.check_against_env()

tests/golden/record.py writes them to tests/golden/ref/; tests/test_golden.py
compares a fresh run against those files.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# Faults of every kind, staggered over the first episode (inner steps), so
# one schedule exercises every branch of DisturbanceMixin.
MULTI_FAULT = (
    ("leak", 40, 0.02, 0, None),
    ("feed_gain", 60, 1.3, 1, None),
    ("toxin_spike", 90, 6.5, 2, None),
    ("contamination", 120, 0.004, 0, 400),
    ("storage_capacity", 150, 0.9, None, None),
    ("cooling_capacity", 180, 0.8, None, None),
    ("cell_viability", 210, 0.5, 1, None),
    ("disturb_kinetics_decay", 240, 0.3, 2, None),
    ("turnaround_delay", 270, 4.0, None, None),
    ("downstream_rate", 300, 0.5, None, None),
    ("feed_conc", 330, 0.6, None, None),
)

# Per-step plant fields recorded besides _get_full_internal_state().
_EXTRA_FIELDS = ("params", "C_C5", "C_LF", "feed_gain", "_downstream_mult",
                 "_turnaround_mult", "_storage_cap_mult", "_cooling_cap_mult",
                 "_current_leak_rate", "_current_contam_rate", "_current_toxin_mag",
                 "stage_time_remaining", "prev_eth_total")


def seed_all(seed):
    """Seed NumPy's global generator and torch (all devices)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_probe():
    """Draws from every generator the code under test consumes."""
    from agents.networks import device
    return {
        "np": np.random.random(4),
        "torch_cpu": torch.rand(4).numpy(),
        "torch_dev": torch.rand(4, device=device).cpu().numpy(),
    }


def _plain(x):
    """A deep copy of ``x`` with tensors, sets and NumPy scalars made plain."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().copy()
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, set):
        return sorted(x)
    if isinstance(x, (list, tuple)):
        return type(x)(_plain(v) for v in x)
    return x


def _plant_snapshot(env):
    snap = _plain(env._get_full_internal_state())
    for k in _EXTRA_FIELDS:
        if hasattr(env, k):
            snap[k] = _plain(getattr(env, k))
    return snap


def make_env(kind, lagrangian=True):
    """The main 3-reactor plant: 'safe' (FermentationEnv) or 'bench'."""
    from envs.config import get_main_reactor_config
    cfg = get_main_reactor_config()
    if kind == "safe":
        from envs.safe import FermentationEnv as cls
    else:
        from envs.bench import FermentationEnvBench as cls
    env = cls(n_reactors=3, Mmax=cfg['Mmax'], max_flow_LF=cfg['max_flow_LF'],
              max_flow_C5=cfg['max_flow_C5'])
    if kind == "safe":
        env.lagrange_updates_enabled = lagrangian
        env.fixed_violation_penalties = not lagrangian
    return env


def schedule_multi_fault(env):
    env.clear_disturbances()
    for kind, onset, mag, reactor, end in MULTI_FAULT:
        env.schedule_disturbance(kind, onset, mag, reactor=reactor, end_step=end)


def env_trace(kind, faults, lagrangian=True, n_steps=260, seed=0, extreme=False):
    """Outer steps of one environment under seeded random actions.

    Actions are drawn uniformly in [-1, 1] from their own generator; the
    environment is reset whenever an episode ends, so the trace crosses at
    least one episode boundary (terminal lot and mass-balance accounting).
    ``extreme`` pins both feeds fully open and the discharge shut, which
    drains the storage tank (storage underflow) and the feedstock (its
    barriers and the empty-tank cut-off).

    Returns:
        Dict with the reset observations and, per step, the observation,
        reward, done flag, info dict and plant snapshot; then RNG probes.
    """
    seed_all(seed)
    env = make_env(kind, lagrangian)
    if faults:
        schedule_multi_fault(env)
    if extreme:
        # A fifth of the feedstock, so even the stage-locked baseline runs dry.
        env.initial_lf /= 5.0
        env.initial_c5 /= 5.0
    rng = np.random.default_rng(seed + 1)
    out = {"reset": [_plain(env.reset())], "steps": []}
    for _ in range(n_steps):
        action = rng.uniform(-1.0, 1.0, env.n_reactors * env.actionDim)
        if extreme:
            a = action.reshape(env.n_reactors, env.actionDim)
            a[:, 1:3] = 1.0
            a[:, 3] = -1.0
        state, reward, done, info = env.step(action)
        out["steps"].append({"obs": _plain(state), "reward": _plain(reward), "done": bool(done),
                             "info": _plain(info), "plant": _plant_snapshot(env)})
        if done:
            out["reset"].append(_plain(env.reset()))
    out["probe"] = rng_probe()
    return out


def _agent_and_env(kind, ablation=None):
    """A freshly built agent (seeded by the caller) and its environment."""
    if ablation is not None:
        from experiments.ablation.agent import AblationAgent
        from experiments.ablation.agent import make_env as ablation_env
        from experiments.ablation.config import ALL_CONFIGS
        cfg = ALL_CONFIGS[ablation]
        env = ablation_env(cfg.lagrangian)
        return AblationAgent(env.stateDim, env.actionDim, cfg), env
    from experiments.config import RunConfig
    run = RunConfig(baseline=(kind == "bench"), n_reactors=3)
    env = run.make_env()
    agent = run.make_agent(env, 5e-5, 1e-4, 0.95, 3, 0.2, 0.05)
    return agent, env


def _rollout(agent, env, n_steps, memory=None, faults=True):
    """select_action / step / observe for n_steps (resetting on done)."""
    steps = []
    if faults:
        schedule_multi_fault(env)
    state = env.reset()
    agent.reset()
    for _ in range(n_steps):
        action, latent, log_prob, state_aug = agent.select_action(state)
        next_state, reward, done, info = env.step(action)
        if hasattr(agent, "observe"):
            agent.observe(next_state, info)
        if memory is not None:
            memory.append(state_aug, latent, np.atleast_1d(log_prob), action, reward, done)
        steps.append({"action": _plain(action), "latent": _plain(latent),
                      "log_prob": _plain(log_prob), "state_aug": _plain(state_aug),
                      "reward": _plain(reward)})
        state = next_state
        if done:
            state = env.reset()
            agent.reset()
    return steps


def _agent_state(agent):
    """The parts of an agent's per-episode state select_action() evolves."""
    out = {}
    if getattr(agent, "h", None) is not None:
        out["h"] = _plain(agent.h)
    if hasattr(agent, "backoff"):
        out["backoff_delta"] = dict(agent.backoff.delta)
        out["backoff_floor"] = dict(agent.backoff.floor)
    if getattr(agent, "residual", None) is not None:
        out["residual_theta"] = _plain(agent.residual.theta)
        out["residual_beta_s"] = float(agent.residual.beta_s)
    if getattr(agent, "estimator", None) is not None and agent.estimator.x is not None:
        out["estimator_x"] = _plain(agent.estimator.x)
    if hasattr(agent, "get_and_reset_proj_stats"):
        out["proj"] = _plain(agent.get_and_reset_proj_stats())
    return out


def agent_trace(kind, ablation=None, n_steps=40, seed=0):
    """A seeded select_action() rollout under the multi-fault schedule."""
    seed_all(seed)
    agent, env = _agent_and_env(kind, ablation)
    with torch.no_grad():
        steps = _rollout(agent, env, n_steps)
    return {"steps": steps, "agent": _agent_state(agent), "probe": rng_probe()}


def _param_summary(module):
    """Per-parameter norm, sum and leading entries (compact and order-sensitive)."""
    out = {}
    for name, p in module.state_dict().items():
        v = p.detach().float().cpu().numpy().ravel()
        out[name] = {"norm": float(np.linalg.norm(v)), "sum": float(v.sum()),
                     "head": v[:16].copy()}
    return out


def learn_trace(kind, ablation=None, n_steps=96, seed=0):
    """One learn() on an n_steps rollout: losses, grad norms and parameters after.

    The losses are captured by wrapping the agent's _compute_loss (safe agents)
    and the gradient norms by wrapping torch.nn.utils.clip_grad_norm_ (both
    agents), each in the order the update computes them.
    """
    from agents.memory import PPOMemory
    seed_all(seed)
    agent, env = _agent_and_env(kind, ablation)
    memory = PPOMemory()
    memory.reserve(n_steps, env.n_reactors, getattr(agent, "obs_dim", env.stateDim),
                   env.actionDim)
    _rollout(agent, env, n_steps, memory=memory)

    losses, grad_norms = [], []
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *a, **k):
        norm = orig_clip(params, max_norm, *a, **k)
        grad_norms.append(float(norm))
        return norm

    torch.nn.utils.clip_grad_norm_ = clip
    if hasattr(agent, "_compute_loss"):
        orig_loss = agent._compute_loss

        def loss_fn(*a, **k):
            loss = orig_loss(*a, **k)
            losses.append(float(loss.detach()))
            return loss

        agent._compute_loss = loss_fn
    try:
        agent.learn(memory)
    finally:
        torch.nn.utils.clip_grad_norm_ = orig_clip
        agent.__dict__.pop("_compute_loss", None)
    return {"losses": losses, "grad_norms": grad_norms,
            "params": _param_summary(agent.policy),
            "params_old": _param_summary(agent.policy_old),
            "reward_rms": ([agent.reward_rms.mean, agent.reward_rms.var, agent.reward_rms.count]
                           if hasattr(agent, "reward_rms") else None),
            "probe": rng_probe()}


def plant_sim_trace():
    """safety.plant_sim against FermentationEnv over one episode (max abs diffs)."""
    from safety.plant_sim import check_against_env
    seed_all(0)
    return {"diff": check_against_env(hours=600, seed=0), "probe": rng_probe()}


# ─── Registry ─────────────────────────────────────────────────────────────────
# name -> (callable, kind of comparison: "exact" or "torch").
CASES = {
    "env_safe_nominal": (lambda: env_trace("safe", faults=False), "exact"),
    "env_safe_faults": (lambda: env_trace("safe", faults=True), "exact"),
    "env_safe_fixed_penalties": (lambda: env_trace("safe", faults=True, lagrangian=False),
                                 "exact"),
    "env_bench_nominal": (lambda: env_trace("bench", faults=False), "exact"),
    "env_bench_faults": (lambda: env_trace("bench", faults=True), "exact"),
    "env_safe_extreme": (lambda: env_trace("safe", faults=True, extreme=True), "exact"),
    "env_bench_extreme": (lambda: env_trace("bench", faults=True, extreme=True), "exact"),
    "plant_sim": (plant_sim_trace, "exact"),
    "agent_safe": (lambda: agent_trace("safe"), "torch"),
    "agent_bench": (lambda: agent_trace("bench"), "torch"),
    "agent_no_gru": (lambda: agent_trace("safe", ablation="no_gru"), "torch"),
    "agent_no_attn": (lambda: agent_trace("safe", ablation="no_attn"), "torch"),
    "agent_no_mask": (lambda: agent_trace("safe", ablation="no_mask"), "torch"),
    "agent_no_proj": (lambda: agent_trace("safe", ablation="no_proj"), "torch"),
    "learn_safe": (lambda: learn_trace("safe"), "torch"),
    "learn_bench": (lambda: learn_trace("bench"), "torch"),
    "learn_no_grad": (lambda: learn_trace("safe", ablation="no_grad"), "torch"),
}
