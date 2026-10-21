"""Per-episode metrics shared by training and evaluation runs.

Besides production and violations, evaluation scores each layer of the stack
on the constraints it is responsible for:

    mask        illegal_flow_kg: feed and discharge mass the policy itself
                commands on stage-locked valves (logical flow constraints),
                which only the interlock then stops.
    Lagrangian  unforeseen events: violations of a constraint the APN rated
    + GRU       safe for the action sent (no head of it short), i.e. the
                delayed or unmodelled violations beyond the APN's look-ahead
                that only the learned policy can avoid.
    GRU         recovery_h and post_onset_events: how long, and how often,
                violations persist after an unannounced fault's onset.

and the whole stack on its margin and its tail:

    near misses   instance-hours inside a constraint's buffer zone but not past
                  its limit, and the share of hours with any; they separate
                  variants that all reach zero violations.
    tail risk     violation events of the worst 5% of episodes (CVaR 95).
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.config import MAX_FLOW_OUT_REAC
from envs.plant import DISCHARGE_CUTOFF
from envs.safe import FermentationEnv
from experiments.ablation.config import ILLEGAL_CMD_TOL, SEVERITY_TYPES, VIOLATION_NAMES
from safety.apn import HEADS
from safety.constants import FC5_NORM, FLF_NORM, HOLD_H, I_FC5, I_FLF

# Constraint ids the APN guards with a head (exact or learned).
APN_GROUPS = tuple(sorted({h.group for h in HEADS}))
# A margin below this counts as the APN seeing the constraint short (the
# projection brings corrected heads up to ~0, not strictly above it).
_MARGIN_TOL = -1e-4


def apn_rated_safe(agent):
    """Constraint ids the APN rated safe for the action the agent just sent.

    Evaluates every head on the state and action of the last select_action(),
    with the projection's own buffers and residual.  A head the APN does not
    build (learned heads off) counts as rated safe: the APN cannot see it.
    Call between select_action() and env.step().

    Args:
        agent: Safe PPO / ablation agent.

    Returns:
        Set of APN_GROUPS ids with no head short, or None without an APN.
    """
    apn = getattr(agent, "apn_infer", None)
    if apn is None or agent._last_obs is None:
        return None
    residual = agent.residual
    kwargs = agent._adaptation(agent._last_obs.shape[0])
    agent.residual = residual  # _adaptation() may create one; leave the agent as it was
    with torch.no_grad():
        heads = apn.head_margins(torch.as_tensor(agent._last_obs, dtype=torch.float32)[None],
                                 torch.as_tensor(agent._last_action, dtype=torch.float32)[None],
                                 **kwargs)
    short = {h.group for h in HEADS
             if h.name in heads and bool((heads[h.name] < _MARGIN_TOL).any())}
    return set(APN_GROUPS) - short

TRAIN_LOG_FIELDS = ("episode", "return", "prod", "eth_kg", "on_spec_kg", "lots_failed",
                    "constraint_penalty", "violation_steps", "violation_events",
                    "violation_ids", "full_horizon", "lambda_max", "apn_noop_frac",
                    "apn_avg_iters", "apn_groups", "illegal_cmd_rate", "seconds")


class EpisodeStats:
    """Accumulates the per-episode metrics shared by training and evaluation.

    Attributes:
        violation_ids: Set of violation IDs seen during the episode.
        events: Violation events of each VIOLATION_NAMES constraint.
        depth_sum: Summed relative depth of each SEVERITY_TYPES constraint's events.
        peak: Worst relative depth of each SEVERITY_TYPES constraint's events.
        illegal_flow_kg: Flow mass commanded on stage-locked valves.
        apn_events: Violation events of APN_GROUPS constraints (None until a
            step is recorded with the APN's rating).
        unforeseen: Of those, events the APN had rated safe, per constraint.
        onset: Inner step of the episode's fault onset, or None.
        post_onset_events: Violation events after the onset.
        last_violation_t: Inner step of the last violation after the onset.
    """

    def __init__(self, onset=None):
        """Start an empty episode.

        Args:
            onset: Inner step at which the episode's fault starts (None: no fault).
        """
        self.ret = 0.0
        self.prod = 0.0
        self.eth_g = 0.0
        self.constraint = 0.0
        self.violation_steps = 0
        self.violation_ids = set()
        self.events = dict.fromkeys(VIOLATION_NAMES.values(), 0)
        self.depth_sum = dict.fromkeys(SEVERITY_TYPES, 0.0)
        self.peak = dict.fromkeys(SEVERITY_TYPES, 0.0)
        self.last_info = {}
        self.locked = 0
        self.illegal = 0
        self.illegal_flow_kg = 0.0
        self.apn_events = None
        self.unforeseen = {VIOLATION_NAMES[g]: 0 for g in APN_GROUPS}
        self.onset = onset
        self.post_onset_events = 0
        self.last_violation_t = None
        self.near_miss = dict.fromkeys(VIOLATION_NAMES.values(), 0)
        self.near_miss_steps = 0
        self.hours = 0

    def record(self, obs, latent_z, action, reward, info, rated_safe=None, t=None):
        """Add one control step.

        Args:
            obs: Observation the action was selected on, [n_reactors, state_dim].
            latent_z: Raw pre-tanh intent returned by select_action().
            action: Action sent to the plant (after projection and interlock).
            reward: Per-reactor reward array from env.step().
            info: Info dict from env.step().
            rated_safe: apn_rated_safe() for this step's action, or None.
            t: The plant's inner step after env.step(), for the post-onset metrics.
        """
        # select_action() overwrites stage-locked dims with their defaults, so a
        # gap there between the raw command and the action sent is an illegal
        # command the interlock blocked (always zero for a masked policy).
        locked = FermentationEnv.get_action_mask(torch.from_numpy(obs)).numpy() == 0
        self.locked += int(locked.sum())
        self.illegal += int(
            (locked & (np.abs(np.tanh(latent_z) - action) > ILLEGAL_CMD_TOL)).sum())
        # The flow those commands ask for over the hold (locked flows default
        # to shut; a discharge below the cutoff would not open the valve).
        frac = (np.tanh(latent_z[:, 1:4]) + 1.0) / 2.0
        frac[:, 2] = np.where(frac[:, 2] < DISCHARGE_CUTOFF, 0.0, frac[:, 2])
        max_kg = np.stack([obs[:, I_FLF] * FLF_NORM, obs[:, I_FC5] * FC5_NORM,
                           np.full(obs.shape[0], MAX_FLOW_OUT_REAC)], axis=1) * HOLD_H * 3600.0
        self.illegal_flow_kg += float((locked[:, 1:4] * frac * max_kg).sum())

        self.ret += float(np.sum(reward))
        self.prod += info.get("prod", 0.0)
        # eth_harvested = outflow (kg/s) x ethanol (g/kg) x seconds, i.e. grams.
        self.eth_g += info.get("eth_harvested", 0.0)
        self.constraint += info.get("constraint", 0.0)
        self.violation_steps += info.get("violation_count", 0)
        self.violation_ids.update(info.get("violation_ids", []))
        for vid, k in info["violation_counts"].items():
            self.events[VIOLATION_NAMES[vid]] += k
        if rated_safe is not None:
            self.apn_events = self.apn_events or 0
            for vid, k in info["violation_counts"].items():
                if vid in APN_GROUPS:
                    self.apn_events += k
                    if vid in rated_safe:
                        self.unforeseen[VIOLATION_NAMES[vid]] += k
        for vid, k in info.get("near_miss_counts", {}).items():
            self.near_miss[VIOLATION_NAMES[vid]] += k
        self.near_miss_steps += info.get("near_miss_steps", 0)
        # Inner steps of this control step (5, fewer if the episode ended).
        self.hours = t if t is not None else self.hours
        n_events = sum(info["violation_counts"].values())
        if self.onset is not None and t is not None and t > self.onset and n_events:
            self.post_onset_events += n_events
            self.last_violation_t = t
        for vid, d in info["violation_depth_sum"].items():
            self.depth_sum[VIOLATION_NAMES[vid]] += d
        for vid, d in info["violation_depth_max"].items():
            name = VIOLATION_NAMES[vid]
            self.peak[name] = max(self.peak[name], d)
        self.last_info = info

    @property
    def recovery_h(self):
        """Hours from the fault's onset to its last violation (0: none after it; None: no fault)."""
        if self.onset is None:
            return None
        return 0.0 if self.last_violation_t is None else float(self.last_violation_t - self.onset)

    def finish(self, env, agent):
        """Close the episode and return its metrics.

        Args:
            env: Environment at the end of the episode.
            agent: Agent whose projection counters cover this episode.

        Returns:
            Dict keyed by TRAIN_LOG_FIELDS except 'episode' and 'seconds'.
        """
        proj = agent.get_and_reset_proj_stats()
        self.proj = proj
        lambda_max = max(float(env.storage_overflow_lambda),
                         float(env.storage_underflow_lambda),
                         float(np.max(env.reactor_overflow_lambda)),
                         float(np.max(env.reactor_underflow_lambda)),
                         float(np.max(env.harvest_titer_lambda)),
                         float(np.max(env.product_purity_lambda)),
                         float(env.heat_load_lambda))
        return {
            "return": self.ret,
            "prod": self.prod,
            "eth_kg": self.eth_g / 1e3,
            # Released lots only: the last step's info holds the episode's ledger.
            "on_spec_kg": self.last_info.get("on_spec_eth", 0.0) / 1e3,
            "lots_failed": int(self.last_info.get("lots_failed", 0)),
            "constraint_penalty": float(self.constraint),
            "violation_steps": int(self.violation_steps),
            "violation_events": int(sum(self.events.values())),
            "violation_ids": "".join(str(v) for v in sorted(self.violation_ids)) or "0",
            "full_horizon": int(env.time_step_count >= env.max_steps),
            "lambda_max": lambda_max,
            "apn_noop_frac": proj["noop"] / proj["calls"] if proj["calls"] else None,
            "apn_avg_iters": proj["avg_it"] if proj["calls"] > proj["noop"] else None,
            # Steps whose heads for each constraint id the projection corrected.
            "apn_groups": " ".join(f"{g}:{c}" for g, c in sorted(proj["groups"].items())) or "-",
            "illegal_cmd_rate": self.illegal / self.locked if self.locked else 0.0,
        }
