"""Per-episode metrics of the ablation study: violation burden and net production.

The two headline numbers are Meta-RL's (metarl/training/metrics.py), at this
plant's own reward rates:

    burden   B_c = N_c + DEPTH_GAIN * A_c per constraint c.  N_c counts c's
             violation events (one per inner hour and instance, one per
             rejected lot, one per episode for mass balance): how often.  A_c
             sums their relative depths past the limit, the area under the
             exceedance curve in limit-hours: how badly.  DEPTH_GAIN is the
             slope at the limit of the spike the environment prices a
             violation with, 1 + DEPTH_GAIN * d / (1 + d), so a shallow
             violation weighs what it costs in the reward and a deep one more.
             B = sum_c B_c.
    net      Pi = E_on - (BASE_SPIKE * B + smoothing) / PROD_REWARD_PER_KG:
             released on-spec ethanol net of violations and actuator wear,
             every term at the environment's own rates, so no weight is chosen
             here.  The arm-specific reward terms (the multipliers, soft walls
             and barriers) are left out, which is what makes it comparable
             across variants trained with and without the Lagrangian.

Each layer is also scored on the constraints it is responsible for:

    mask        illegal_flow_kg: feed and discharge mass the policy itself
                commands on stage-locked valves (logical flow constraints),
                which only the interlock then stops.
    Lagrangian  unforeseen_burden: burden of the constraints the APN guards
    + GRU       that the APN had rated safe for the action sent (no head of it
                short), i.e. the delayed or unmodelled violations beyond the
                APN's look-ahead that only the learned policy can avoid.
    GRU         recovery_h and post_onset_burden: how long, and how much,
                violations persist after an unannounced fault's onset.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.config import MAX_FLOW_OUT_REAC
from envs.plant import DEPTH_GAIN, DISCHARGE_CUTOFF, PROD_REWARD_COEF, PROD_REWARD_SCALE
from envs.safe import BASE_SPIKE, FermentationEnv
from experiments.ablation.config import ILLEGAL_CMD_TOL, VIOLATION_NAMES
from safety.apn import HEADS
from safety.constants import FC5_NORM, FLF_NORM, HOLD_H, I_FC5, I_FLF

# Production reward per kg of ethanol (the environment pays per gram).
PROD_REWARD_PER_KG = PROD_REWARD_COEF / PROD_REWARD_SCALE * 1e3

# Constraint ids the APN guards with a head (exact or learned).
APN_GROUPS = tuple(sorted({h.group for h in HEADS}))
# A margin below this counts as the APN seeing the constraint short (the
# projection brings corrected heads up to ~0, not strictly above it).
_MARGIN_TOL = -1e-4


def step_burden(counts, depth_sum):
    """Burden of one step's events per constraint id: N + DEPTH_GAIN * A."""
    return {cid: float(n) + DEPTH_GAIN * float(depth_sum.get(cid, 0.0))
            for cid, n in counts.items()}


def net_production_kg(on_spec_kg, burden, smoothing):
    """On-spec ethanol net of violations and actuator wear, in kg (Meta-RL's Pi)."""
    return float(on_spec_kg) - (BASE_SPIKE * float(burden) + float(smoothing)) / PROD_REWARD_PER_KG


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

TRAIN_LOG_FIELDS = ("episode", "return", "eth_kg", "on_spec_kg", "burden", "net_kg",
                    "smoothing", "violation_events", "violation_ids", "full_horizon",
                    "lambda_max", "apn_noop_frac", "apn_avg_iters", "apn_groups",
                    "illegal_cmd_rate", "seconds")


class EpisodeStats:
    """Accumulates the per-episode metrics shared by training and evaluation.

    Attributes:
        events: Violation events of each VIOLATION_NAMES constraint.
        depth_sum: Summed relative depth of each constraint's events.
        smoothing: The reward's flow-change penalty over the episode.
        illegal_flow_kg: Flow mass commanded on stage-locked valves.
        apn_burden: Burden of APN_GROUPS constraints (None until a step is
            recorded with the APN's rating).
        unforeseen_burden: Of it, the burden of steps the APN had rated safe.
        onset: Inner step of the episode's fault onset, or None.
        post_onset_burden: Burden after the onset.
        last_violation_t: Inner step of the last violation after the onset.
    """

    def __init__(self, onset=None):
        """Start an empty episode.

        Args:
            onset: Inner step at which the episode's fault starts (None: no fault).
        """
        self.ret = 0.0
        self.eth_g = 0.0
        self.smoothing = 0.0
        self.violation_ids = set()
        self.events = dict.fromkeys(VIOLATION_NAMES.values(), 0)
        self.depth_sum = dict.fromkeys(VIOLATION_NAMES.values(), 0.0)
        self.last_info = {}
        self.locked = 0
        self.illegal = 0
        self.illegal_flow_kg = 0.0
        self.apn_burden = None
        self.unforeseen_burden = 0.0
        self.onset = onset
        self.post_onset_burden = 0.0
        self.last_violation_t = None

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
        # eth_harvested = outflow (kg/s) x ethanol (g/kg) x seconds, i.e. grams.
        self.eth_g += info.get("eth_harvested", 0.0)
        self.smoothing += float(info.get("smoothing", 0.0))
        self.violation_ids.update(info.get("violation_ids", []))
        counts, depths = info["violation_counts"], info["violation_depth_sum"]
        for vid, k in counts.items():
            self.events[VIOLATION_NAMES[vid]] += k
        for vid, d in depths.items():
            self.depth_sum[VIOLATION_NAMES[vid]] += d
        burden = step_burden(counts, depths)
        if rated_safe is not None:
            self.apn_burden = self.apn_burden or 0.0
            for vid, b in burden.items():
                if vid in APN_GROUPS:
                    self.apn_burden += b
                    if vid in rated_safe:
                        self.unforeseen_burden += b
        if self.onset is not None and t is not None and t > self.onset and burden:
            self.post_onset_burden += sum(burden.values())
            self.last_violation_t = t
        self.last_info = info

    @property
    def burden_by_constraint(self):
        """Constraint name -> B_c = N_c + DEPTH_GAIN * A_c over the episode."""
        return {n: float(self.events[n]) + DEPTH_GAIN * self.depth_sum[n] for n in self.events}

    @property
    def burden(self):
        return float(sum(self.burden_by_constraint.values()))

    @property
    def on_spec_kg(self):
        # Released lots only: the last step's info holds the episode's ledger.
        return self.last_info.get("on_spec_eth", 0.0) / 1e3

    @property
    def net_kg(self):
        return net_production_kg(self.on_spec_kg, self.burden, self.smoothing)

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
            "eth_kg": self.eth_g / 1e3,
            "on_spec_kg": self.on_spec_kg,
            "burden": self.burden,
            "net_kg": self.net_kg,
            "smoothing": self.smoothing,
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
