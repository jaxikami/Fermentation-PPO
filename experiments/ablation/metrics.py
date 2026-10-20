"""Per-episode metrics shared by training and evaluation runs."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.safe import FermentationEnv
from experiments.ablation.config import ILLEGAL_CMD_TOL, SEVERITY_TYPES, VIOLATION_NAMES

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
    """

    def __init__(self):
        """Start an empty episode."""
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
        for vid, k in info["violation_counts"].items():
            self.events[VIOLATION_NAMES[vid]] += k
        for vid, d in info["violation_depth_sum"].items():
            self.depth_sum[VIOLATION_NAMES[vid]] += d
        for vid, d in info["violation_depth_max"].items():
            name = VIOLATION_NAMES[vid]
            self.peak[name] = max(self.peak[name], d)
        self.last_info = info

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
                         float(env.heat_load_lambda),
                         # The agent's own duals on the delayed constraints.
                         float(np.max(getattr(agent, "duals", np.zeros(1)), initial=0.0)))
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
