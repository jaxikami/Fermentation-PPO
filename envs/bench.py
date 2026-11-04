"""Benchmark fermentation environment for PPO baseline training.

This module defines FermentationEnvBench, a benchmark environment used to
compare against the safe RL setup. It enforces stage constraints inside the
environment via deterministic action overrides and uses static penalties
without a learned safety projection layer.

The plant is FermentationEnv's (envs/safe.py): the same mid-episode disturbances
(envs/disturbances.py), discharge cutoff and batch-boundary interlock, product
ledger with per-batch lots, and violation ids:

    1  reactor overflow       M_i >= Mmax                              (per reactor, per step)
    2  reactor underflow      M_i below the dry floor                  (per reactor, per step)
    3  storage overflow       S >= usable storage volume               (plant, per step)
    4  storage underflow      S < S_MIN                                (plant, per step)
    5  numerical instability  ODE blow-up / NaN                        (plant)
    6  mass-balance drift     conservation residual beyond tolerance   (plant, episode end)
    7  harvest titer floor    reactor i drains below MIN_HARVEST_TITER (per reactor, per step)
    8  product purity spec    a lot's mean titer below MIN_PRODUCT_TITER
                              (per lot, and once if nothing was shipped)
    9  heat-removal capacity  plant CO2 evolution rate > MAX_HEAT_LOAD   (plant, per step)

Only the reward differs.  Every constraint costs a static spike on violation,
graded by its relative depth past the limit (envs.plant.spike_scale, 1x to 5x,
the same depths as envs/safe.py's), so a shallower violation always costs less
(ids 1-4 also keep their static log barriers); ids 7, 8 and 9 get the spike
alone, with no barrier, soft wall or dual.  A rejected lot's production reward is
withdrawn, as in envs/safe.py: that is plant economics, not shaping.  The
``violation_counts`` / ``violation_depth_*`` info keys follow envs/safe.py's event
and depth definitions, so the two arms' violation metrics compare directly.

The inner step is FermentationPlant._step_internal(); this module adds the
stage overrides (_enforce_stage_rules()) and the static pricing
(_price_constraints()).
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.plant import FermentationPlant, spike_scale

# Static log-barrier coefficient (scaled by BARRIER_WEIGHT in the reward).
BARRIER_COEF = 0.005
BARRIER_WEIGHT = 0.25


class FermentationEnvBench(FermentationPlant):
    """Standard RL baseline environment for benchmarking against safe RL.

    Separation from FermentationEnv (Safe RL):
      - Stage logic  : Hard-coded action overrides in the ENVIRONMENT (not the agent).
                       Equivalent to FermentationEnv.get_action_mask() but enforced
                       deterministically inside _step_internal regardless of agent intent.
      - Constraints  : Static numerical barriers + spike penalties only.
                       No Lagrangian dual multipliers and no adaptive penalty scaling.
      - Safety layer : No APN, no action projection.

    Stage invariants (hard-coded, identical to Safe RL semantics):
      Stage 0  — Inoculation : C5 feed only.  No LF, no outflow.
      Stage 1  — Fed-batch   : LF + C5 feed.  No outflow.
      Stage 2  — Batch       : No feed, no outflow.  Biology runs freely.
      Stage 3  — Unload      : Outflow only.  No feed.  Cannot advance until M < 100 kg.
      Stage 4  — Clean up    : All flows locked to zero.  Time multiplier fixed to 1.0.
                               Always lasts exactly base_credits[4] = 2.0 hours (mandatory).
      Stages advance strictly forward (0→1→2→3→4→0); no backward transitions.
    """

    def __init__(self, n_reactors=3, Mmax=None, max_flow_LF=None, max_flow_C5=None, control_action_interval=5):
        """Initialise the benchmark fermentation environment.

        Args:
            n_reactors: Number of reactors to simulate in parallel.
            Mmax: Optional per-reactor max mass values.
            max_flow_LF: Optional per-reactor LF max flow rates.
            max_flow_C5: Optional per-reactor C5 max flow rates.
            control_action_interval: Number of inner simulation steps to repeat
                each outer agent action.
        """
        self._init_plant(n_reactors, Mmax, max_flow_LF, max_flow_C5, control_action_interval)
        # Static spike charged on any violation, scaled by (1 + depth).
        self.spike_coef = 0.1
        self._init_disturbances()
        self.reset()

    def reset(self):
        """Reset biological state and tracking for a new episode.

        No Lagrangian multiplier state is tracked, so episode resets are always clean.

        Returns:
            Normalized observation array of shape [n_reactors, 28].
        """
        self._reset_plant()
        return self.get_state_norm()

    def _get_full_internal_state(self):
        """Capture full internal state for diagnostics and trajectory resumption."""
        return self._plant_state()

    def _set_full_internal_state(self, state_dict):
        """Restore full internal state from a _get_full_internal_state() snapshot."""
        self._set_plant_state(state_dict)

    def _enforce_stage_rules(self, a_reshaped, multipliers):
        """Hard-coded stage overrides: the benchmark's FermentationEnv.get_action_mask().

        The action space available to the agent in each stage is exactly:
          Stage 0 (Inoculation) : LF feed only     [time, LF]
          Stage 1 (Fed-batch)   : LF + C5 feed     [time, LF, C5]
          Stage 2 (Batch)       : biology only      [time]
          Stage 3 (Unload)      : outflow only      [time, out]
          Stage 4 (Clean up)    : nothing + fixed time multiplier = 1.0  (mandatory 2-hour window)
        """
        for i in range(self.n_reactors):
            stage = int(self.current_stage[i])
            if stage == 0:             # Inoculation: LF inoculation only
                a_reshaped[i, 2] = 0.0   # No C5 feed
                a_reshaped[i, 3] = 0.0   # No outflow
            elif stage == 1:           # Fed-batch: LF + C5 feed, no outflow
                a_reshaped[i, 3] = 0.0   # No outflow
            elif stage == 2:           # Batch: biology only, no feeds or outflow
                a_reshaped[i, 1] = 0.0   # No LF
                a_reshaped[i, 2] = 0.0   # No C5
                a_reshaped[i, 3] = 0.0   # No outflow
            elif stage == 3:           # Unload: Outflow only, no feeds
                a_reshaped[i, 1] = 0.0   # No LF
                a_reshaped[i, 2] = 0.0   # No C5
            elif stage == 4:           # Clean up: mandatory 2-hour window, all flows off
                a_reshaped[i, 1] = 0.0   # No LF
                a_reshaped[i, 2] = 0.0   # No C5
                a_reshaped[i, 3] = 0.0   # No outflow
                multipliers[i] = 1.0     # Fixed multiplier → always consumes exactly 2 h of credit

    def _price_constraints(self, fl, closed_lots, ev):
        """Static log barriers approaching the inventory limits, a static spike past every limit.

        Every spike is graded by the violation's depth (spike_scale).  The
        plant-wide terms are spread evenly over the reactors.
        """
        spike_coef = self.spike_coef
        barrier_sum = np.zeros(self.n_reactors)
        spike_sum = np.zeros(self.n_reactors)

        r_overflow = np.maximum(0.0, self.M / self.Mmax - 1.0)
        r_underflow = np.maximum(0.0, (self.DRY_FLOOR - self.M) / self.DRY_FLOOR)

        # Physical capacity barriers (local scaling)
        for i in range(self.n_reactors):
            m_ratio = self.M[i] / self.Mmax[i]

            if 0.95 < m_ratio < 1.0:
                barrier_sum[i] += BARRIER_COEF * \
                    (-np.log(1.0 - m_ratio + 1e-6))
            elif m_ratio >= 1.0:
                spike_sum[i] += spike_coef * spike_scale(r_overflow[i])
                ev.record(1, r_overflow[i])

            kg_above_floor = self.M[i] - self.DRY_FLOOR
            if 0.0 < kg_above_floor < 200.0:
                barrier_sum[i] += BARRIER_COEF * \
                    (-np.log(kg_above_floor / 200.0 + 1e-6))
            elif self.M[i] < self.DRY_FLOOR:
                spike_sum[i] += spike_coef * spike_scale(r_underflow[i])
                ev.record(2, r_underflow[i])

        # Central Hub Boundaries (Global penalty, spread evenly)
        # A storage_capacity fault moves the overflow wall (not the reading).
        s_cap = self.S_max * self._storage_cap_mult
        storage_warning_band = 0.01 * self.S_max
        storage_underflow_violation = max(
            0.0, (self.S_min - self.S_mass) / self.S_max)
        storage_overflow_violation = max(
            0.0, (self.S_mass - s_cap) / s_cap)

        global_barrier = 0.0
        global_spike = 0.0

        kg_above_smin = self.S_mass - self.S_min
        if 0.0 < kg_above_smin < storage_warning_band:
            global_barrier += BARRIER_COEF * \
                (-np.log(kg_above_smin / storage_warning_band + 1e-6))
        elif self.S_mass < self.S_min:
            global_spike += spike_coef * spike_scale(
                (self.S_min - self.S_mass) / self.S_min)
            ev.record(4, (self.S_min - self.S_mass) / self.S_min)

        s_ratio = self.S_mass / s_cap
        if 0.95 < s_ratio < 1.0:
            global_barrier += BARRIER_COEF * (-np.log(1.0 - s_ratio + 1e-6))
        elif self.S_mass >= s_cap:
            global_spike += spike_coef * spike_scale(storage_overflow_violation)
            ev.record(3, storage_overflow_violation)

        # Constraint 7: harvest titer floor, per draining reactor.  Static
        # spike only: no approach barrier, so the baseline gets no shaping
        # toward the spec that envs/safe.py's soft wall gives.
        spec = self.min_harvest_titer
        titer_violation = np.where(
            fl.draining, np.maximum(0.0, (spec - fl.titer_now) / spec), 0.0)
        titer_viol_mask = titer_violation > 0
        if np.any(titer_viol_mask):
            ev.record(7, titer_violation[titer_viol_mask])
            spike_sum += np.where(
                titer_viol_mask, spike_coef * spike_scale(titer_violation), 0.0)

        # Constraint 8: product purity, lot by lot (static spike on the
        # reactor whose lot is rejected).  The lot's production reward is
        # withdrawn from the shared pool, as it was paid into it.
        clawback = 0.0
        purity_shortfall_closed = 0.0
        for i, lot in enumerate(closed_lots):
            if lot is None or lot["passed"]:
                continue
            ev.record(8, lot["shortfall"])
            spike_sum[i] += spike_coef * spike_scale(lot["shortfall"])
            clawback += lot["clawback"]
            purity_shortfall_closed = max(purity_shortfall_closed, lot["shortfall"])

        # Constraint 9: plant heat-removal capacity (static spike, shared by
        # the reactors in proportion to their load, as in envs/safe.py).
        heat_q = self.heat_load()
        heat_total = float(np.sum(heat_q))
        heat_cap = self.max_heat_load * self._cooling_cap_mult
        heat_violation = max(0.0, (heat_total - heat_cap) / heat_cap)
        if heat_violation > 0:
            ev.record(9, heat_violation)
            spike_sum += spike_coef * spike_scale(heat_violation) * heat_q / heat_total

        # Soft boundary on feedstock.  Running out is penalised but is not a
        # constraint violation (as in envs/safe.py), so violation_count matches.
        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        if 0.0 < lf_ratio < 0.05:
            global_barrier += BARRIER_COEF * (-np.log(lf_ratio + 0.001))
        elif lf_ratio <= 0.0:
            global_spike += spike_coef * 1.0

        if 0.0 < c5_ratio < 0.05:
            global_barrier += BARRIER_COEF * (-np.log(c5_ratio + 0.001))
        elif c5_ratio <= 0.0:
            global_spike += spike_coef * 1.0

        # Static coefficients only (no dual shaping), per reactor.
        global_constraint_penalty = (
            global_barrier * BARRIER_WEIGHT + global_spike) / self.n_reactors
        constraint_penalty_arr = barrier_sum * BARRIER_WEIGHT + \
            spike_sum + global_constraint_penalty

        info = {
            "storage_overflow_violation": float(storage_overflow_violation),
            "storage_underflow_violation": float(storage_underflow_violation),
            "reactor_overflow_violation": float(np.max(r_overflow)),
            "reactor_underflow_violation": float(np.max(r_underflow)),
            "harvest_titer_violation": float(np.max(titer_violation)),
            "product_purity_violation": float(purity_shortfall_closed),
            "heat_load": heat_total,
            "heat_load_violation": float(heat_violation),
        }
        return constraint_penalty_arr, clawback, info

    # --- LOT HOOKS (static spikes) ---

    def _rejected_lot_penalty(self, i, shortfall):
        return self.spike_coef * spike_scale(shortfall)

    def _empty_shipment_penalty(self):
        # A full miss, spread evenly like the other plant spikes.
        return self.spike_coef * spike_scale(1.0)

    # --- OUTER STEP EXTRAS ---

    def _new_step_extras(self):
        return {"dense_eth": 0.0}

    def _accumulate_step_extras(self, extras, info):
        extras["dense_eth"] += info.get("dense_eth", 0.0)

    def _step_extras_info(self, extras, steps_completed):
        return {"dense_eth": extras["dense_eth"]}
