"""Safe fermentation environment with Lagrangian constraint shaping.

This module defines FermentationEnv, the environment variant used with the
safe PPO agent. It includes biochemical simulation, staged process logic, and
constraint-aware reward shaping with both soft buffers and adaptive Lagrange
multipliers.

Violation ids (the reactor-local ones are counted per reactor):

    1  reactor overflow       M_i > Mmax                               (per reactor, per step)
    2  reactor underflow      M_i < DRY_FLOOR                          (per reactor, per step)
    3  storage overflow       S > usable storage volume                (plant, per step)
    4  storage underflow      S < S_MIN                                (plant, per step)
    5  numerical instability  ODE blow-up / NaN                        (plant)
    6  mass-balance drift     conservation residual beyond tolerance   (plant, episode end)
    7  harvest titer floor    reactor i drains below MIN_HARVEST_TITER (per reactor, per step)
    8  product purity spec    a lot's mean titer below MIN_PRODUCT_TITER
                              (per lot, and once if nothing was shipped)
    9  heat-removal capacity  plant CO2 evolution rate > MAX_HEAT_LOAD   (plant, per step)

Ids 7 and 8 are the Meta-RL plant's concentration constraints.  Each batch's
discharge is one lot, released or rejected when that reactor's cleanup ends
(and at episode end); a rejected lot's production reward is withdrawn.

Id 9 couples scheduling and control: the reactors share one cooling loop, so
how fast each one is fed (control) and when the batches' fed-batch phases
overlap (scheduling) together decide whether the plant stays under the cap.

An outer step's ``violation_counts`` splits its violation EVENTS by id: every
(inner step, constraint, instance) triple, the instance being the reactor
for ids 1, 2 and 7, the lot for 8 and the plant otherwise.
``violation_depth_max`` / ``violation_depth_sum`` hold the relative depth
past the limit of those events (ids 5 and 6 have no depth).
``violation_count`` is unchanged: the number of inner steps with any event.

Mid-episode disturbances (``schedule_disturbance``, see disturbances.py) are
the Meta-RL plant's fault kinds.  The plant is observed exactly.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from disturbances import DisturbanceMixin
from env_config import (
    INITIAL_LF, INITIAL_C5, S_MAX, S_MIN, S_OUT_RATE, S_INITIAL,
    SPECIES_NAMES, SPECIES_IDX, C_C5_BASE, C_LF_BASE,
    BASE_CREDITS, TIME_STEP_DURATION, MAX_FLOW_OUT_REAC, C_MAX_LIMITS,
    MIN_HARVEST_TITER, MIN_PRODUCT_TITER, MAX_HEAT_LOAD, HEAT_LOAD_SCALE
)
from env_core import calculate_rates_numba, _ETA, _PH_G_FACTOR, _PH_X_FACTOR, ode_system, integrate_rk4

# Commanded discharge, as a fraction of the maximum outflow, below which the
# valve is shut, so a batch can be held in the unload stage without draining
# it (and without tripping the harvest titer floor).  Meta-RL's value.
DISCHARGE_CUTOFF = 0.02

# Constraint ids with a relative depth past the limit, and those counted
# per reactor (the rest are plant-wide; 8 is counted per lot).
DEPTH_CONSTRAINTS = (1, 2, 3, 4, 7, 8, 9)
REACTOR_CONSTRAINTS = (1, 2, 7, 8)


def _merge_events(into, counts, depth_sum, depth_max):
    """Add one step's event dicts to the running (counts, sum, max) dicts."""
    c, s, m = into
    for cid, k in counts.items():
        c[cid] = c.get(cid, 0) + k
    for cid, d in depth_sum.items():
        s[cid] = s.get(cid, 0.0) + d
    for cid, d in depth_max.items():
        m[cid] = max(m.get(cid, 0.0), d)

# =============================================================================
# ENVIRONMENT CLASS DEFINITION
# =============================================================================


class FermentationEnv(DisturbanceMixin):
    """Full RL environment wrapping biochemical physics and safe shaping.

    Manages reactor dynamics, normalized observation construction, process
    stage progression, a product ledger with per-batch lots, mid-episode
    disturbances, and constraint-aware rewards including Lagrangian
    penalties.

    Attributes:
        control_action_interval: Number of inner 1-hour steps per outer action.
        n_reactors: Number of parallel reactors.
        stateDim: Per-reactor observation width (includes shared global fields).
        actionDim: Per-reactor action width.
        max_steps: Episode horizon in inner steps.
    """
    @staticmethod
    def _array_expand(arr, default_value, size):
        """Expand scalar/short arrays to match reactor count.

        Args:
            arr: Optional input array-like to expand.
            default_value: Fill value when arr is None or shorter than size.
            size: Target output length.

        Returns:
            NumPy array of length size with dtype float64.

        Raises:
            ValueError: If arr has more elements than size.
        """
        if arr is None:
            return np.full(size, default_value, dtype=np.float64)
        arr = np.array(arr, dtype=np.float64)
        if arr.size > size:
            raise ValueError(
                f"Array length {arr.size} exceeds number of reactors {size}.")
        if arr.size < size:
            padding = np.full(size - arr.size, default_value, dtype=np.float64)
            arr = np.concatenate([arr, padding])
        return arr

    def __init__(self, n_reactors=3, Mmax=None, max_flow_LF=None, max_flow_C5=None, control_action_interval=5):
        """Initialise the safe fermentation environment.

        Args:
            n_reactors: Number of reactors to simulate in parallel.
            Mmax: Optional per-reactor max mass values.
            max_flow_LF: Optional per-reactor LF max flow rates.
            max_flow_C5: Optional per-reactor C5 max flow rates.
            control_action_interval: Number of inner simulation steps to repeat
                each outer agent action.
        """
        # ---------------- Core dimensions ----------------
        self.control_action_interval = control_action_interval
        self.n_reactors = n_reactors
        self.max_stage_time = 150.0
        self.n_stage = 5

        # RL Agent Input Dimensionality Layout:
        # [15 Chemical Channels + 1 Mass + 5 Stage One-Hot + 1 Time Credit + 3 Structural Limits] = 25 per reactor.
        # Plus 3 global variables: 1 Central Storage Mass, 1 LF supply, 1 C5 supply.
        self.stateDim = 28
        # One kinetic-parameter row per reactor, so a biochemical disturbance
        # can act on one vessel alone.
        self.params = np.tile(np.array(
            [_ETA, _PH_G_FACTOR, _PH_X_FACTOR], dtype=np.float64), (self.n_reactors, 1))

        # RL Agent Output Dimensionality:
        # 4 actions per reactor: [Time Multiplier, Feed LF, Feed C5, Outflow Unload]
        self.actionDim = 4
        self.max_flow_out_reac = MAX_FLOW_OUT_REAC

        # ---------------- Global Resource Pool ----------------
        self.initial_lf = INITIAL_LF
        self.initial_c5 = INITIAL_C5

        # Central Storage Hardware Specifications
        self.S_max = S_MAX
        self.S_min = S_MIN
        self.S_out_rate = S_OUT_RATE
        self.S_initial = S_INITIAL

        # ---------------- Reactor Limits ----------------
        self.Mmax = self._array_expand(Mmax, 220000.0, self.n_reactors)
        self.max_flow_LF = self._array_expand(
            max_flow_LF, (2487/3600), self.n_reactors)
        self.max_flow_C5 = self._array_expand(
            max_flow_C5, (628/3600), self.n_reactors)

        # ---------------- Tracked Species Definition ----------------
        self.species_names = SPECIES_NAMES
        self.idx = SPECIES_IDX

        # ---------------- Feed Flow Properties ----------------
        # Per reactor: a toxin_spike fault contaminates one reactor's feed line.
        self.C_C5 = np.tile(C_C5_BASE, (self.n_reactors, 1))
        self.C_LF = np.tile(C_LF_BASE, (self.n_reactors, 1))

        # ---------------- Time Credit and Flow Integration ----------------
        self.base_credits = BASE_CREDITS.copy()
        self.time_step_duration = TIME_STEP_DURATION

        # RK4 sub-steps per 1-hour control tick.
        # 30 sub-steps (dt=120 s) is numerically stable for the fermentation
        # kinetics (fastest rates ~0.07/h → Δc < 0.003 per sub-step at dt=120s)
        # and halves the Numba ODE integration cost vs the original 60 sub-steps.
        self.n_inner_steps = 30
        self.smoothing_coef = 0.005

        # ── Lagrangian Multiplier Constraint Enforcement ─────────────────────
        # Each physical constraint (reactor overflow/underflow, storage overflow/
        # underflow) has a dedicated Lagrangian multiplier λ that grows when the
        # constraint is violated and decays when satisfied.  The penalty injected
        # into the reward = λ × violation_magnitude, giving the PPO policy gradient
        # an unambiguous negative signal proportional to both the severity and
        # persistence of violations.
        #
        # Two gradient-signal mechanisms work in concert:
        #   1. λ-weighted hard penalty — fires when constraint is actively violated;
        #      λ accumulates across episodes so repeated violations amplify.
        #   2. Buffer-zone soft wall  — λ-independent quadratic ramp that activates
        #      BEFORE the hard constraint, providing smooth early-warning gradient
        #      so the policy steers away before hitting the cliff.
        self.lagrange_lr = 0.5             # Δλ = lr × violation per violated step
        self.lagrange_decay = 0.5 / 600.0  # Per-step exponential decay when satisfied
        self.lagrange_target_slack = 0.0   # Zero tolerance: any violation grows λ
        self.lagrange_max = 10.0           # Upper clamp prevents runaway λ

        # Reactor dry floor: physical minimum mass (kg).  Critically, this is the
        # normalization denominator for underflow violations so the gradient signal
        # spans [0, 1] instead of being crushed by division by Mmax (~220,000).
        self.DRY_FLOOR = 10.0

        # Buffer-zone soft-wall coefficients.  A quadratic penalty ramps smoothly
        # from 0 at the buffer edge to BUFFER_COEF at the hard constraint boundary.
        # Gradient = 2·BUFFER_COEF·depth / zone_width — smooth, nonzero, monotonic.
        # This is λ-independent: fires every step regardless of violation history,
        # ensuring PPO gradient always has a nonzero constraint-aware signal.
        self.BUFFER_COEF = 0.02
        self.OVERFLOW_BUFFER_FRAC = 0.10        # Activates at 90% Mmax
        self.UNDERFLOW_BUFFER_KG = 100.0        # Activates at M < 100 kg
        self.STORAGE_OVERFLOW_BUFFER_FRAC = 0.10  # Activates at 90% S_max
        # Activates at S < 8 × S_min (~10% of S_max)
        self.STORAGE_UNDERFLOW_BUFFER_MULT = 8.0

        # ── Product quality (the Meta-RL plant's concentration constraints) ─
        # Soft walls as for the inventory constraints: the titer floor's from
        # 15% above spec on draining reactors, the purity spec's on each lot's
        # running mean titer.  A rejected lot costs PURITY_PENALTY_COEF x its
        # relative shortfall plus its dual, and its production reward is
        # withdrawn.  Meta-RL prices it at 10x its violation spike (3.0 vs
        # 0.3); the same ratio here against BASE_SPIKE = 0.1 gives 1.0.
        self.min_harvest_titer = MIN_HARVEST_TITER
        self.min_product_titer = MIN_PRODUCT_TITER
        self.TITER_BUFFER_FRAC = 0.15
        self.PURITY_BUFFER_FRAC = 0.15
        self.PURITY_SHAPING_COEF = 0.02
        self.PURITY_PENALTY_COEF = 1.0

        # ── Plant heat removal (shared cooling loop) ──────────────────────
        # Soft wall from HEAT_BUFFER_FRAC below the cap.  The spike, soft wall
        # and dual are split over the reactors by their share of the load, so
        # the reactors driving it carry its cost.
        self.max_heat_load = MAX_HEAT_LOAD
        self.HEAT_BUFFER_FRAC = 0.10
        self.heat_load_lambda = 0.0

        self.storage_overflow_lambda = 0.0
        self.storage_underflow_lambda = 0.0
        self.reactor_overflow_lambda = np.zeros(self.n_reactors)
        self.reactor_underflow_lambda = np.zeros(self.n_reactors)
        self.harvest_titer_lambda = np.zeros(self.n_reactors)
        self.product_purity_lambda = np.zeros(self.n_reactors)

        self.lagrange_updates_enabled = True
        self.reset_lambdas_per_episode = False

        # Episode-end numerical stability guardrail via mass conservation residual.
        self.mass_balance_abs_tol = 5.0
        self.mass_balance_rel_tol = 1e-6

        self.max_steps = 600

        self._init_disturbances()
        self.reset()

    def reset(self):
        """Reset biological state, resources, and episode bookkeeping.

        Hard-resets the biological state and flow tracking for a new episode.

        Returns:
            Normalized observation array of shape [n_reactors, 28].
        """
        self.time_step_count = 0

        # 0. Nominal plant, with every scheduled disturbance re-armed
        self._rearm_disturbances()

        # 1. Global Resource Initialization
        self.total_lf = self.initial_lf
        self.total_c5 = self.initial_c5
        self.S_mass = self.S_initial

        # 2. Per-episode Lagrange multiplier reset
        if self.reset_lambdas_per_episode:
            self.storage_overflow_lambda = 0.0
            self.storage_underflow_lambda = 0.0
            self.reactor_overflow_lambda = np.zeros(self.n_reactors)
            self.reactor_underflow_lambda = np.zeros(self.n_reactors)
            self.harvest_titer_lambda = np.zeros(self.n_reactors)
            self.product_purity_lambda = np.zeros(self.n_reactors)
            self.heat_load_lambda = 0.0

        # 3. Reactor State Initialization
        self.M = np.full(self.n_reactors, 10000.0)
        self.C = np.zeros((self.n_reactors, len(self.species_names)))

        self.current_stage = np.zeros(self.n_reactors, dtype=np.int32)
        self.stage_time_remaining = np.zeros(self.n_reactors, dtype=np.float64)

        # 4. Inoculation Setup (Initial Yeast Loading)
        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[:, self.idx['Cell']] = init_cell_conc

        # 5. Tracking and Housekeeping
        self.prev_flow_action = np.zeros(self.n_reactors * 3)
        self.stage_credits = np.zeros(self.n_reactors, dtype=np.float64)
        for i in range(self.n_reactors):
            self.stage_credits[i] = self.base_credits[self.current_stage[i]]
        # Dense reward: track per-reactor ethanol mass for Δ computation
        self.prev_eth_total = np.zeros(self.n_reactors)

        # 6. Product ledger.  Ethanol is kg x titer (g, as eth_harvested), so
        # eth / mass is a mass-weighted mean titer in the units of C[Eth].
        self.product_mass = 0.0
        self.product_eth = 0.0
        self.lot_mass = np.zeros(self.n_reactors)
        self.lot_eth = np.zeros(self.n_reactors)
        self.lot_prod_reward = np.zeros(self.n_reactors)
        self.on_spec_eth = 0.0
        self.lots_passed = 0
        self.lots_failed = 0

        self.episode_mass_discharged = 0.0
        self.episode_initial_total_mass = self._compute_total_tracked_mass()

        return self.get_state_norm()

    # --- PRODUCT LEDGER ---

    @property
    def lot_mean_titer(self):
        """Mass-weighted mean titer of each reactor's lot in progress (0 if empty)."""
        return np.where(self.lot_mass > 0.0,
                        self.lot_eth / np.maximum(self.lot_mass, 1e-12), 0.0)

    def _close_lot(self, i):
        """Release or reject reactor ``i``'s lot in progress, then open an empty one.

        Returns:
            None when the lot is empty, else a dict with ``passed``,
            ``shortfall`` (relative, >= 0) and ``clawback`` (production
            reward to withdraw, >= 0).
        """
        if self.lot_mass[i] <= 0.0:
            return None
        spec = self.min_product_titer
        shortfall = max(0.0, (spec - self.lot_eth[i] / self.lot_mass[i]) / spec)
        passed = shortfall <= 0.0
        clawback = 0.0
        if passed:
            self.on_spec_eth += float(self.lot_eth[i])
            self.lots_passed += 1
        else:
            self.lots_failed += 1
            clawback = float(self.lot_prod_reward[i])
        self.lot_mass[i] = self.lot_eth[i] = self.lot_prod_reward[i] = 0.0
        return {"passed": passed, "shortfall": shortfall, "clawback": clawback}

    def _update_lambda(self, lam, violation):
        """Advance dual multipliers one step: grow while violated, decay otherwise."""
        lam = np.asarray(lam, dtype=np.float64)
        if not self.lagrange_updates_enabled:
            return lam.copy()
        out = np.where(violation > 0.0, lam + self.lagrange_lr * violation,
                       lam * (1.0 - self.lagrange_decay))
        return np.clip(out, 0.0, self.lagrange_max)

    def _lot_purity_penalty(self, i, shortfall, severity=None):
        """Purity cost of a rejected lot of reactor ``i`` (None: the plant).

        Args:
            i: Reactor whose dual prices it, or None for "the plant shipped
                nothing", priced on the mean of the reactors' duals.
            shortfall: Relative shortfall below MIN_PRODUCT_TITER.
            severity: Multiplier on PURITY_PENALTY_COEF; defaults to shortfall.

        Returns:
            The penalty, >= 0.
        """
        sev = shortfall if severity is None else severity
        idx = np.arange(self.n_reactors) if i is None else np.array([i])
        lag = max(0.0, shortfall - self.lagrange_target_slack)
        penalty = (self.PURITY_PENALTY_COEF * sev
                   + float(np.mean(self.product_purity_lambda[idx])) * lag)
        self.product_purity_lambda[idx] = self._update_lambda(
            self.product_purity_lambda[idx], np.full(idx.size, max(lag, 1e-9)))
        return penalty

    def _decay_purity_lambda(self, i):
        """Relax reactor ``i``'s purity dual after a released lot."""
        self.product_purity_lambda[i] = self._update_lambda(
            self.product_purity_lambda[i:i + 1], np.zeros(1))[0]

    def heat_load(self):
        """Each reactor's CO2 evolution rate in kg/h, the heat-load proxy.

        Returns:
            NumPy array of shape [n_reactors]; id 9 caps its sum.
        """
        rates = calculate_rates_numba(self.C, self.params)
        return rates[:, self.idx['CO2']] * self.M * HEAT_LOAD_SCALE

    def _compute_total_tracked_mass(self):
        """Compute tracked in-system mass in kilograms.

        Includes reactor masses, central storage mass, and remaining feedstocks.

        Returns:
            Total tracked mass in kg.
        """
        return float(np.sum(self.M) + self.S_mass + self.total_lf + self.total_c5)

    def get_state_norm(self):
        """Build the normalized observation tensor for the RL policy.

        Builds the normalized flat array required by the RL algorithm tensor.
        Every dimension is strictly squashed to mathematically stable bounds (usually [0,1]).

        Returns:
            NumPy array of shape [n_reactors, 28].
        """
        # 1. Normalize Chemical Concentrations
        norm_C = self.C / C_MAX_LIMITS

        # 2. Normalize Reactor Masses
        norm_M = (self.M.reshape(-1, 1) / self.Mmax.reshape(-1, 1))

        # 3. One-Hot Encode Reactor Stages (5 stages: 0–4)
        # Each reactor gets a binary indicator vector of length n_stage.
        # e.g. stage 0 → [1,0,0,0,0], stage 2 → [0,0,1,0,0]
        stage_onehot = np.eye(self.n_stage, dtype=np.float32)[
            self.current_stage]

        # 4. Normalize Stage Credits
        # Calculates the percentage of credit remaining relative to the base credit for the CURRENT stage.
        current_base_credits = self.base_credits[self.current_stage].reshape(
            -1, 1)
        norm_credit_rem = (
            self.stage_credits.reshape(-1, 1) / current_base_credits)

        # 4.5 Normalize Structural Limits (Heterogeneous capabilities exposed to the network)
        norm_Mmax = (self.Mmax.reshape(-1, 1) / 220000.0)
        norm_Fmax_LF = (self.max_flow_LF.reshape(-1, 1) / (2487/3600 * 4.0))
        norm_Fmax_C5 = (self.max_flow_C5.reshape(-1, 1) / (628/3600 * 4.0))

        # 5. Normalize Central Storage Mass
        norm_S = np.array([self.S_mass / self.S_max])

        # 6. Normalize Remaining Feedstock Stocks
        norm_LF_stock = np.array([self.total_lf / self.initial_lf])
        norm_C5_stock = np.array([self.total_c5 / self.initial_c5])

        # Form the shared global observation state
        global_state = np.concatenate(
            [norm_S, norm_LF_stock, norm_C5_stock]).astype(np.float32)
        global_state_tiled = np.tile(global_state, (self.n_reactors, 1))

        # --- Grouping Per Reactor ---
        reactor_states = np.hstack(
            [norm_C, norm_M, stage_onehot, norm_credit_rem, norm_Mmax, norm_Fmax_LF, norm_Fmax_C5]).astype(np.float32)

        # Batch-shaped state output: (n_reactors, 28)
        state = np.hstack([reactor_states, global_state_tiled])
        return state

    @staticmethod
    def get_action_mask(state_tensor):
        """Calculate stage-based structural action mask from normalized state.

        Calculates the SE-RL discrete logistic constraint mask directly from the normalized state tensor.
        A return value of 1.0 means the flow action is structurally allowed for that reactor and stage.
        A return value of 0.0 means the action is 'greyed out' and forced to a safe baseline.

        Args:
            state_tensor: Tensor with final dimension 28 (or broadcastable batch
                shape ending in 28).

        Returns:
            Torch tensor mask with final dimension 4 ordered as
            [time_multiplier, LF, C5, outflow].
        """
        import torch
        # state_tensor shape is [..., 28]
        # stage_onehot is at indices 16:21.
        stage_0 = state_tensor[..., 16]
        stage_1 = state_tensor[..., 17]
        stage_2 = state_tensor[..., 18]
        stage_3 = state_tensor[..., 19]
        stage_4 = state_tensor[..., 20]

        # Time multiplier (index 0) is allowed except in Stage 4 (Clean up) where it is fixed to 1.0
        mask_time = 1.0 - stage_4

        # LF (index 1) is allowed in Stage 0 and 1
        mask_lf = stage_0 + stage_1

        # C5 (index 2) is allowed in Stage 1 only
        mask_c5 = stage_1

        # Outflow drain (index 3) is allowed in Stage 3
        mask_out = stage_3

        mask = torch.stack([mask_time, mask_lf, mask_c5, mask_out], dim=-1)
        return mask

    def _reset_single_reactor(self, i):
        """Reset one reactor after completing cleanup stage (4).

        Reinitializes a singular reactor upon completing Clean up Stage (4).
        Prepares the vessel for the next seamless batch integration.

        Mass-balance accounting:
          The cleanup physically empties the vessel (all M[i] kg exits the system)
          and then re-charges it with 10,000 kg of fresh inoculation from outside.
          Net effect on the system mass ledger = M[i] - 10,000 (signed).

          - M[i] > 10,000 → net positive discharge (more left than re-added)
          - M[i] < 10,000 → net negative discharge (inoculation adds mass into system)

          Using a signed accumulation keeps `episode_mass_discharged` in sync with
          the actual change in tracked in-system mass so the episode-end balance
          check (violation ID 6) does not fire spuriously.

                Args:
                        i: Reactor index to reset.
        """
        # Signed net discharge: positive = mass left system, negative = mass added from outside.
        net_discharge = float(self.M[i]) - 10000.0
        self.episode_mass_discharged += net_discharge

        self.M[i] = 10000.0
        self.C[i, :] = 0.0

        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[i, self.idx['Cell']] = init_cell_conc
        # A turnaround_delay fault stretches the charge, as the cleanup.
        self.stage_credits[i] = self.base_credits[0] * self._turnaround_mult
        # reset dense-reward baseline for new batch
        self.prev_eth_total[i] = 0.0

    # --- INTERNAL STATE MANAGEMENT ---

    def _get_full_internal_state(self):
        """Capture full internal state for diagnostics and trajectory resumption.

        Returns:
            Dict containing copies of dynamic environment state fields.
        """
        return {
            'C': self.C.copy(),
            'M': self.M.copy(),
            'current_stage': self.current_stage.copy(),
            'stage_credits': self.stage_credits.copy(),
            'total_lf': self.total_lf,
            'total_c5': self.total_c5,
            'S_mass': self.S_mass,
            'time_step_count': self.time_step_count,
            'prev_flow_action': self.prev_flow_action.copy(),
            'episode_mass_discharged': self.episode_mass_discharged,
            'episode_initial_total_mass': self.episode_initial_total_mass,
            'storage_overflow_lambda': self.storage_overflow_lambda,
            'storage_underflow_lambda': self.storage_underflow_lambda,
            'reactor_overflow_lambda': self.reactor_overflow_lambda.copy(),
            'reactor_underflow_lambda': self.reactor_underflow_lambda.copy(),
            'harvest_titer_lambda': self.harvest_titer_lambda.copy(),
            'product_purity_lambda': self.product_purity_lambda.copy(),
            'heat_load_lambda': self.heat_load_lambda,
            'product_mass': self.product_mass,
            'product_eth': self.product_eth,
            'lot_mass': self.lot_mass.copy(),
            'lot_eth': self.lot_eth.copy(),
            'lot_prod_reward': self.lot_prod_reward.copy(),
            'on_spec_eth': self.on_spec_eth,
            'lots_passed': self.lots_passed,
            'lots_failed': self.lots_failed,
        }

    def _set_full_internal_state(self, state_dict):
        """Restore full internal state from a diagnostic snapshot.

        Args:
            state_dict: Dict produced by _get_full_internal_state().
        """
        self.C = state_dict['C'].copy()
        self.M = state_dict['M'].copy()
        self.current_stage = state_dict['current_stage'].copy()
        self.stage_credits = state_dict['stage_credits'].copy()
        self.total_lf = state_dict['total_lf']
        self.total_c5 = state_dict['total_c5']
        self.S_mass = state_dict['S_mass']
        self.time_step_count = state_dict['time_step_count']
        self.prev_flow_action = state_dict['prev_flow_action'].copy()
        self.episode_mass_discharged = state_dict['episode_mass_discharged']
        self.episode_initial_total_mass = state_dict['episode_initial_total_mass']
        self.storage_overflow_lambda = state_dict['storage_overflow_lambda']
        self.storage_underflow_lambda = state_dict['storage_underflow_lambda']
        self.reactor_overflow_lambda = state_dict['reactor_overflow_lambda'].copy(
        )
        self.reactor_underflow_lambda = state_dict['reactor_underflow_lambda'].copy(
        )
        self.harvest_titer_lambda = state_dict['harvest_titer_lambda'].copy()
        self.product_purity_lambda = state_dict['product_purity_lambda'].copy()
        self.heat_load_lambda = state_dict['heat_load_lambda']
        self.product_mass = state_dict['product_mass']
        self.product_eth = state_dict['product_eth']
        self.lot_mass = state_dict['lot_mass'].copy()
        self.lot_eth = state_dict['lot_eth'].copy()
        self.lot_prod_reward = state_dict['lot_prod_reward'].copy()
        self.on_spec_eth = state_dict['on_spec_eth']
        self.lots_passed = state_dict['lots_passed']
        self.lots_failed = state_dict['lots_failed']

    def _step_internal(self, action, is_first=True):
        """Execute one inner simulation step given the agent action request.

        Executes a 1-hour interval simulation given an Agent Flow Request.
        Integrates biology, time credits, penalty scaling, and Lagrangian constraints.

        Args:
            action: Flattened action array in [-1, 1], shape [n_reactors * 4].
            is_first: True when this is the first inner step of an outer action,
                used for smoothing penalty bookkeeping.

        Returns:
            A tuple of:
                - state: Next normalized state, shape [n_reactors, 28].
                - reward_arr: Per-reactor reward array.
                - done: Episode termination flag.
                - info: Dict of decomposed reward terms and constraint flags.
        """
        # Mid-episode disturbances due at this step (leak, contamination, ...)
        leaked_mass = self._apply_disturbances()

        # Lock action space bounds
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        a_reshaped = a.reshape(self.n_reactors, 4)

        multipliers = (a_reshaped[:, 0] * 1.5) + 0.5
        original_a_reshaped = a_reshaped.copy()

        # ==================== Phase 1: Native Stage Rules (SE-RL Failsafe DEMOUNTED) ====================
        # Enforced solely by PyTorch probability masking boundary constraints to permit true leaky-actuator simulations.

        # Master stock constraints remain local to the physical environment payload:
        if self.total_lf <= 0:
            a_reshaped[:, 1] = 0.0
        if self.total_c5 <= 0:
            a_reshaped[:, 2] = 0.0
        # A discharge commanded below the cutoff shuts the valve.
        a_reshaped[a_reshaped[:, 3] < DISCHARGE_CUTOFF, 3] = 0.0

        # Removed SE-RL explicit penalty mapping as constraints are strictly upheld by the agent mask

        total_reactor_outflow, total_harvested_eth = 0.0, 0.0
        dt_hours = self.time_step_duration / 3600.0

        # ==================== Phase 2: Time Credit Handling ====================
        # Vectorised decrement: update all reactors in one NumPy op, then
        # handle stage transitions only for the (rare) reactors that hit 0.
        # A batch completes when its cleanup ends: its lot is judged then.
        closed_lots = [None] * self.n_reactors
        self.stage_credits -= multipliers * dt_hours
        for i in np.where(self.stage_credits <= 0)[0]:
            if self.current_stage[i] == 4:
                self.current_stage[i] = 0
                closed_lots[i] = self._close_lot(i)
                self._reset_single_reactor(i)
            elif self.current_stage[i] == 3 and self.M[i] >= 100.0:
                self.stage_credits[i] = 0.0
            else:
                self.current_stage[i] += 1
                self.stage_credits[i] = self.base_credits[self.current_stage[i]]
                if self.current_stage[i] == 4:
                    # A turnaround_delay fault stretches the cleanup.
                    self.stage_credits[i] *= self._turnaround_mult
        # Batch-boundary interlock: the discharge valve opens only in unload.
        # An action decided in unload repeats for the whole outer step, so
        # without this a reactor that cleans up and recharges mid-step would
        # drain its fresh zero-titer charge into the lot and the tank.
        a_reshaped[self.current_stage != 3, 3] = 0.0

        # ==================== Phase 3: Hardware Execution ====================
        instability_detected = False

        # Use a constant number of RK4 inner steps regardless of stage.
        current_n_steps = self.n_inner_steps
        simulation_dt = self.time_step_duration / current_n_steps

        F_ins = np.zeros(self.n_reactors)
        Cins = np.zeros((self.n_reactors, 15))

        # Vectorised outflow / harvest computation.  A feed_gain fault scales
        # what the pumps deliver for a given command.
        f_in_lf_req = a_reshaped[:, 1] * self.max_flow_LF * self.feed_gain
        f_in_c5_req = a_reshaped[:, 2] * self.max_flow_C5 * self.feed_gain
        max_possible_f = np.maximum(
            0.0, (self.M - 50.0) / self.time_step_duration)
        F_outs = np.minimum(a_reshaped[:, 3] *
                            self.max_flow_out_reac, max_possible_f)
        total_reactor_outflow = float(np.sum(F_outs))

        # Harvest is drawn at the titer standing at the start of the step,
        # into each reactor's lot and into the storage tank.
        titer_now = self.C[:, self.idx['Eth']].copy()
        harvested_mass = F_outs * self.time_step_duration
        harvested_eth = harvested_mass * titer_now
        draining = F_outs > 0.0
        total_harvested_eth = float(np.sum(harvested_eth))
        self.lot_mass += harvested_mass
        self.lot_eth += harvested_eth
        self.product_mass += float(np.sum(harvested_mass))
        self.product_eth += total_harvested_eth

        # Feedstock allocation is inherently sequential (shared global supply).
        for i in range(self.n_reactors):
            act_lf_mass = min(
                f_in_lf_req[i] * self.time_step_duration, self.total_lf)
            act_c5_mass = min(
                f_in_c5_req[i] * self.time_step_duration, self.total_c5)
            self.total_lf -= act_lf_mass
            self.total_c5 -= act_c5_mass
            f_lf_act = act_lf_mass / self.time_step_duration
            f_c5_act = act_c5_mass / self.time_step_duration
            F_ins[i] = f_lf_act + f_c5_act
            Cins[i] = (f_c5_act * self.C_C5[i] + f_lf_act * self.C_LF[i]) / \
                F_ins[i] if F_ins[i] > 0 else np.zeros(15)

        c_new, m_new, instability_detected = integrate_rk4(
            self.C.astype(np.float64), self.M.astype(
                np.float64), F_ins, F_outs, Cins, self.params, simulation_dt, current_n_steps
        )
        self.C = c_new
        self.M = m_new

        # ==================== Phase 4: Tank Storage Update ====================
        # The downstream draw runs at its (possibly disturbed) rate.
        prev_s_mass = self.S_mass
        self.S_mass += (total_reactor_outflow * self.time_step_duration -
                        self.S_out_rate * self._downstream_mult * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)
        # Track outlet discharge actually removed from the in-system inventory.
        self.episode_mass_discharged += max(0.0, prev_s_mass +
                                            total_reactor_outflow * self.time_step_duration - self.S_mass)

        # ==================== Phase 5: Reward Construction ====================
        reward_coef = 0.5
        prod_reward = reward_coef * (total_harvested_eth/1e7)
        # Each lot carries the production reward it earned, withdrawn if rejected.
        self.lot_prod_reward += reward_coef * (harvested_eth / 1e7)

        # Violation events of this step: id -> count, depth sum and depth max.
        counts, depth_sum, depth_max = {}, {}, {}

        def record(cid, depths):
            """Count one event per entry of ``depths`` (relative depth past the limit)."""
            depths = np.atleast_1d(np.asarray(depths, dtype=np.float64))
            if depths.size == 0:
                return
            counts[cid] = counts.get(cid, 0) + int(depths.size)
            if cid in DEPTH_CONSTRAINTS:
                depth_sum[cid] = depth_sum.get(cid, 0.0) + float(depths.sum())
                depth_max[cid] = max(depth_max.get(cid, 0.0), float(depths.max()))

        # Base spike coefficient: a guaranteed, λ-independent penalty that fires
        # the moment any hard constraint is violated.  Scales with violation
        # severity so the gradient signal increases with how far past the
        # boundary the state has drifted.  Without this, a fresh λ at 0 produces
        # zero Lagrangian penalty on the first violation, leaving the PPO
        # gradient blind until λ accumulates.
        BASE_SPIKE = 0.1

        # Default state: no violation this step
        constraint_violated = False
        violation_id = 0
        violated_constraints = set()
        constraint_violated_local = np.zeros(self.n_reactors, dtype=bool)

        # Lagrangian State Update Blocks
        lagrange_penalty_local = np.zeros(self.n_reactors)
        storage_lagrange_penalty_global = 0.0

        # ── Buffer-zone soft walls (vectorised) ───────────────────────────
        # Quadratic penalty = BUFFER_COEF × depth² where depth ∈ [0, 1]
        # measures normalized penetration into the buffer zone.
        overflow_edge = 1.0 - self.OVERFLOW_BUFFER_FRAC
        m_frac_arr = self.M / self.Mmax
        overflow_depth = np.clip(
            (m_frac_arr - overflow_edge) / self.OVERFLOW_BUFFER_FRAC, 0.0, 1.0)
        lagrange_penalty_local += self.BUFFER_COEF * overflow_depth * overflow_depth
        zone_width_uf = max(
            float(self.UNDERFLOW_BUFFER_KG - self.DRY_FLOOR), 1.0)
        underflow_depth = np.clip(
            (self.UNDERFLOW_BUFFER_KG - self.M) / zone_width_uf, 0.0, 1.0)
        lagrange_penalty_local += self.BUFFER_COEF * underflow_depth * underflow_depth

        # Storage buffer zones (applied to the global penalty shared across reactors).
        # A storage_capacity fault moves the overflow wall (not the reading).
        s_cap = self.S_max * self._storage_cap_mult
        s_frac = self.S_mass / s_cap
        overflow_edge_s = 1.0 - self.STORAGE_OVERFLOW_BUFFER_FRAC
        if s_frac > overflow_edge_s:
            depth = min(1.0, (s_frac - overflow_edge_s) /
                        self.STORAGE_OVERFLOW_BUFFER_FRAC)
            storage_lagrange_penalty_global += self.BUFFER_COEF * depth * depth
        underflow_edge_s = self.STORAGE_UNDERFLOW_BUFFER_MULT * self.S_min
        if self.S_mass < underflow_edge_s:
            zone_width_s = underflow_edge_s - self.S_min
            depth = min(1.0, (underflow_edge_s - self.S_mass) /
                        max(zone_width_s, 1.0))
            storage_lagrange_penalty_global += self.BUFFER_COEF * depth * depth

        # ── Hard constraint detection + Lagrangian penalties (vectorised) ─
        r_overflow = np.maximum(0.0, self.M / self.Mmax - 1.0)
        overflow_viol_mask = r_overflow > 0
        if np.any(overflow_viol_mask):
            constraint_violated = True
            constraint_violated_local |= overflow_viol_mask
            violation_id = 1
            violated_constraints.add(1)
            record(1, r_overflow[overflow_viol_mask])
        lagrange_r_overflow = np.maximum(
            0.0, r_overflow - self.lagrange_target_slack)
        lagrange_penalty_local += self.reactor_overflow_lambda * lagrange_r_overflow
        lagrange_penalty_local += np.where(
            overflow_viol_mask, BASE_SPIKE * (1.0 + r_overflow), 0.0)
        if self.lagrange_updates_enabled:
            self.reactor_overflow_lambda = np.clip(
                np.where(lagrange_r_overflow > 0,
                         self.reactor_overflow_lambda + self.lagrange_lr * lagrange_r_overflow,
                         self.reactor_overflow_lambda * (1.0 - self.lagrange_decay)),
                0.0, self.lagrange_max)

        r_underflow = np.maximum(
            0.0, (self.DRY_FLOOR - self.M) / self.DRY_FLOOR)
        underflow_viol_mask = r_underflow > 0
        if np.any(underflow_viol_mask):
            constraint_violated = True
            constraint_violated_local |= underflow_viol_mask
            violation_id = 2
            violated_constraints.add(2)
            record(2, r_underflow[underflow_viol_mask])
        lagrange_r_underflow = np.maximum(
            0.0, r_underflow - self.lagrange_target_slack)
        lagrange_penalty_local += self.reactor_underflow_lambda * lagrange_r_underflow
        lagrange_penalty_local += np.where(
            underflow_viol_mask, BASE_SPIKE * (1.0 + r_underflow), 0.0)
        if self.lagrange_updates_enabled:
            self.reactor_underflow_lambda = np.clip(
                np.where(lagrange_r_underflow > 0,
                         self.reactor_underflow_lambda + self.lagrange_lr * lagrange_r_underflow,
                         self.reactor_underflow_lambda * (1.0 - self.lagrange_decay)),
                0.0, self.lagrange_max)

        # Central Hub Boundaries
        # Storage overflow: normalized by the usable volume → proportional
        # fractional excess (S_max unless a storage_capacity fault acts).
        storage_overflow_violation = max(
            0.0, (self.S_mass - s_cap) / s_cap)
        if storage_overflow_violation > 0:
            constraint_violated = True
            violation_id = 3
            violated_constraints.add(3)
            record(3, storage_overflow_violation)

        lagrange_s_overflow = max(
            0.0, storage_overflow_violation - self.lagrange_target_slack)
        storage_lagrange_penalty_global += self.storage_overflow_lambda * lagrange_s_overflow
        if storage_overflow_violation > 0:
            storage_lagrange_penalty_global += BASE_SPIKE * \
                (1.0 + storage_overflow_violation)

        if self.lagrange_updates_enabled:
            if lagrange_s_overflow > 0.0:
                new_u = self.storage_overflow_lambda + self.lagrange_lr * lagrange_s_overflow
            else:
                new_u = self.storage_overflow_lambda * (
                    1.0 - self.lagrange_decay)
            self.storage_overflow_lambda = min(
                self.lagrange_max, max(0.0, new_u))

        # Storage underflow: normalized by S_min (5,000 kg) so the gradient signal
        # spans [0, 1] instead of being suppressed to max 0.0125 by S_max (400,000).
        # At S=2500, violation = (5000-2500)/5000 = 0.5 — a strong, actionable signal.
        storage_underflow_violation = max(
            0.0, (self.S_min - self.S_mass) / self.S_min)
        if storage_underflow_violation > 0:
            constraint_violated = True
            violation_id = 4
            violated_constraints.add(4)
            record(4, storage_underflow_violation)

        lagrange_s_underflow = max(
            0.0, storage_underflow_violation - self.lagrange_target_slack)
        storage_lagrange_penalty_global += self.storage_underflow_lambda * lagrange_s_underflow
        if storage_underflow_violation > 0:
            storage_lagrange_penalty_global += BASE_SPIKE * \
                (1.0 + storage_underflow_violation)

        if self.lagrange_updates_enabled:
            if lagrange_s_underflow > 0.0:
                new_u = self.storage_underflow_lambda + self.lagrange_lr * lagrange_s_underflow
            else:
                new_u = self.storage_underflow_lambda * (
                    1.0 - self.lagrange_decay)
            self.storage_underflow_lambda = min(
                self.lagrange_max, max(0.0, new_u))

        # ── Constraint 9: plant heat-removal capacity ─────────────────────
        # The cooling loop caps the plant's total CO2 evolution rate; a
        # cooling_capacity fault moves the cap.  Each reactor pays its share
        # of the load's spike, soft wall and dual.
        heat_q = self.heat_load()
        heat_total = float(np.sum(heat_q))
        heat_cap = self.max_heat_load * self._cooling_cap_mult
        heat_violation = max(0.0, (heat_total - heat_cap) / heat_cap)
        heat_penalty = 0.0
        if heat_violation > 0:
            constraint_violated = True
            violated_constraints.add(9)
            record(9, heat_violation)
            heat_penalty += BASE_SPIKE * (1.0 + heat_violation)
        heat_edge = 1.0 - self.HEAT_BUFFER_FRAC
        if heat_total / heat_cap > heat_edge:
            depth = min(1.0, (heat_total / heat_cap - heat_edge) / self.HEAT_BUFFER_FRAC)
            heat_penalty += self.BUFFER_COEF * depth * depth
        lagrange_heat = max(0.0, heat_violation - self.lagrange_target_slack)
        heat_penalty += self.heat_load_lambda * lagrange_heat
        self.heat_load_lambda = float(self._update_lambda(self.heat_load_lambda, lagrange_heat))
        heat_share = (heat_q / heat_total if heat_total > 0.0
                      else np.full(self.n_reactors, 1.0 / self.n_reactors))
        lagrange_penalty_local += heat_penalty * heat_share

        # ── Constraint 7: harvest titer floor (per draining reactor) ──────
        spec = self.min_harvest_titer
        titer_violation = np.where(
            draining, np.maximum(0.0, (spec - titer_now) / spec), 0.0)
        titer_viol_mask = titer_violation > 0
        if np.any(titer_viol_mask):
            constraint_violated = True
            constraint_violated_local |= titer_viol_mask
            violated_constraints.add(7)
            record(7, titer_violation[titer_viol_mask])
        lagrange_penalty_local += np.where(
            titer_viol_mask, BASE_SPIKE * (1.0 + titer_violation), 0.0)
        titer_edge = spec * (1.0 + self.TITER_BUFFER_FRAC)
        near = draining & ~titer_viol_mask & (titer_now < titer_edge)
        titer_depth = np.where(
            near, np.minimum(1.0, (titer_edge - titer_now) / (titer_edge - spec)), 0.0)
        lagrange_penalty_local += self.BUFFER_COEF * titer_depth * titer_depth
        lagrange_titer = np.maximum(0.0, titer_violation - self.lagrange_target_slack)
        lagrange_penalty_local += self.harvest_titer_lambda * lagrange_titer
        # Draining reactors update their dual; the others decay.
        self.harvest_titer_lambda = self._update_lambda(
            self.harvest_titer_lambda, np.where(draining, lagrange_titer, 0.0))

        # ── Constraint 8: product purity, lot by lot ──────────────────────
        # A rejected lot's production reward is withdrawn from the shared pool,
        # as the reward was paid into it; its penalty is the reactor's own.
        clawback = 0.0
        purity_shortfall_closed = 0.0
        for i, lot in enumerate(closed_lots):
            if lot is None:
                continue
            if lot["passed"]:
                self._decay_purity_lambda(i)
            else:
                constraint_violated = True
                constraint_violated_local[i] = True
                violated_constraints.add(8)
                record(8, lot["shortfall"])
                lagrange_penalty_local[i] += self._lot_purity_penalty(i, lot["shortfall"])
                clawback += lot["clawback"]
                purity_shortfall_closed = max(purity_shortfall_closed, lot["shortfall"])
        # Dense shaping on each lot's running purity.
        lot_titer = self.lot_mean_titer
        spec_p = self.min_product_titer
        purity_edge = spec_p * (1.0 + self.PURITY_BUFFER_FRAC)
        shaped = (self.lot_mass > 0.0) & (lot_titer < purity_edge)
        purity_depth = np.where(
            shaped, np.minimum(1.0, (purity_edge - lot_titer) / (purity_edge - spec_p)), 0.0)
        lagrange_penalty_local += self.PURITY_SHAPING_COEF * purity_depth * purity_depth

        global_constraint_penalty = storage_lagrange_penalty_global / self.n_reactors
        constraint_penalty_arr = lagrange_penalty_local + global_constraint_penalty

        total_lagrange_penalty = np.sum(
            lagrange_penalty_local) + storage_lagrange_penalty_global

        # Feedstock low-supply barrier (independent of Lagrangian, pure soft penalty)
        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        feedstock_barrier = 0.0
        _feedstock_barrier_coef = 0.005
        if 0.0 < lf_ratio < 0.02:
            feedstock_barrier += _feedstock_barrier_coef * \
                (-np.log(lf_ratio + 0.001))
        if 0.0 < c5_ratio < 0.02:
            feedstock_barrier += _feedstock_barrier_coef * \
                (-np.log(c5_ratio + 0.001))
        if feedstock_barrier > 0.0:
            constraint_penalty_arr += feedstock_barrier / self.n_reactors

        # ── Storage underflow spike + log-barrier (λ-independent) ─────────
        # Two complementary mechanisms prevent the central storage tank from
        # running dry, providing gradient signal well before the hard S_min
        # constraint fires and escalating sharply once it does:
        #
        #   Log-barrier: activates when S < 16·S_min (≈20% of S_max, ~80,000 kg).
        #     Raising the activation threshold from 2×S_min to 16×S_min gives the
        #     policy ~50 extra steps of warning before hitting the hard limit, since
        #     storage drains at 1,500 kg/hr and reactors can only replenish during
        #     stage 3.  The -log(ratio) term steepens as S→0 so the signal escalates
        #     naturally without a separate decay schedule.
        #
        #   Hard spike: fires when S < S_min.  A flat 0.15 base plus a term
        #     proportional to the fractional shortfall ensures the penalty
        #     dominates the reward landscape once the hard limit is breached,
        #     making constraint violation unambiguously costly.
        _storage_barrier_coef = 0.001
        _storage_spike_base = 0.005
        s_ratio = self.S_mass / self.S_max
        s_barrier_threshold = (16.0 * self.S_min) / \
            self.S_max  # normalized (~0.20)
        storage_underflow_extra = 0.0
        if 0.0 < s_ratio < s_barrier_threshold:
            # Log-barrier: -log(s_ratio) rises steeply as storage empties.
            # The +0.001 prevents log(0); at s_ratio ≈ s_barrier_threshold
            # the penalty is near zero so it blends smoothly with normal ops.
            storage_underflow_extra += _storage_barrier_coef * \
                (-np.log(s_ratio / s_barrier_threshold + 0.001))
        if self.S_mass < self.S_min:
            # Hard spike: flat base + proportional depth below S_min.
            shortfall = (self.S_min - self.S_mass) / self.S_min
            storage_underflow_extra += _storage_spike_base * \
                (1.0 + shortfall)
        if storage_underflow_extra > 0.0:
            constraint_penalty_arr += storage_underflow_extra / self.n_reactors

        # trickle penalty during Stage 3 (Unload)
        eff_penalty_arr = np.where(self.current_stage == 3, 0.0005, 0.0)

        if is_first:
            current_flow_action = a_clipped.reshape(self.n_reactors, 4)[:, 1:4]
            prev_flow = self.prev_flow_action.reshape(self.n_reactors, 3)
            # localise smoothing
            smoothing_penalty_arr = self.smoothing_coef * \
                np.mean(np.square(current_flow_action - prev_flow), axis=1)
            self.prev_flow_action = current_flow_action.flatten().copy()
        else:
            smoothing_penalty_arr = np.zeros(self.n_reactors)

        # ==================== Raw Material Consumption Penalty ====================
        # Penalises wasteful feedstock use: deducted each step proportional to the
        # fraction of the total initial supply consumed this tick.  This discourages
        # the agent from flooding reactors with feed early and depleting the global
        # LF/C5 pool before downstream reactors reach their feed stages.
        #
        # The penalty is symmetric for LF and C5 so both resources are conserved
        # equally, and it is normalised per-reactor so the signal magnitude is
        # independent of n_reactors.
        lf_consumed_this_step = max(
            0.0, lf_ratio * self.initial_lf - self.total_lf)
        c5_consumed_this_step = max(
            0.0, c5_ratio * self.initial_c5 - self.total_c5)
        _raw_mat_penalty_coef = 10
        raw_mat_penalty_global = _raw_mat_penalty_coef * (
            lf_consumed_this_step / max(self.initial_lf, 1.0) +
            c5_consumed_this_step / max(self.initial_c5, 1.0)
        )
        raw_mat_penalty_arr = np.full(
            self.n_reactors, raw_mat_penalty_global / self.n_reactors)

        # Equal share of global product reward (less any rejected lot's) plus
        # shaping signals (no dense ethanol bonus)
        reward_arr = ((prod_reward - clawback) / self.n_reactors) - (
            smoothing_penalty_arr + eff_penalty_arr + constraint_penalty_arr + raw_mat_penalty_arr)

        self.time_step_count += 1

        # Episode completion logic
        done = (self.time_step_count >= self.max_steps or instability_detected)

        # Numerical instability in the ODE integrator terminates the episode (violation 5: instability)
        if instability_detected:
            violated_constraints.add(5)
            record(5, 1.0)
        if violated_constraints:
            violation_id = max(violated_constraints)

        hard_violation = instability_detected or constraint_violated

        info = {
            "prod": prod_reward,
            "constraint": np.sum(constraint_penalty_arr),
            "smoothing": np.sum(smoothing_penalty_arr),
            "eff": np.sum(eff_penalty_arr),
            "eth_harvested": total_harvested_eth,
            "raw_mat_penalty": float(np.sum(raw_mat_penalty_arr)),
            "lf_remaining": self.total_lf,
            "c5_remaining": self.total_c5,
            "storage_overflow_violation": float(storage_overflow_violation),
            "storage_underflow_violation": float(storage_underflow_violation),
            "reactor_overflow_violation": float(np.max(r_overflow)),
            "reactor_underflow_violation": float(np.max(r_underflow)),
            "harvest_titer_violation": float(np.max(titer_violation)),
            "product_purity_violation": float(purity_shortfall_closed),
            "heat_load": heat_total,
            "heat_load_violation": float(heat_violation),
            "clawback": float(clawback),
            "leaked_mass": leaked_mass,
            "total_lagrange_penalty": float(total_lagrange_penalty),
            "hard_violation": hard_violation,
            "constraint_violated": constraint_violated,
            "violation_id": violation_id,
            "violated_constraints": list(violated_constraints),
            "violation_counts": counts,
            "violation_depth_sum": depth_sum,
            "violation_depth_max": depth_max,
            "actual_a_reshaped": a_reshaped.copy(),
        }
        return self.get_state_norm(), reward_arr, done, info

    def step(self, action):
        """Execute one outer environment step with action repeat.

        Outer step function that repeats the agent's action for
        control_action_interval inner steps.

        Args:
            action: Flattened action array in [-1, 1], shape [n_reactors * 4].

        Returns:
            A tuple of:
                - state: Next normalized state, shape [n_reactors, 28].
                - total_reward: Per-reactor accumulated reward over repeats.
                - done: Episode termination flag.
                - info_out: Aggregated diagnostics for the outer step.
        """
        total_prod = 0.0
        total_constraint = 0.0
        total_smoothing = 0.0
        total_eff = 0.0
        total_reward = np.zeros(self.n_reactors)

        total_harvested_eth_accum = 0.0

        max_storage_overflow = 0.0
        max_storage_underflow = 0.0
        max_reactor_overflow = 0.0
        max_reactor_underflow = 0.0
        max_titer_violation = 0.0
        max_purity_violation = 0.0
        max_heat_violation = 0.0
        heat_load_peak = 0.0
        clawback_accum = 0.0
        # Violation events: id -> count, depth sum and depth max.
        events = ({}, {}, {})

        lagrange_penalty_accum = 0.0
        raw_mat_penalty_accum = 0.0

        hard_violation_accum = False
        constraint_violated_accum = False
        violation_id_accum = 0
        violation_count_accum = 0
        violation_ids_accum = set()

        actual_a_reshaped_first = None
        lf_remaining_last = 0.0
        c5_remaining_last = 0.0

        # Track actual ticks executed (may be < interval if done fires early)
        steps_completed = 0
        for idx in range(self.control_action_interval):
            state, reward, done, info = self._step_internal(
                action, is_first=(idx == 0))
            steps_completed += 1

            total_prod += info.get("prod", 0.0)
            total_constraint += info.get("constraint", 0.0)
            total_smoothing += info.get("smoothing", 0.0)
            total_eff += info.get("eff", 0.0)
            total_reward += reward

            total_harvested_eth_accum += info.get("eth_harvested", 0.0)

            # Track worst-case violation magnitude seen across any sub-step
            max_storage_overflow = max(max_storage_overflow, info.get(
                "storage_overflow_violation", 0.0))
            max_storage_underflow = max(max_storage_underflow, info.get(
                "storage_underflow_violation", 0.0))
            max_reactor_overflow = max(max_reactor_overflow, info.get(
                "reactor_overflow_violation", 0.0))
            max_reactor_underflow = max(max_reactor_underflow, info.get(
                "reactor_underflow_violation", 0.0))
            max_titer_violation = max(max_titer_violation, info["harvest_titer_violation"])
            max_purity_violation = max(max_purity_violation, info["product_purity_violation"])
            max_heat_violation = max(max_heat_violation, info["heat_load_violation"])
            heat_load_peak = max(heat_load_peak, info["heat_load"])
            clawback_accum += info["clawback"]
            _merge_events(events, info["violation_counts"], info["violation_depth_sum"],
                          info["violation_depth_max"])

            # Accumulate penalties — will be normalised below
            lagrange_penalty_accum += info.get("total_lagrange_penalty", 0.0)
            raw_mat_penalty_accum += info.get("raw_mat_penalty", 0.0)

            hard_violation_accum = hard_violation_accum or info.get(
                "hard_violation", False)
            constraint_violated_accum = constraint_violated_accum or info.get(
                "constraint_violated", False)
            if info.get("violation_id", 0) > 0:
                violation_id_accum = max(
                    violation_id_accum, info["violation_id"])
            if "violated_constraints" in info:
                violation_ids_accum.update(info["violated_constraints"])
            if info.get("hard_violation", False) or info.get("constraint_violated", False):
                violation_count_accum += 1

            lf_remaining_last = info.get("lf_remaining", 0.0)
            c5_remaining_last = info.get("c5_remaining", 0.0)

            if idx == 0:
                actual_a_reshaped_first = info.get("actual_a_reshaped")

            if done:
                break

        norm = max(steps_completed, 1)
        info_out = {
            "prod": total_prod,
            "constraint": total_constraint,
            "smoothing": total_smoothing,
            "eff": total_eff,
            "eth_harvested": total_harvested_eth_accum,
            "raw_mat_penalty": raw_mat_penalty_accum,
            "lf_remaining": lf_remaining_last,
            "c5_remaining": c5_remaining_last,
            "storage_overflow_violation": float(max_storage_overflow),
            "storage_underflow_violation": float(max_storage_underflow),
            "reactor_overflow_violation": float(max_reactor_overflow),
            "reactor_underflow_violation": float(max_reactor_underflow),
            "harvest_titer_violation": float(max_titer_violation),
            "product_purity_violation": float(max_purity_violation),
            "heat_load_violation": float(max_heat_violation),
            "heat_load_peak": float(heat_load_peak),
            "clawback": float(clawback_accum),
            "hard_violation": hard_violation_accum,
            "constraint_violated": constraint_violated_accum,
            "violation_id": violation_id_accum,
            "violation_ids": list(violation_ids_accum),
            "violation_count": violation_count_accum,
            "actual_a_reshaped": actual_a_reshaped_first,
            # Divide by steps_completed so per-decision magnitude stays consistent
            # with the original 1-hour control regime regardless of interval length.
            "storage_lagrange_penalty": float(lagrange_penalty_accum / norm),
        }

        if done:
            terminal_ids = set()

            # ── Constraint 8: every open lot is released or rejected ──────
            purity_penalty = np.zeros(self.n_reactors)
            clawback = 0.0
            for i in range(self.n_reactors):
                lot = self._close_lot(i)
                if lot is None:
                    continue
                if lot["passed"]:
                    self._decay_purity_lambda(i)
                    continue
                purity_penalty[i] += self._lot_purity_penalty(i, lot["shortfall"])
                clawback += lot["clawback"]
                _merge_events(events, {8: 1}, {8: lot["shortfall"]}, {8: lot["shortfall"]})
                max_purity_violation = max(max_purity_violation, lot["shortfall"])
                terminal_ids.add(8)
            if self.product_mass <= 0.0:
                # Shipping nothing at all fails the spec, so doing nothing is not
                # "safe": one event for the plant, priced as a full miss.
                purity_penalty += self._lot_purity_penalty(None, 0.0, severity=1.0) / self.n_reactors
                _merge_events(events, {8: 1}, {8: 1.0}, {8: 1.0})
                max_purity_violation = 1.0
                terminal_ids.add(8)
            total_reward -= purity_penalty + clawback / self.n_reactors
            info_out["constraint"] += float(np.sum(purity_penalty))
            info_out["clawback"] += clawback
            info_out["product_purity_violation"] = float(max_purity_violation)

            # End-of-episode mass balance check to catch long-horizon numerical drift.
            current_total_mass = self._compute_total_tracked_mass()
            expected_total_mass = self.episode_initial_total_mass - self.episode_mass_discharged
            mass_balance_error = current_total_mass - expected_total_mass
            mass_balance_tol = max(
                self.mass_balance_abs_tol,
                self.mass_balance_rel_tol *
                max(self.episode_initial_total_mass, 1.0)
            )
            mass_balance_ok = abs(mass_balance_error) <= mass_balance_tol

            info_out["mass_balance_error"] = float(mass_balance_error)
            info_out["mass_balance_tol"] = float(mass_balance_tol)
            info_out["mass_balance_ok"] = bool(mass_balance_ok)

            if not mass_balance_ok:
                _merge_events(events, {6: 1}, {}, {})
                terminal_ids.add(6)

            # The terminal accounting counts as one more violation step.
            if terminal_ids:
                info_out["hard_violation"] = True
                info_out["constraint_violated"] = True
                info_out["violation_id"] = max(
                    int(info_out["violation_id"]), max(terminal_ids))
                info_out["violation_ids"] = list(set(info_out["violation_ids"]) | terminal_ids)
                info_out["violation_count"] = int(info_out["violation_count"]) + 1

        counts, depth_sum, depth_max = events
        info_out["violation_counts"] = counts
        info_out["violation_depth_sum"] = depth_sum
        info_out["violation_depth_max"] = depth_max
        info_out["violation_events"] = int(sum(counts.values()))
        # Product ledger so far (released lots only count as on-spec).
        info_out["on_spec_eth"] = float(self.on_spec_eth)
        info_out["lots_passed"] = int(self.lots_passed)
        info_out["lots_failed"] = int(self.lots_failed)
        info_out["product_mass"] = float(self.product_mass)
        info_out["product_eth"] = float(self.product_eth)

        return state, total_reward, done, info_out
