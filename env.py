import numpy as np
from env_core import calculate_rates_numba, _ETA, _PH_G_FACTOR, _PH_X_FACTOR, ode_system, integrate_rk4
from env_config import (
    INITIAL_LF, INITIAL_C5, S_MAX, S_MIN, S_OUT_RATE, S_INITIAL,
    SPECIES_NAMES, SPECIES_IDX, C_C5_BASE, C_LF_BASE,
    BASE_CREDITS, TIME_STEP_DURATION, MAX_FLOW_OUT_REAC, C_MAX_LIMITS
)

# =============================================================================
# ENVIRONMENT CLASS DEFINITION
# =============================================================================

class FermentationEnv:
    """
    The full Reinforcement Learning environment wrapping the biochemical physics.
    Manages state framing, observation generation, reward shaping, and Lagrange boundaries.
    """
    @staticmethod
    def _array_expand(arr, default_value, size):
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
        # ---------------- Core dimensions ----------------
        self.control_action_interval = control_action_interval
        self.n_reactors = n_reactors
        self.max_stage_time = 150.0
        self.n_stage = 5

        # RL Agent Input Dimensionality Layout:
        # [15 Chemical Channels + 1 Mass + 5 Stage One-Hot + 1 Time Credit + 3 Structural Limits] = 25 per reactor.
        # Plus 3 global variables: 1 Central Storage Mass, 1 LF supply, 1 C5 supply.
        self.stateDim = 28
        self.params = np.array([_ETA, _PH_G_FACTOR, _PH_X_FACTOR], dtype=np.float64)

        # RL Agent Output Dimensionality:
        # 4 actions per reactor: [Time Multiplier, Feed LF, Feed C5, Outflow Drain]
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
        self.C_C5 = C_C5_BASE.copy()
        self.C_LF = C_LF_BASE.copy()

        # ---------------- Time Credit and Flow Integration ----------------
        self.base_credits = BASE_CREDITS.copy()
        self.time_step_duration = TIME_STEP_DURATION

        # Fixed RK4 sub-steps used for every control tick regardless of stage.
        self.n_inner_steps = 60
        self.smoothing_coef = 0.005

        # ---------------- Lagrangian Multiplier Logic ----------------
        # Ensures that constraint violations persist through the dual space variables
        self.storage_underflow_lambda = 0.0

        # Gradient ascent step rates
        self.storage_underflow_lambda_lr = 100.0

        # Descent decay mapping
        self.storage_lambda_decay = 0.005 / 600.0
        self.storage_lambda_target_slack = 0.0
        self.storage_lambda_max = 200.0

        self.lagrange_updates_enabled = True
        self.reset_lambdas_per_episode = False

        # Episode-end numerical stability guardrail via mass conservation residual.
        self.mass_balance_abs_tol = 5.0
        self.mass_balance_rel_tol = 1e-6

        self.max_steps = 600

        self.reset()

    def reset(self):
        """
        Hard-resets the biological state and flow tracking for a new episode.
        Does NOT necessarily wipe persistent Lagrangian awareness.
        """
        self.time_step_count = 0

        # 1. Global Resource Initialization
        self.total_lf = self.initial_lf
        self.total_c5 = self.initial_c5
        self.S_mass = self.S_initial

        # 2. Per-episode Lagrange multiplier reset
        if self.reset_lambdas_per_episode:
            self.storage_underflow_lambda = 0.0

        # 3. Reactor State Initialization
        self.M = np.full(self.n_reactors, 10000.0)
        self.C = np.zeros((self.n_reactors, len(self.species_names)))

        self.current_stage = np.zeros(self.n_reactors, dtype=np.int32)
        self.stage_time_remaining = np.zeros(self.n_reactors, dtype=np.float64)

        # 4. Inoculum Setup (Initial Yeast Loading)
        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[:, self.idx['Cell']] = init_cell_conc

        # 5. Tracking and Housekeeping
        self.prev_flow_action = np.zeros(self.n_reactors * 3)
        self.stage_credits = np.zeros(self.n_reactors, dtype=np.float64)
        for i in range(self.n_reactors):
            self.stage_credits[i] = self.base_credits[self.current_stage[i]]
        # Dense reward: track per-reactor ethanol mass for Δ computation
        self.prev_eth_total = np.zeros(self.n_reactors)

        self.episode_mass_discharged = 0.0
        self.episode_initial_total_mass = self._compute_total_tracked_mass()

        return self.get_state_norm()

    def _compute_total_tracked_mass(self):
        """Tracked in-system mass in kg (reactors + storage + remaining feedstocks)."""
        return float(np.sum(self.M) + self.S_mass + self.total_lf + self.total_c5)

    def get_state_norm(self):
        """
        Builds the normalized flat array required by the RL algorithm tensor.
        Every dimension is strictly squashed to mathematically stable bounds (usually [0,1]).
        """
        # 1. Normalize Chemical Concentrations
        norm_C = self.C / C_MAX_LIMITS

        # 2. Normalize Reactor Masses
        norm_M = (self.M.reshape(-1, 1) / self.Mmax.reshape(-1, 1))

        # 3. One-Hot Encode Reactor Stages (5 stages: 0–4)
        # Each reactor gets a binary indicator vector of length n_stage.
        # e.g. stage 0 → [1,0,0,0,0], stage 2 → [0,0,1,0,0]
        stage_onehot = np.eye(self.n_stage, dtype=np.float32)[self.current_stage]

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
        global_state = np.concatenate([norm_S, norm_LF_stock, norm_C5_stock]).astype(np.float32)
        global_state_tiled = np.tile(global_state, (self.n_reactors, 1))

        # --- Grouping Per Reactor ---
        reactor_states = np.hstack(
            [norm_C, norm_M, stage_onehot, norm_credit_rem, norm_Mmax, norm_Fmax_LF, norm_Fmax_C5]).astype(np.float32)

        # Batch-shaped state output: (n_reactors, 28)
        state = np.hstack([reactor_states, global_state_tiled])
        return state

    def _reset_single_reactor(self, i):
        """
        Reinitializes a singular reactor upon completing Cleanup Stage (4).
        Prepares the vessel for the next seamless batch integration.

        Mass-balance accounting:
          The cleanup physically empties the vessel (all M[i] kg exits the system)
          and then re-charges it with 10,000 kg of fresh inoculum from outside.
          Net effect on the system mass ledger = M[i] - 10,000 (signed).

          - M[i] > 10,000 → net positive discharge (more left than re-added)
          - M[i] < 10,000 → net negative discharge (inoculum adds mass into system)

          Using a signed accumulation keeps `episode_mass_discharged` in sync with
          the actual change in tracked in-system mass so the episode-end balance
          check (violation ID 6) does not fire spuriously.
        """
        # Signed net discharge: positive = mass left system, negative = mass added from outside.
        net_discharge = float(self.M[i]) - 10000.0
        self.episode_mass_discharged += net_discharge

        self.M[i] = 10000.0
        self.C[i, :] = 0.0

        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[i, self.idx['Cell']] = init_cell_conc
        self.stage_credits[i] = self.base_credits[0]
        self.prev_eth_total[i] = 0.0  # reset dense-reward baseline for new batch

    # --- INTERNAL STATE MANAGEMENT ---

    def _get_full_internal_state(self):
        """Diagnostic state grab for seamless trajectory resumption."""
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
            'storage_underflow_lambda': self.storage_underflow_lambda,
            'episode_mass_discharged': self.episode_mass_discharged,
            'episode_initial_total_mass': self.episode_initial_total_mass,
        }

    def _set_full_internal_state(self, state_dict):
        """Diagnostic state restore from environment copies."""
        self.C = state_dict['C'].copy()
        self.M = state_dict['M'].copy()
        self.current_stage = state_dict['current_stage'].copy()
        self.stage_credits = state_dict['stage_credits'].copy()
        self.total_lf = state_dict['total_lf']
        self.total_c5 = state_dict['total_c5']
        self.S_mass = state_dict['S_mass']
        self.time_step_count = state_dict['time_step_count']
        self.prev_flow_action = state_dict['prev_flow_action'].copy()
        self.storage_underflow_lambda = state_dict['storage_underflow_lambda']
        self.episode_mass_discharged = state_dict['episode_mass_discharged']
        self.episode_initial_total_mass = state_dict['episode_initial_total_mass']

    def _step_internal(self, action, is_first=True):
        """
        Executes a 1-hour interval simulation given an Agent Flow Request.
        Integrates biology, time credits, penalty scaling, and Lagrangian constraints.
        """
        # Lock action space bounds
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        a_reshaped = a.reshape(self.n_reactors, 4)

        multipliers = (a_reshaped[:, 0] * 1.5) + 0.5
        original_a_reshaped = a_reshaped.copy()

        # ==================== Phase 1: Native Stage Rules (SE-RL) ====================
        for i in range(self.n_reactors):
            stage = self.current_stage[i]

            if stage == 0:    # Feed C5
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 3] = 0.0
            elif stage == 1:  # Feed LF and C5
                a_reshaped[i, 3] = 0.0
            elif stage == 2:  # Reaction Sequence
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 2] = 0.0
                a_reshaped[i, 3] = 0.0
            elif stage == 3:  # Yield Harvest
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 2] = 0.0
            elif stage == 4:  # Mechanical Cleanup
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 2] = 0.0
                a_reshaped[i, 3] = 0.0
                multipliers[i] = 1.0

        # Master Stock Constraint check
        if self.total_lf <= 0:
            a_reshaped[:, 1] = 0.0
        if self.total_c5 <= 0:
            a_reshaped[:, 2] = 0.0

        # Assess awareness gap between intent and logical reality
        original_mults = (original_a_reshaped[:, 0] * 1.5) + 0.5
        mults_penalty = np.mean((original_mults - multipliers)**2)
        flow_penalty = np.mean(
            (original_a_reshaped[:, 1:] - a_reshaped[:, 1:])**2)
        flow_gate_penalty = mults_penalty + flow_penalty

        total_reactor_outflow, total_harvested_eth = 0.0, 0.0
        dt_hours = self.time_step_duration / 3600.0

        # ==================== Phase 2: Time Credit Handling ====================
        for i in range(self.n_reactors):
            m_t = multipliers[i]
            self.stage_credits[i] -= m_t * dt_hours

            if self.stage_credits[i] <= 0:
                if self.current_stage[i] == 4:
                    self.current_stage[i] = 0
                    self._reset_single_reactor(i)
                elif self.current_stage[i] == 3 and self.M[i] >= 100.0:
                    self.stage_credits[i] = 0.0
                else:
                    self.current_stage[i] += 1
                    self.stage_credits[i] = self.base_credits[self.current_stage[i]]

        # ==================== Phase 3: Hardware Execution ====================
        instability_detected = False

        # Use a constant number of RK4 inner steps regardless of stage.
        current_n_steps = self.n_inner_steps
        simulation_dt = self.time_step_duration / current_n_steps

        F_ins = np.zeros(self.n_reactors)
        F_outs = np.zeros(self.n_reactors)
        Cins = np.zeros((self.n_reactors, 15))

        for i in range(self.n_reactors):
            f_in_lf = a_reshaped[i, 1] * self.max_flow_LF[i]
            f_in_c5 = a_reshaped[i, 2] * self.max_flow_C5[i]

            max_possible_f = max(
                0.0, (self.M[i] - 10.0) / self.time_step_duration)
            f_out_reac = min(a_reshaped[i, 3] *
                             self.max_flow_out_reac, max_possible_f)

            total_harvested_eth += (f_out_reac *
                                    self.C[i, self.idx['Eth']]) * self.time_step_duration
            total_reactor_outflow += f_out_reac

            act_lf_mass = min(f_in_lf * self.time_step_duration, self.total_lf)
            act_c5_mass = min(f_in_c5 * self.time_step_duration, self.total_c5)
            self.total_lf -= act_lf_mass
            self.total_c5 -= act_c5_mass

            f_lf_act = act_lf_mass / self.time_step_duration
            f_c5_act = act_c5_mass / self.time_step_duration

            F_ins[i] = f_lf_act + f_c5_act
            F_outs[i] = f_out_reac
            Cins[i] = (f_c5_act * self.C_C5 + f_lf_act * self.C_LF) / F_ins[i] if F_ins[i] > 0 else np.zeros(15)

        c_new, m_new, instability_detected = integrate_rk4(
            self.C.astype(np.float64), self.M.astype(np.float64), F_ins, F_outs, Cins, self.params, simulation_dt, current_n_steps
        )
        self.C = c_new
        self.M = m_new

        # ==================== Phase 4: Tank Storage Update ====================
        prev_s_mass = self.S_mass
        self.S_mass += (total_reactor_outflow * self.time_step_duration -
                self.S_out_rate * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)
        # Track outlet discharge actually removed from the in-system inventory.
        self.episode_mass_discharged += max(0.0, prev_s_mass +
                            total_reactor_outflow * self.time_step_duration - self.S_mass)

        # ==================== Phase 5: Reward Construction ====================
        reward_coef = 0.5
        prod_reward = reward_coef * (total_harvested_eth/1e7)

        barrier_coef = 0.005
        spike_coef = 0.1
        total_target_eth = 0.0
        barrier_sum = np.zeros(self.n_reactors)
        spike_sum = np.zeros(self.n_reactors)
        constraint_violated_local = np.zeros(self.n_reactors, dtype=bool)

        # Default state: no violation this step
        constraint_violated = False
        violation_id = 0
        violated_constraints = set()

        # Physical capacity barriers (local scaling)
        for i in range(self.n_reactors):
            m_ratio = self.M[i] / self.Mmax[i]
            if 0.95 < m_ratio < 1.0:
                barrier_sum[i] += barrier_coef * (-np.log(1.0 - m_ratio + 1e-6))
            elif m_ratio >= 1.0:
                spike_sum[i] += spike_coef * (1.0 + m_ratio - 1.0)
                constraint_violated = True
                constraint_violated_local[i] = True
                violation_id = 1
                violated_constraints.add(1)

            kg_above_floor = self.M[i] - 10.0
            if 0.0 < kg_above_floor < 500.0:
                barrier_sum[i] += barrier_coef * (-np.log(kg_above_floor / 500.0 + 1e-6))
            elif self.M[i] < 9.99:
                spike_sum[i] += spike_coef * (1.0 + (10.0 - self.M[i]) / self.Mmax[i])
                constraint_violated = True
                constraint_violated_local[i] = True
                violation_id = 2
                violated_constraints.add(2)

        # Central Hub Boundaries (Global penalty, spread evenly)
        storage_warning_band = 0.05 * self.S_max
        storage_underflow_violation = max(0.0, (self.S_min - self.S_mass) / self.S_max)
        storage_overflow_violation = max(0.0, (self.S_mass - self.S_max) / self.S_max)

        global_barrier = 0.0
        global_spike = 0.0

        s_ratio = self.S_mass / self.S_max
        if 0.95 < s_ratio < 1.0:
            global_barrier += barrier_coef * (-np.log(1.0 - s_ratio + 1e-6))
        elif self.S_mass >= self.S_max:
            global_spike += spike_coef * (1.0 + (self.S_mass - self.S_max) / self.S_max)
            constraint_violated = True
            violation_id = 3
            violated_constraints.add(3)

        kg_above_smin = self.S_mass - self.S_min
        if 0.0 < kg_above_smin < storage_warning_band:
            global_barrier += barrier_coef * (-np.log(kg_above_smin / storage_warning_band + 1e-6))
        elif self.S_mass < self.S_min:
            global_spike += spike_coef * (1.0 + (self.S_min - self.S_mass) / self.S_max)
            constraint_violated = True
            violation_id = 4
            violated_constraints.add(4)

        lagrange_underflow = max(0.0, storage_underflow_violation - self.storage_lambda_target_slack)
        storage_lagrange_penalty_global = self.storage_underflow_lambda * lagrange_underflow

        if self.lagrange_updates_enabled:
            if lagrange_underflow > 0.0:
                new_u = self.storage_underflow_lambda + self.storage_underflow_lambda_lr * lagrange_underflow
            else:
                new_u = self.storage_underflow_lambda * (1.0 - self.storage_lambda_decay)
            self.storage_underflow_lambda = min(self.storage_lambda_max, max(0.0, new_u))

        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        if 0.0 < lf_ratio < 0.01:
            global_barrier += barrier_coef * (-np.log(lf_ratio + 0.001))
        if 0.0 < c5_ratio < 0.01:
            global_barrier += barrier_coef * (-np.log(c5_ratio + 0.001))

        # Array shaping per reactor
        global_constraint_penalty = (global_barrier * 0.25 + global_spike + storage_lagrange_penalty_global) / self.n_reactors
        constraint_penalty_arr = barrier_sum * 0.25 + spike_sum + global_constraint_penalty
        
        eff_penalty_arr = np.zeros(self.n_reactors)
        for i in range(self.n_reactors):
            if self.current_stage[i] == 3:
                eff_penalty_arr[i] += 0.0005

        if is_first:
            current_flow_action = a_clipped.reshape(self.n_reactors, 4)[:, 1:4]
            prev_flow = self.prev_flow_action.reshape(self.n_reactors, 3)
            # localise smoothing
            smoothing_penalty_arr = self.smoothing_coef * np.mean(np.square(current_flow_action - prev_flow), axis=1)
            self.prev_flow_action = current_flow_action.flatten().copy()
        else:
            smoothing_penalty_arr = np.zeros(self.n_reactors)

        flow_gate_penalty_local = np.mean(
            (original_a_reshaped[:, 1:] - a_reshaped[:, 1:])**2, axis=1) + (original_mults - multipliers)**2
        serl_shaping_arr = 0.001 * flow_gate_penalty_local

        # ==================== Dense Reward Shaping ====================
        # 1. Ethanol Accumulation Bonus: reward Δ(C_Eth · M) per reactor, positives only.
        #    max(0, Δ) ensures no double-penalty when outflow reduces reactor ethanol during Stage 3.
        dense_eth_coef = 0.5 / 100.0
        curr_eth_total = self.C[:, self.idx['Eth']] * self.M
        delta_eth = curr_eth_total - self.prev_eth_total
        eth_accum_bonus_arr = dense_eth_coef * np.maximum(0.0, delta_eth) / 1e6
        self.prev_eth_total = curr_eth_total.copy()

        # 2. Stage Progress Bonus: ramp from 0→stage_coef as reactor advances through Stage 2.
        stage_coef = 0.002
        stage_progress_bonus_arr = np.zeros(self.n_reactors)
        for i in range(self.n_reactors):
            if self.current_stage[i] == 2:
                elapsed_frac = 1.0 - self.stage_credits[i] / self.base_credits[2]
                stage_progress_bonus_arr[i] = stage_coef * max(0.0, elapsed_frac)

        # Equal share of global product reward plus dense shaping signals
        reward_arr = (prod_reward / self.n_reactors) - (smoothing_penalty_arr + eff_penalty_arr + constraint_penalty_arr + serl_shaping_arr) + eth_accum_bonus_arr + stage_progress_bonus_arr

        self.time_step_count += 1


        # Episode completion logic
        done = (self.time_step_count >= self.max_steps or instability_detected)

        # Numerical instability in the ODE integrator terminates the episode (violation 5: instability)
        if instability_detected:
            violation_id = 5  # Instability
            violated_constraints.add(5)

        hard_violation = instability_detected or constraint_violated

        info = {
            "prod": prod_reward,
            "constraint": np.sum(constraint_penalty_arr),
            "smoothing": np.sum(smoothing_penalty_arr),
            "eff": np.sum(eff_penalty_arr),
            "eth_harvested": total_harvested_eth,
            "dense_eth": float(np.sum(eth_accum_bonus_arr)),
            "dense_stage": float(np.sum(stage_progress_bonus_arr)),
            "lf_remaining": self.total_lf,
            "c5_remaining": self.total_c5,
            "flow_gate_penalty": float(np.sum(flow_gate_penalty_local)),
            "storage_lagrange_penalty": float(storage_lagrange_penalty_global),
            "storage_overflow_violation": float(storage_overflow_violation),
            "storage_underflow_violation": float(storage_underflow_violation),
            "hard_violation": hard_violation,
            "constraint_violated": constraint_violated,
            "violation_id": violation_id,
            "violated_constraints": list(violated_constraints),
            "actual_a_reshaped": a_reshaped.copy(),
        }
        return self.get_state_norm(), reward_arr, done, info

    def step(self, action):
        """
        Outer step function that repeats the agent's action for 'control_action_interval' hours.
        """
        total_prod = 0.0
        total_constraint = 0.0
        total_smoothing = 0.0
        total_eff = 0.0
        total_reward = np.zeros(self.n_reactors)

        total_harvested_eth_accum = 0.0

        max_storage_overflow = 0.0
        max_storage_underflow = 0.0

        lagrange_penalty_accum = 0.0
        flow_gate_penalty_accum = 0.0
        dense_eth_accum = 0.0
        dense_stage_accum = 0.0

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

            # Accumulate penalties — will be normalised below
            lagrange_penalty_accum += info.get("storage_lagrange_penalty", 0.0)
            flow_gate_penalty_accum += info.get("flow_gate_penalty", 0.0)
            dense_eth_accum += info.get("dense_eth", 0.0)
            dense_stage_accum += info.get("dense_stage", 0.0)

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

        # Normalise additive penalty terms by the number of completed inner steps.
        # The Lagrangian dual updates fire every 1-hour tick, so without this division
        # the constraint pressure seen by the PPO gradient would grow ~5x versus the
        # original 1-hour control regime, destabilising learning.
        norm = max(steps_completed, 1)
        info_out = {
            "prod": total_prod,
            "constraint": total_constraint,
            "smoothing": total_smoothing,
            "eff": total_eff,
            "eth_harvested": total_harvested_eth_accum,
            "dense_eth": dense_eth_accum,
            "dense_stage": dense_stage_accum,
            "lf_remaining": lf_remaining_last,
            "c5_remaining": c5_remaining_last,
            "storage_overflow_violation": float(max_storage_overflow),
            "storage_underflow_violation": float(max_storage_underflow),
            "hard_violation": hard_violation_accum,
            "constraint_violated": constraint_violated_accum,
            "violation_id": violation_id_accum,
            "violation_ids": list(violation_ids_accum),
            "violation_count": violation_count_accum,
            "actual_a_reshaped": actual_a_reshaped_first,
            # Divide by steps_completed so per-decision magnitude stays consistent
            # with the original 1-hour control regime regardless of interval length.
            "flow_gate_penalty": float(flow_gate_penalty_accum / norm),
            "storage_lagrange_penalty": float(lagrange_penalty_accum / norm),
        }

        # End-of-episode mass balance check to catch long-horizon numerical drift.
        if done:
            current_total_mass = self._compute_total_tracked_mass()
            expected_total_mass = self.episode_initial_total_mass - self.episode_mass_discharged
            mass_balance_error = current_total_mass - expected_total_mass
            mass_balance_tol = max(
                self.mass_balance_abs_tol,
                self.mass_balance_rel_tol * max(self.episode_initial_total_mass, 1.0)
            )
            mass_balance_ok = abs(mass_balance_error) <= mass_balance_tol

            info_out["mass_balance_error"] = float(mass_balance_error)
            info_out["mass_balance_tol"] = float(mass_balance_tol)
            info_out["mass_balance_ok"] = bool(mass_balance_ok)

            if not mass_balance_ok:
                info_out["hard_violation"] = True
                info_out["constraint_violated"] = True
                info_out["violation_id"] = max(int(info_out["violation_id"]), 6)
                violation_ids = set(info_out.get("violation_ids", []))
                violation_ids.add(6)
                info_out["violation_ids"] = list(violation_ids)
                info_out["violation_count"] = int(info_out.get("violation_count", 0)) + 1

        return state, total_reward, done, info_out
