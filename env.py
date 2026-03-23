import numpy as np
from numba import njit
from tqdm import tqdm
# --- KINETIC ENGINE (UNCHANGED) ---


def get_main_reactor_config():
    """Single source of truth for the 3-reactor heterogeneous setup."""
    return {
        'Mmax': np.array([220000.0, 220000.0, 220000.0], dtype=np.float64),
        'max_flow_LF': np.array(
            [(2487/3600), (2487/3600) * 4, (2487/3600) / 2], dtype=np.float64),
        'max_flow_C5': np.array(
            [(628/3600), (628/3600) * 4, (628/3600) / 2], dtype=np.float64),
    }


@njit
def calculate_rates_numba(C, params):
    # (Same indices as before)
    i_CS, i_XS, i_LS, i_C, i_G, i_X, i_F, i_E, i_AC, i_Cell, i_Eth, i_CO2, i_ACT, i_HMF, i_Base = range(
        15)
    eps = 1e-8

    pH = 5.39
    eta_T = 0.3
    eta_severity = 1.0
    eta_pH = np.exp(-((pH - 5.178044612)**2) / (2 * (1.088854751**2)))
    eta = eta_severity * eta_T * eta_pH

    C_E_total = C[i_E]
    C_solid = C[i_CS] + C[i_XS] + C[i_LS] + eps
    Ce = np.array([0.5 * C_E_total, 0.3 * C_E_total, 0.2 * C_E_total])
    max_ads = np.array([0.015, 0.01, 0.01])
    k_ads = np.array([0.84, 0.1, 0.1])

    Cef = np.zeros(3)
    Ceb = np.zeros(3)
    for i in range(3):
        a = k_ads[i]
        b = 1 + k_ads[i] * C_solid * max_ads[i] - k_ads[i] * Ce[i]
        c = -Ce[i]
        Cef[i] = (-b + np.sqrt(b**2 - 4*a*c)) / (2*a + eps)
        Ceb[i] = Ce[i] - Cef[i]

    CebC1 = Ceb[0] * (C[i_CS] / C_solid)
    CebC2 = Ceb[1] * (C[i_CS] / C_solid)
    CebX3 = Ceb[2] * (C[i_XS] / C_solid)

    r1 = (0.00034 * eta * CebC1 * C[i_CS]) / (1 + (C[i_C]/0.0014) + (
        C[i_X]/0.1007) + (C[i_G]/0.073) + (C[i_F]/10.0) + (C[i_Eth]/0.15) + eps)
    r2 = (0.0023 * eta * (CebC1 + CebC2) * C[i_CS]) / (
        1 + (C[i_C]/132.0) + (C[i_X]/0.029) + (C[i_G]/0.34) + (C[i_F]/10.0) + eps)
    r3 = (0.07 * eta * Cef[1] * C[i_C]) / (24.3 * (1 +
                                                   (C[i_X]/201.0) + (C[i_G]/3.9) + (C[i_F]/10.0)) + C[i_C] + eps)
    r4 = (0.0087 * eta * CebX3 * C[i_XS]) / (1 + (C[i_C]/24.3) +
                                             (C[i_X]/201.0) + (C[i_G]/2.34) + (C[i_F]/10.0) + eps)
    r5 = 0.5 * r4

    pH_G_factor = np.exp(-((pH - 5.3887586428)**2) / (2 * (0.0096983961**2)))
    pH_X_factor = np.exp(-((pH - 5.3752378194)**2) / (2 * (0.0093149827**2)))

    monod_G = C[i_G] / (1.342 + C[i_G] + (C[i_G]**2)/4890.0 + eps)
    eth_inh_G = max(0.0, 1 - (C[i_Eth]/103.0)**1.42)
    tox_inh_G = (0.75/(0.75+C[i_F])) * \
        (2.74/(2.74+C[i_ACT])) * (2.0/(2.0+C[i_HMF]))
    qG = (1/0.47) * (0.000318 * pH_G_factor) * \
        C[i_Cell] * monod_G * eth_inh_G * tox_inh_G

    monod_X = C[i_X] / (3.4 + C[i_X] + (C[i_X]**2)/81.3 + eps)
    eth_inh_X = max(0.0, 1 - (C[i_Eth]/100.2)**0.608)
    tox_inh_X = (0.35/(0.35+C[i_F])) * \
        (0.2/(0.2+C[i_ACT])) * (10.0/(10.0+C[i_HMF]))
    qX = (1/0.4) * (0.00083444 * pH_X_factor) * \
        C[i_Cell] * monod_X * eth_inh_X * tox_inh_X

    qF = 4.6706E-5 * C[i_Cell] * (C[i_F] / (0.05 + C[i_F] + eps))
    qHMF = (8.7576E-5 * C[i_Cell] * (C[i_HMF] /
            (C[i_HMF] + 0.5 + eps))) * (0.25 / (0.25 + C[i_F] + eps))
    qACT = 1.2292E-5 * C[i_Cell] * (C[i_ACT] / (C[i_ACT] + 2.5 + eps))

    R = np.zeros(15)
    R[i_CS], R[i_XS], R[i_LS] = -r1-r2, -r4-r5, 0.0
    R[i_C], R[i_G], R[i_X] = r1-r3, r2+r3-qG, r4-qX
    R[i_F], R[i_Eth], R[i_HMF] = -qF, qG*0.47 + qX*0.4, -qHMF
    R[i_ACT], R[i_CO2], R[i_AC] = qHMF*0.23392 - \
        qACT, qG*0.47 + qX*0.4 + qACT*0.1, r5

    sugar_sum = C[i_G] + C[i_X] + eps
    R[i_Cell] = ((C[i_G]/sugar_sum)*(qG - 2.6944E-5*C[i_Cell])*0.115 +
                 (C[i_X]/sugar_sum)*(qX - 1.8611E-5*C[i_Cell])*0.162)
    return R


@njit
def ode_system(C, M, F_in, F_out, Cin, params):
    R = calculate_rates_numba(C, params)
    # Concentration changes due to inflow dilution + biological reactions
    # Outflow does NOT change concentration (it removes mass and species equally)
    dCdt = (F_in * (Cin - C)) / (M + 1e-8) + R
    # Mass change is the difference between all streams
    dMdt = F_in - F_out
    return dCdt, dMdt


@njit
def integrate_rk4(c_init, m_init, F_in, F_out, Cin, params, dt, n_steps):
    c = c_init.copy()
    m = m_init
    for _ in range(n_steps):
        dc1, dm1 = ode_system(c, m, F_in, F_out, Cin, params)
        dc2, dm2 = ode_system(c + 0.5 * dt * dc1, m +
                              0.5 * dt * dm1, F_in, F_out, Cin, params)
        dc3, dm3 = ode_system(c + 0.5 * dt * dc2, m +
                              0.5 * dt * dm2, F_in, F_out, Cin, params)
        dc4, dm4 = ode_system(c + dt * dc3, m + dt * dm3,
                              F_in, F_out, Cin, params)

        c += (dt / 6.0) * (dc1 + 2.0*dc2 + 2.0*dc3 + dc4)
        m += (dt / 6.0) * (dm1 + 2.0*dm2 + 2.0*dm3 + dm4)

        c = np.maximum(c, 1e-8)  # Ensure concentrations don't become negative
        m = np.maximum(m, 1)  # Ensure mass doesn't become negative

        if np.any(np.isnan(c)) or np.max(c) > 3000.0:
            return c, m, True

    return c, m, False


class FermentationEnv:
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

    def __init__(self, n_reactors=3, Mmax=None, max_flow_LF=None, max_flow_C5=None):
        # ---------------- Core dimensions ----------------
        self.n_reactors = n_reactors
        self.max_stage_time = 150.0
        self.n_stage = 5

        # Updated State Dimension:
        # [15 concentrations + 1 mass + 1 stage + 1 timer] * n_reactors
        # + 1 (Storage Unit Mass)
        # + 2 (Remaining LF and C5 stocks)
        self.stateDim = (18) * self.n_reactors + 3

        # [stage_trigger, flow_lf, flow_c5, flow_reactor_out]
        self.actionDim = 4 * self.n_reactors
        self.max_flow_out_reac = 5000.0 / 3600.0  # Max outflow per reactor in kg/s

        # ---------------- Resource capacities ----------------
        self.initial_lf = 300000.0  # Total available LF in kg
        self.initial_c5 = 300000.0  # Total available C5 in kg

        # Central Storage Unit configuration
        self.S_max = 400000.0        # Maximum capacity [kg]
        self.S_min = 5000.0          # Minimum threshold [kg]
        # 2000 kg/hr — storage survives ~345 steps until first harvest Should be 4000
        self.S_out_rate = 1500.0/3600.0
        self.S_initial = 350000.0    # Starting mass [kg]

        # ---------------- Reactor configuration arrays ----------------
        self.Mmax = self._array_expand(Mmax, 220000.0, self.n_reactors)
        self.max_flow_LF = self._array_expand(
            max_flow_LF, (2487/3600), self.n_reactors)
        self.max_flow_C5 = self._array_expand(
            max_flow_C5, (628/3600), self.n_reactors)

        # ---------------- Species model ----------------
        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F',
                              'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.idx = {name: i for i, name in enumerate(self.species_names)}

        # ---------------- Feed concentrations ----------------
        self.C_C5 = np.zeros(15)
        _C5_vals = {'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'G': 10.0,
                    'X': 29.7, 'F': 0.5, 'AC': 4.1, 'ACT': 0.1, 'HMF': 0.3}
        for k, v in _C5_vals.items():
            self.C_C5[self.idx[k]] = v

        self.C_LF = np.zeros(15)
        _LF_vals = {'CS': 50.0, 'XS': 1.0, 'LS': 78.0, 'G': 98.0, 'X': 59.0,
                    'F': 0.2, 'E': 4.9, 'AC': 16.0, 'ACT': 0.1, 'HMF': 0.1, 'Base': 8.6}
        for k, v in _LF_vals.items():
            self.C_LF[self.idx[k]] = v

        # ---------------- Time integration and shaping ----------------
        self.base_credits = np.array([10.0, 60.0, 120.0, 70.0, 2.0])
        self.time_step_duration = 3600.0
        # Inner RK4 steps per 1-hour episode step.
        # dt = 60s
        self.n_inner_steps_unstable = 60
        # dt = 90s
        self.n_inner_steps_stable = 40
        # Penalize rapid flow changes to reduce bang-bang control.
        self.smoothing_coef = 0.01

        # ---------------- Lagrangian penalty state and tuning ----------------
        # Primal-dual Lagrange multipliers for central storage constraints.
        # G3 (underflow) and G4 (overflow) are enforced SOLELY via dual ascent.
        # λ persists across episodes so the agent always starts each episode
        # already feeling the accumulated pressure from past violations.
        self.storage_underflow_lambda = 0.0
        self.storage_overflow_lambda = 0.0

        # Dual ascent step sizes (gradient ≈ violation magnitude).
        # Underflow is the critical constraint (G3 fires constantly early on),
        # so it gets a much larger LR to escalate quickly.
        self.storage_underflow_lambda_lr = 100.0   # was 30 — faster escalation
        self.storage_overflow_lambda_lr = 30.0    # was 10

        # Dual decay rate: fraction by which λ shrinks per step when the
        # constraint is *satisfied*.
        # Smaller = sustained pressure; λ doesn't fall away quickly when the
        # agent temporarily complies.
        # was 0.005 — changed to episode-scale decay
        self.storage_lambda_decay = 0.005 / 600.0

        # Optional target slack: treat violations smaller than this fraction
        # of S_max as "satisfied" so λ is allowed to decay even when there
        # is a tiny residual violation.  0.0 = strict.
        self.storage_lambda_target_slack = 0.0

        # Hard cap on multiplier magnitudes.
        # At λ=200 with a typical violation of 0.01, the per-step penalty
        # is 2.0 — large enough to dominate a typical harvest reward.
        self.storage_lambda_max = 200.0            # was 50

        # Set False during evaluation to freeze multipliers.
        self.lagrange_updates_enabled = True

        # Whether to reset λ to 0 at the start of every episode.
        # False: λ accumulates across episodes — the agent always starts with
        # the penalty pressure built from all prior training experience.
        # This is the primary mechanism that prevents violations at policy level.
        self.reset_lambdas_per_episode = False      # was True — KEY CHANGE

        # ---------------- Episode limits and params ----------------
        self.max_steps = 600
        self.params = np.zeros(1)

        # ---------------- Runtime state initialization ----------------
        self.reset()

    def reset(self):
        """
        Resets the environment to the initial starting state for a new episode.
        """
        self.time_step_count = 0

        # 1. Global Resource Initialization
        # Reset feedstock stocks to their initial maximum values
        self.total_lf = self.initial_lf
        self.total_c5 = self.initial_c5

        # 2. Central Storage Unit Initialization
        # Reset the storage mass to the starting baseline
        self.S_mass = self.S_initial

        # 3a. Per-episode Lagrange multiplier reset
        if self.reset_lambdas_per_episode:
            self.storage_underflow_lambda = 0.0
            self.storage_overflow_lambda = 0.0

        # 3. Reactor State Initialization
        # Initialize masses and concentrations as arrays for vectorized operations
        self.M = np.full(self.n_reactors, 10000.0)
        self.C = np.zeros((self.n_reactors, len(self.species_names)))

        # Reset stages and timers for all reactors
        self.current_stage = np.zeros(self.n_reactors, dtype=np.int32)
        self.stage_time_remaining = np.zeros(self.n_reactors, dtype=np.float64)

        # 4. Inoculum Setup (Initial Yeast Loading)
        # Apply initial cell concentration to all reactors
        # (1000 * 147.0 kg biomass) / 10000.0 kg total mass
        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[:, self.idx['Cell']] = init_cell_conc

        # 5. Tracking and Housekeeping
        # Track only continuous flow channels for smoothing (LF, C5, outflow).
        self.prev_flow_action = np.zeros(self.n_reactors * 3)
        self.stage_credits = np.zeros(self.n_reactors, dtype=np.float64)
        for i in range(self.n_reactors):
            self.stage_credits[i] = self.base_credits[self.current_stage[i]]

        return self.get_state_norm()

    def get_state_norm(self):
        """
        Normalizes and flattens the environment state for the RL agent.
        Updated to use the Time Credit Drain system.
        """
        # 1. Normalize Chemical Concentrations (C)
        # Scaled by 200.0 based on typical operating ranges
        norm_C = self.C / 200.0

        # 2. Normalize Reactor Masses (M)
        # Scaled by individual Mmax for each reactor
        norm_M = (self.M.reshape(-1, 1) / self.Mmax.reshape(-1, 1))

        # 3. Normalize Reactor Stages
        # Scaled by 4.0 (for stages 0 to 4)
        norm_stage = (self.current_stage.reshape(-1, 1) / 4.0)

        # 4. NEW: Normalize Stage Credits
        # We calculate the percentage of credit remaining relative to the
        # base credit for the CURRENT stage.
        # Resulting range: [0.0 (Stage done), 1.0 (Stage just started)]
        current_base_credits = self.base_credits[self.current_stage].reshape(
            -1, 1)
        norm_credit_rem = (
            self.stage_credits.reshape(-1, 1) / current_base_credits)

        # 5. Normalize Central Storage Mass (S)
        # Scaled by the storage capacity of 400,000 kg
        norm_S = np.array([self.S_mass / self.S_max])

        # 6. Normalize Remaining Feedstock Stocks
        # Scaled by their respective initial total amounts
        norm_LF_stock = np.array([self.total_lf / self.initial_lf])
        norm_C5_stock = np.array([self.total_c5 / self.initial_c5])

        # --- Grouping Per Reactor ---
        # Each reactor block: [C(15), M(1), Stage(1), Credit(1)] = 18 elements
        reactor_states = np.hstack(
            [norm_C, norm_M, norm_stage, norm_credit_rem])

        # Flatten reactor states and append global storage + resource states
        # Total Dim: (18 * n_reactors) + 3
        state = np.concatenate([
            reactor_states.flatten(),
            norm_S.flatten(),
            norm_LF_stock.flatten(),
            norm_C5_stock.flatten()
        ])

        return state.astype(np.float32)

    def _reset_single_reactor(self, i):
        """
        Re-seeds a single reactor for a new batch cycle after Cleanup (Stage 4).
        Resets mass, concentrations, and re-initializes the Time Credit for Stage 0.
        """
        # 1. Reset Mass to the initial loading baseline (10,000 kg)
        self.M[i] = 10000.0

        # 2. Clear all chemical and metabolic concentrations
        # Resets CS, XS, LS, sugars, ethanol, etc., to zero
        self.C[i, :] = 0.0

        # 3. Re-seed the initial Yeast (Cell) concentration
        # Uses the standard loading of 147 kg per 10,000 kg of mass
        # Multiplied by 1000 to convert from kg/kg to the model's g/kg unit
        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[i, self.idx['Cell']] = init_cell_conc

        # 4. NEW: Re-initialize Time Credit for Stage 0
        # Since this reactor just finished Cleanup (Stage 4) and is looping back to 0,
        # we assign the full baseline credit defined in __init__.
        self.stage_credits[i] = self.base_credits[0]

    # --- INTERNAL STATE MANAGEMENT ---

    def _get_full_internal_state(self):
        """Captures the complete physical and logical state of the environment."""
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
            'storage_overflow_lambda': self.storage_overflow_lambda,
        }

    def _set_full_internal_state(self, state_dict):
        """Restores the environment to a previously captured state."""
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
        self.storage_overflow_lambda = state_dict['storage_overflow_lambda']

    def step(self, action):
        # 1. Action Processing (Mapping raw outputs to physical values)
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        a_reshaped = a.reshape(self.n_reactors, 4)

        # Action[0] is the Time Multiplier m_t. Map [0, 1] -> [0.5, 2.0]
        multipliers = (a_reshaped[:, 0] * 1.5) + 0.5

        # --- SE-RL LOGICAL MAPPING ---
        # We forcefully apply the logical structure of the environment stages right here.
        # This prevents the action choice from breaking structural bounds.
        # Track original requests to calculate the flow gate SE-RL penalty
        original_a_reshaped = a_reshaped.copy()

        for i in range(self.n_reactors):
            stage = self.current_stage[i]

            if stage == 0:   # Feed C5
                a_reshaped[i, 1] = 0.0  # No LF
                a_reshaped[i, 3] = 0.0  # No Outflow
            elif stage == 1:  # Feed LF and C5
                a_reshaped[i, 3] = 0.0  # No Outflow
            elif stage == 2:  # Reaction Stage (0 flow)
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 2] = 0.0
                a_reshaped[i, 3] = 0.0
            elif stage == 3:  # Harvest
                a_reshaped[i, 1] = 0.0  # No LF
                a_reshaped[i, 2] = 0.0  # No C5
            elif stage == 4:  # Cleanup
                a_reshaped[i, 1] = 0.0
                a_reshaped[i, 2] = 0.0
                a_reshaped[i, 3] = 0.0
                multipliers[i] = 1.0  # Force time passing to realistic pace

        # SE-RL Stock Constraint: zero out feed flows when feedstocks are depleted
        # This is a hard logical constraint — agent cannot draw from an empty stock.
        if self.total_lf <= 0:
            a_reshaped[:, 1] = 0.0  # No LF for any reactor
        if self.total_c5 <= 0:
            a_reshaped[:, 2] = 0.0  # No C5 for any reactor

        # Calculate the SE-RL Awareness Penalty: MSE difference between what they asked vs what SE-RL enforced
        # For multipliers, since the range expands differently, we assess the raw difference.
        original_mults = (original_a_reshaped[:, 0] * 1.5) + 0.5
        mults_penalty = np.mean((original_mults - multipliers)**2)
        flow_penalty = np.mean(
            (original_a_reshaped[:, 1:] - a_reshaped[:, 1:])**2)
        flow_gate_penalty = mults_penalty + flow_penalty

        total_reactor_outflow, total_harvested_eth = 0.0, 0.0

        # 2. Time Credit Drain & Stage Progress
        dt_hours = self.time_step_duration / 3600.0

        for i in range(self.n_reactors):
            m_t = multipliers[i]

            self.stage_credits[i] -= m_t * dt_hours

            # Check for stage completion
            if self.stage_credits[i] <= 0:
                if self.current_stage[i] == 4:
                    self.current_stage[i] = 0
                    # Credits reset to Stage 0 inside here
                    self._reset_single_reactor(i)
                elif self.current_stage[i] == 3 and self.M[i] >= 100.0:
                    # SE-RL: Block Harvest -> Cleanup until reactor is emptied below 100 kg
                    # Hold at 0; stage won't advance
                    self.stage_credits[i] = 0.0
                else:
                    self.current_stage[i] += 1
                    self.stage_credits[i] = self.base_credits[self.current_stage[i]]

        # 3. Physics Execution (Flow restrictions removed; delegated to Feasibility Policy)
        instability_detected = False

        for i in range(self.n_reactors):
            if self.current_stage[i] == 2 and (self.base_credits[2] - self.stage_credits[i]) < 20.0:
                current_n_steps = self.n_inner_steps_unstable
            else:
                current_n_steps = self.n_inner_steps_stable
            simulation_dt = self.time_step_duration / current_n_steps

            # Directly apply agent's requested flows
            f_in_lf = a_reshaped[i, 1] * self.max_flow_LF[i]
            f_in_c5 = a_reshaped[i, 2] * self.max_flow_C5[i]

            # Outflow: still mass-limited for numerical stability
            max_possible_f = max(
                0.0, (self.M[i] - 10.0) / self.time_step_duration)
            f_out_reac = min(a_reshaped[i, 3] *
                             self.max_flow_out_reac, max_possible_f)

            total_harvested_eth += (f_out_reac *
                                    self.C[i, self.idx['Eth']]) * self.time_step_duration
            total_reactor_outflow += f_out_reac

            # Global Stock Depletion
            act_lf_mass = min(f_in_lf * self.time_step_duration, self.total_lf)
            act_c5_mass = min(f_in_c5 * self.time_step_duration, self.total_c5)
            self.total_lf -= act_lf_mass
            self.total_c5 -= act_c5_mass

            # Physical integration
            f_lf_act = act_lf_mass / self.time_step_duration
            f_c5_act = act_c5_mass / self.time_step_duration

            Cin = (f_c5_act * self.C_C5 + f_lf_act * self.C_LF) / (f_lf_act +
                                                                   f_c5_act) if (f_lf_act + f_c5_act) > 0 else np.zeros(15)

            c_new, m_new, unstable = integrate_rk4(self.C[i], self.M[i], (
                f_lf_act + f_c5_act), f_out_reac, Cin, self.params, simulation_dt, current_n_steps)
            self.C[i], self.M[i] = c_new, m_new
            if unstable:
                instability_detected = True

        # 4. Storage Update
        self.S_mass += (total_reactor_outflow * self.time_step_duration -
                        self.S_out_rate * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)

        # 5. Reward Calculation
        # Scale: target episode reward ~±10 over 600 steps
        # was 20; episode ~9.6 at decent harvest
        prod_reward = 0.5 * (total_harvested_eth / 1e6)

        # --- Constraint Penalties ---
        # Reactor constraints (G1, G2) use a two-layer barrier + spike approach.
        # Storage constraints (G3, G4) use Lagrangian-ONLY (see below).
        barrier_coef = 0.005
        spike_coef = 0.1   # per-step; episode continues so this accumulates
        barrier_sum = 0.0
        spike_sum = 0.0
        constraint_violated = False
        # 0=none, 1=G1 overfill, 2=G2 dry, 3=G3 storage underflow, 4=G4 storage overflow
        violation_id = 0

        for i in range(self.n_reactors):
            m_ratio = self.M[i] / self.Mmax[i]
            floor_ratio = 10.0 / self.Mmax[i]

            # G1: Overfill — gradual from 95%, spike at 100%+
            if 0.95 < m_ratio < 1.0:
                barrier_sum += barrier_coef * (-np.log(1.0 - m_ratio + 1e-6))
            elif m_ratio >= 1.0:
                spike_sum += spike_coef * (1.0 + m_ratio - 1.0)
                constraint_violated = True
                violation_id = 1

            # G2: Drawing dry — gradual within 500 kg of floor, spike below floor
            kg_above_floor = self.M[i] - 10.0
            if 0.0 < kg_above_floor < 500.0:
                barrier_sum += barrier_coef * \
                    (-np.log(kg_above_floor / 500.0 + 1e-6))
            elif self.M[i] < 9.99:
                spike_sum += spike_coef * \
                    (1.0 + (10.0 - self.M[i]) / self.Mmax[i])
                constraint_violated = True
                violation_id = 2

        # G3 & G4: Central storage bounds — enforced via BOTH Lagrangian and Barrier/Spike.
        # The barrier provides immediate dense shaping, the spike provides a base violation cost,
        # and the Lagrangian multiplier builds up over time to guarantee policy compliance.

        storage_warning_band = 0.05 * self.S_max

        # Keep normalized violations for diagnostics/info
        storage_underflow_violation = max(
            0.0, (self.S_min - self.S_mass) / self.S_max)
        storage_overflow_violation = max(
            0.0, (self.S_mass - self.S_max) / self.S_max)

        # G3 warning barrier and spike
        kg_above_smin = self.S_mass - self.S_min
        if 0.0 < kg_above_smin < storage_warning_band:
            barrier_sum += barrier_coef * \
                (-np.log(kg_above_smin / storage_warning_band + 1e-6))
        elif self.S_mass < self.S_min:
            spike_sum += spike_coef * \
                (1.0 + (self.S_min - self.S_mass) / self.S_max)
            constraint_violated = True
            violation_id = 3

        # G4 warning barrier and spike
        s_ratio = self.S_mass / self.S_max
        if 0.95 < s_ratio < 1.0:
            barrier_sum += barrier_coef * (-np.log(1.0 - s_ratio + 1e-6))
        elif self.S_mass >= self.S_max:
            spike_sum += spike_coef * \
                (1.0 + (self.S_mass - self.S_max) / self.S_max)
            constraint_violated = True
            violation_id = 4

        # Lagrangian specific violations (respecting target slack)
        lagrange_underflow = max(
            0.0, storage_underflow_violation - self.storage_lambda_target_slack)
        lagrange_overflow = max(
            0.0, storage_overflow_violation - self.storage_lambda_target_slack)

        storage_lagrange_penalty = (
            self.storage_underflow_lambda * lagrange_underflow +
            self.storage_overflow_lambda * lagrange_overflow
        )

        if self.lagrange_updates_enabled:
            # --- Primal-dual update (dual ascent + dual decay) ---
            if lagrange_underflow > 0.0:
                new_u = (self.storage_underflow_lambda
                         + self.storage_underflow_lambda_lr * lagrange_underflow)
            else:
                new_u = self.storage_underflow_lambda * (
                    1.0 - self.storage_lambda_decay)
            self.storage_underflow_lambda = min(
                self.storage_lambda_max, max(0.0, new_u))

            if lagrange_overflow > 0.0:
                new_o = (self.storage_overflow_lambda
                         + self.storage_overflow_lambda_lr * lagrange_overflow)
            else:
                new_o = self.storage_overflow_lambda * (
                    1.0 - self.storage_lambda_decay)
            self.storage_overflow_lambda = min(
                self.storage_lambda_max, max(0.0, new_o))

        # G5: Feedstock near-depletion — barrier only, no termination
        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        if 0.0 < lf_ratio < 0.01:
            barrier_sum += barrier_coef * (-np.log(lf_ratio + 0.001))
        if 0.0 < c5_ratio < 0.01:
            barrier_sum += barrier_coef * (-np.log(c5_ratio + 0.001))

        constraint_penalty = barrier_sum * 0.25 + spike_sum + storage_lagrange_penalty
        # Efficiency penalty: discourage idling in Harvest stage
        eff_penalty = 0.0
        for i in range(self.n_reactors):
            if self.current_stage[i] == 3:
                eff_penalty += 0.0005  # was 0.05; episode ~0.18 if always in harvest

        current_flow_action = a_clipped.reshape(self.n_reactors, 4)[
            :, 1:4].reshape(-1)
        smoothing_penalty = self.smoothing_coef * np.mean(
            np.square(current_flow_action - self.prev_flow_action)
        )
        self.prev_flow_action = current_flow_action.copy()

        # SERL shaping: penalise actions that SE-RL had to heavily correct.
        # Folded into the reward so PPO's advantage signal drives the actor to
        # propose stage-appropriate actions, without any point/hard constraints.
        serl_shaping = 0.001 * flow_gate_penalty

        total_reward = prod_reward - (
            smoothing_penalty + eff_penalty + constraint_penalty + serl_shaping)
        self.time_step_count += 1

        # 6. Termination — time limit or numeric instability
        # (constraint_violated is penalised via spike but does NOT end the episode;
        #  early termination starves the agent of learning signal)
        done = (self.time_step_count >= self.max_steps or instability_detected)

        hard_violation = instability_detected or constraint_violated

        info = {
            "prod": prod_reward,
            "constraint": constraint_penalty,
            "smoothing": smoothing_penalty,
            "eff": eff_penalty,
            "eth_harvested": total_harvested_eth,
            "lf_remaining": self.total_lf,
            "c5_remaining": self.total_c5,
            "flow_gate_penalty": float(flow_gate_penalty),
            "storage_lagrange_penalty": float(storage_lagrange_penalty),
            "storage_overflow_violation": float(storage_overflow_violation),
            "storage_underflow_violation": float(storage_underflow_violation),
            "hard_violation": hard_violation,
            "constraint_violated": constraint_violated,
            "violation_id": violation_id,
            "actual_a_reshaped": a_reshaped.copy(),
        }
        return self.get_state_norm(), total_reward, done, info
