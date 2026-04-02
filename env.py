import numpy as np
from numba import njit
from tqdm import tqdm

# =============================================================================
# KINETIC SIMULATION ENGINE
# This section contains the accelerated numerical integration methods that
# govern the biological state changes of the reactors across each timestep.
# =============================================================================


def get_main_reactor_config():
    """
    Defines the structural capacities for the heterogeneous 3-reactor setup.
    Returns:
        Dictionary containing arrays for maximum mass and flow limits.
    """
    return {
        'Mmax': np.array([220000.0, 220000.0, 220000.0], dtype=np.float64),
        'max_flow_LF': np.array(
            [(2487/3600), (2487/3600) * 4, (2487/3600) / 2], dtype=np.float64),
        'max_flow_C5': np.array(
            [(628/3600), (628/3600) * 4, (628/3600) / 2], dtype=np.float64),
    }


# Pre-calculated kinetic modifiers to save RK4 floating point ops
_PH = 5.39
_ETA = 1.0 * 0.3 * np.exp(-((_PH - 5.178044612)**2) / (2 * (1.088854751**2)))
_PH_G_FACTOR = np.exp(-((_PH - 5.3887586428)**2) / (2 * (0.0096983961**2)))
_PH_X_FACTOR = np.exp(-((_PH - 5.3752378194)**2) / (2 * (0.0093149827**2)))


@njit(fastmath=True, cache=True)
def calculate_rates_numba(C, params):
    """
    Computes the instantaneous biological reaction rates based on current concentrations (Vectorized).
    """
    i_CS, i_XS, i_LS, i_C, i_G, i_X, i_F, i_E, i_AC, i_Cell, i_Eth, i_CO2, i_ACT, i_HMF, i_Base = range(15)
    eps = 1e-8
    
    n_reactors = C.shape[0]
    R = np.zeros((n_reactors, 15))
    
    _ETA_param = params[0]
    _PH_G_param = params[1]
    _PH_X_param = params[2]

    for i in range(n_reactors):
        C_E_total = C[i, i_E]
        C_solid = C[i, i_CS] + C[i, i_XS] + C[i, i_LS] + eps
        Ce = np.array([0.5 * C_E_total, 0.3 * C_E_total, 0.2 * C_E_total])
        max_ads = np.array([0.015, 0.01, 0.01])
        k_ads = np.array([0.84, 0.1, 0.1])

        Cef = np.zeros(3)
        Ceb = np.zeros(3)
        for j in range(3):
            a = k_ads[j]
            b = 1 + k_ads[j] * C_solid * max_ads[j] - k_ads[j] * Ce[j]
            c = -Ce[j]
            Cef[j] = (-b + np.sqrt(b**2 - 4*a*c)) / (2*a + eps)
            Ceb[j] = Ce[j] - Cef[j]

        CebC1 = Ceb[0] * (C[i, i_CS] / C_solid)
        CebC2 = Ceb[1] * (C[i, i_CS] / C_solid)
        CebX3 = Ceb[2] * (C[i, i_XS] / C_solid)

        # Reaction progression rates
        r1 = (0.00034 * _ETA_param * CebC1 * C[i, i_CS]) / (1 + (C[i, i_C]/0.0014) + (
            C[i, i_X]/0.1007) + (C[i, i_G]/0.073) + (C[i, i_F]/10.0) + (C[i, i_Eth]/0.15) + eps)
        r2 = (0.0023 * _ETA_param * (CebC1 + CebC2) * C[i, i_CS]) / (
            1 + (C[i, i_C]/132.0) + (C[i, i_X]/0.029) + (C[i, i_G]/0.34) + (C[i, i_F]/10.0) + eps)
        r3 = (0.07 * _ETA_param * Cef[1] * C[i, i_C]) / (24.3 * (1 +
                                                        (C[i, i_X]/201.0) + (C[i, i_G]/3.9) + (C[i, i_F]/10.0)) + C[i, i_C] + eps)
        r4 = (0.0087 * _ETA_param * CebX3 * C[i, i_XS]) / (1 + (C[i, i_C]/24.3) +
                                                  (C[i, i_X]/201.0) + (C[i, i_G]/2.34) + (C[i, i_F]/10.0) + eps)
        r5 = 0.5 * r4

        # Monod continuous biological limits
        monod_G = C[i, i_G] / (1.342 + C[i, i_G] + (C[i, i_G]**2)/4890.0 + eps)
        eth_inh_G = max(0.0, 1 - (C[i, i_Eth]/103.0)**1.42)
        tox_inh_G = (0.75/(0.75+C[i, i_F])) * \
            (2.74/(2.74+C[i, i_ACT])) * (2.0/(2.0+C[i, i_HMF]))
        qG = (1/0.47) * (0.000318 * _PH_G_param) * \
            C[i, i_Cell] * monod_G * eth_inh_G * tox_inh_G

        monod_X = C[i, i_X] / (3.4 + C[i, i_X] + (C[i, i_X]**2)/81.3 + eps)
        eth_inh_X = max(0.0, 1 - (C[i, i_Eth]/100.2)**0.608)
        tox_inh_X = (0.35/(0.35+C[i, i_F])) * \
            (0.2/(0.2+C[i, i_ACT])) * (10.0/(10.0+C[i, i_HMF]))
        qX = (1/0.4) * (0.00083444 * _PH_X_param) * \
            C[i, i_Cell] * monod_X * eth_inh_X * tox_inh_X

        # Toxin breakdown rates
        qF = 4.6706E-5 * C[i, i_Cell] * (C[i, i_F] / (0.05 + C[i, i_F] + eps))
        qHMF = (8.7576E-5 * C[i, i_Cell] * (C[i, i_HMF] /
                (C[i, i_HMF] + 0.5 + eps))) * (0.25 / (0.25 + C[i, i_F] + eps))
        qACT = 1.2292E-5 * C[i, i_Cell] * (C[i, i_ACT] / (C[i, i_ACT] + 2.5 + eps))

        R[i, i_CS], R[i, i_XS], R[i, i_LS] = -r1-r2, -r4-r5, 0.0
        R[i, i_C], R[i, i_G], R[i, i_X] = r1-r3, r2+r3-qG, r4-qX
        R[i, i_F], R[i, i_Eth], R[i, i_HMF] = -qF, qG*0.47 + qX*0.4, -qHMF
        R[i, i_ACT], R[i, i_CO2], R[i, i_AC] = qHMF*0.23392 - \
            qACT, qG*0.47 + qX*0.4 + qACT*0.1, r5

        # Yeast cell reproduction/death
        sugar_sum = C[i, i_G] + C[i, i_X] + eps
        R[i, i_Cell] = ((C[i, i_G]/sugar_sum)*(qG - 2.6944E-5*C[i, i_Cell]) *
                     0.115 + (C[i, i_X]/sugar_sum)*(qX - 1.8611E-5*C[i, i_Cell])*0.162)
    return R


@njit(fastmath=True, cache=True)
def ode_system(C, M, F_in, F_out, Cin, params):
    """
    Combines the biological reactions and the fluid dynamics (inflow dilution)
    into a single step equation system (Vectorized).
    """
    R = calculate_rates_numba(C, params)
    dCdt = np.zeros_like(C)
    dMdt = F_in - F_out
    for i in range(C.shape[0]):
        for j in range(15):
             dCdt[i, j] = (F_in[i] * (Cin[i, j] - C[i, j])) / (M[i] + 1e-8) + R[i, j]
    return dCdt, dMdt


@njit(fastmath=True, cache=True)
def integrate_rk4(c_init, m_init, F_in, F_out, Cin, params, dt, n_steps):
    """
    Runge-Kutta 4th Order numerical integrator (Vectorized).
    """
    c = c_init.copy()
    m = m_init.copy()
    n_reactors = c.shape[0]
    
    for _ in range(n_steps):
        dc1, dm1 = ode_system(c, m, F_in, F_out, Cin, params)
        dc2, dm2 = ode_system(c + 0.5 * dt * dc1, m + 0.5 * dt * dm1, F_in, F_out, Cin, params)
        dc3, dm3 = ode_system(c + 0.5 * dt * dc2, m + 0.5 * dt * dm2, F_in, F_out, Cin, params)
        dc4, dm4 = ode_system(c + dt * dc3, m + dt * dm3, F_in, F_out, Cin, params)

        c += (dt / 6.0) * (dc1 + 2.0*dc2 + 2.0*dc3 + dc4)
        m += (dt / 6.0) * (dm1 + 2.0*dm2 + 2.0*dm3 + dm4)

        # Enforce strict zero-boundaries
        for i in range(n_reactors):
            for j in range(15):
                if c[i, j] < 1e-8:
                     c[i, j] = 1e-8
            if m[i] < 1.0:
                m[i] = 1.0

        if np.any(np.isnan(c)) or np.max(c) > 3000.0:
            return c, m, True

    return c, m, False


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
        # [15 Chemical Channels + 1 Mass + 5 Stage One-Hot + 1 Time Credit] = 22 per reactor.
        # Stage is one-hot encoded across 5 stages: e.g. stage 0 → [1,0,0,0,0], stage 2 → [0,0,1,0,0].
        # Plus 3 global variables: 1 Central Storage Mass, 1 LF supply, 1 C5 supply.
        self.stateDim = (22 * self.n_reactors) + 3
        self.params = np.array([_ETA, _PH_G_FACTOR, _PH_X_FACTOR], dtype=np.float64)

        # RL Agent Output Dimensionality:
        # 4 actions per reactor: [Time Multiplier, Feed LF, Feed C5, Outflow Drain]
        self.actionDim = 4 * self.n_reactors
        self.max_flow_out_reac = 5000.0 / 3600.0

        # ---------------- Global Resource Pool ----------------
        self.initial_lf = 2000000.0
        self.initial_c5 = 600000.0

        # Central Storage Hardware Specifications
        self.S_max = 400000.0
        self.S_min = 5000.0
        self.S_out_rate = 1500.0 / 3600.0
        self.S_initial = 350000.0

        # ---------------- Reactor Limits ----------------
        self.Mmax = self._array_expand(Mmax, 220000.0, self.n_reactors)
        self.max_flow_LF = self._array_expand(
            max_flow_LF, (2487/3600), self.n_reactors)
        self.max_flow_C5 = self._array_expand(
            max_flow_C5, (628/3600), self.n_reactors)

        # ---------------- Tracked Species Definition ----------------
        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F',
                              'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.idx = {name: i for i, name in enumerate(self.species_names)}

        # ---------------- Feed Flow Properties ----------------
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

        # ---------------- Time Credit and Flow Integration ----------------
        self.base_credits = np.array([10.0, 60.0, 120.0, 70.0, 2.0])
        self.time_step_duration = 3600.0

        # Integration fidelity based on system stability
        self.n_inner_steps_unstable = 120
        self.n_inner_steps_stable = 60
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

        self.max_steps = 600
        self.params = np.zeros(1)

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

        return self.get_state_norm()

    def get_state_norm(self):
        """
        Builds the normalized flat array required by the RL algorithm tensor.
        Every dimension is strictly squashed to mathematically stable bounds (usually [0,1]).
        """
        # 1. Normalize Chemical Concentrations
        norm_C = self.C / 200.0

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

        # 5. Normalize Central Storage Mass
        norm_S = np.array([self.S_mass / self.S_max])

        # 6. Normalize Remaining Feedstock Stocks
        norm_LF_stock = np.array([self.total_lf / self.initial_lf])
        norm_C5_stock = np.array([self.total_c5 / self.initial_c5])

        # --- Grouping Per Reactor ---
        reactor_states = np.hstack(
            [norm_C, norm_M, stage_onehot, norm_credit_rem])

        # Flatten reactor states and append global storage + resource states
        state = np.concatenate([
            reactor_states.flatten(),
            norm_S.flatten(),
            norm_LF_stock.flatten(),
            norm_C5_stock.flatten()
        ])
        return state.astype(np.float32)

    def _reset_single_reactor(self, i):
        """
        Reinitializes a singular reactor upon completing Cleanup Stage (4).
        Prepares the vessel for the next seamless batch integration.
        """
        self.M[i] = 10000.0
        self.C[i, :] = 0.0

        init_cell_conc = (1000 * 147.0) / 10000.0
        self.C[i, self.idx['Cell']] = init_cell_conc
        self.stage_credits[i] = self.base_credits[0]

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

        # Determine strict synchronization standard for the simulation loop
        # All vectorized reactors must step at the frequency of the most turbulent reactor 
        # to ensure mathematical stability in the 2D ODE integration.
        current_n_steps = self.n_inner_steps_stable
        for i in range(self.n_reactors):
            if self.current_stage[i] == 2 and (self.base_credits[2] - self.stage_credits[i]) < 20.0:
                current_n_steps = self.n_inner_steps_unstable
                break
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
        self.S_mass += (total_reactor_outflow * self.time_step_duration -
                        self.S_out_rate * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)

        # ==================== Phase 5: Reward Construction ====================
        reward_coef = 0.5
        prod_reward = reward_coef * (total_harvested_eth / 1e6)

        barrier_coef = 0.005
        spike_coef = 0.1
        barrier_sum = 0.0
        spike_sum = 0.0
        constraint_violated = False
        violation_id = 0
        violated_constraints = set()

        # Physical capacity barriers
        for i in range(self.n_reactors):
            m_ratio = self.M[i] / self.Mmax[i]

            # Reactor mass has breached maximum vessel capacity (violation 1: reactor overflow)
            if 0.95 < m_ratio < 1.0:
                barrier_sum += barrier_coef * (-np.log(1.0 - m_ratio + 1e-6))
            elif m_ratio >= 1.0:
                spike_sum += spike_coef * (1.0 + m_ratio - 1.0)
                constraint_violated = True
                violation_id = 1  # Reactor overflow
                violated_constraints.add(1)

            # Reactor mass has fallen below the operational floor (violation 2: reactor drying)
            kg_above_floor = self.M[i] - 10.0
            if 0.0 < kg_above_floor < 500.0:
                barrier_sum += barrier_coef * \
                    (-np.log(kg_above_floor / 500.0 + 1e-6))
            elif self.M[i] < 9.99:
                spike_sum += spike_coef * \
                    (1.0 + (10.0 - self.M[i]) / self.Mmax[i])
                constraint_violated = True
                violation_id = 2  # Reactor drying
                violated_constraints.add(2)

        # Central Hub Boundaries
        storage_warning_band = 0.05 * self.S_max
        storage_underflow_violation = max(
            0.0, (self.S_min - self.S_mass) / self.S_max)
        storage_overflow_violation = max(
            0.0, (self.S_mass - self.S_max) / self.S_max)

        # Central storage tank has exceeded its physical upper limit (violation 3: central storage overflow)
        s_ratio = self.S_mass / self.S_max
        if 0.95 < s_ratio < 1.0:
            barrier_sum += barrier_coef * (-np.log(1.0 - s_ratio + 1e-6))
        elif self.S_mass >= self.S_max:
            spike_sum += spike_coef * \
                (1.0 + (self.S_mass - self.S_max) / self.S_max)
            constraint_violated = True
            violation_id = 3  # Central storage overflow
            violated_constraints.add(3)

        # Central storage tank has fallen below the minimum safe level (violation 4: central storage drying)
        kg_above_smin = self.S_mass - self.S_min
        if 0.0 < kg_above_smin < storage_warning_band:
            barrier_sum += barrier_coef * \
                (-np.log(kg_above_smin / storage_warning_band + 1e-6))
        elif self.S_mass < self.S_min:
            spike_sum += spike_coef * \
                (1.0 + (self.S_min - self.S_mass) / self.S_max)
            constraint_violated = True
            violation_id = 4  # Central storage drying
            violated_constraints.add(4)

        # Continuous Lagrangian dual spaces shaping
        lagrange_underflow = max(
            0.0, storage_underflow_violation - self.storage_lambda_target_slack)

        storage_lagrange_penalty = (
            self.storage_underflow_lambda * lagrange_underflow
        )

        if self.lagrange_updates_enabled:
            # Shift Lagrangian weights depending on if we are exceeding slack levels
            if lagrange_underflow > 0.0:
                new_u = (self.storage_underflow_lambda +
                         self.storage_underflow_lambda_lr * lagrange_underflow)
            else:
                new_u = self.storage_underflow_lambda * (
                    1.0 - self.storage_lambda_decay)
            self.storage_underflow_lambda = min(
                self.storage_lambda_max, max(0.0, new_u))

        # Soft boundary on feedstock
        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        if 0.0 < lf_ratio < 0.01:
            barrier_sum += barrier_coef * (-np.log(lf_ratio + 0.001))
        if 0.0 < c5_ratio < 0.01:
            barrier_sum += barrier_coef * (-np.log(c5_ratio + 0.001))

        constraint_penalty = barrier_sum * 0.25 + spike_sum + storage_lagrange_penalty

        # Penalize lazy harvesting
        eff_penalty = 0.0
        for i in range(self.n_reactors):
            if self.current_stage[i] == 3:
                eff_penalty += 0.0005

        # Smooth erratic control actions
        if is_first:
            current_flow_action = a_clipped.reshape(self.n_reactors, 4)[
                :, 1:4].reshape(-1)
            smoothing_penalty = self.smoothing_coef * \
                np.mean(np.square(current_flow_action - self.prev_flow_action))
            self.prev_flow_action = current_flow_action.copy()
        else:
            smoothing_penalty = 0.0

        # Fold in logical SE-RL penalty
        serl_shaping = 0.001 * flow_gate_penalty

        total_reward = prod_reward - \
            (smoothing_penalty + eff_penalty + constraint_penalty + serl_shaping)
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
            "violated_constraints": list(violated_constraints),
            "actual_a_reshaped": a_reshaped.copy(),
        }
        return self.get_state_norm(), total_reward, done, info

    def step(self, action):
        """
        Outer step function that repeats the agent's action for 'control_action_interval' hours.
        """
        total_prod = 0.0
        total_constraint = 0.0
        total_smoothing = 0.0
        total_eff = 0.0
        total_reward = 0.0

        total_harvested_eth_accum = 0.0

        max_storage_overflow = 0.0
        max_storage_underflow = 0.0

        lagrange_penalty_accum = 0.0
        flow_gate_penalty_accum = 0.0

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

        return state, total_reward, done, info_out
