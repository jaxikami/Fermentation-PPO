import numpy as np
from numba import njit

# --- KINETIC ENGINE (UNCHANGED) ---
@njit
def calculate_rates_numba(C, params):
    # (Same indices as before)
    i_CS, i_XS, i_LS, i_C, i_G, i_X, i_F, i_E, i_AC, i_Cell, i_Eth, i_CO2, i_ACT, i_HMF, i_Base = range(15)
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

    r1 = (0.00034 * eta * CebC1 * C[i_CS]) / (1 + (C[i_C]/0.0014) + (C[i_X]/0.1007) + (C[i_G]/0.073) + (C[i_F]/10.0) + (C[i_Eth]/0.15) + eps)
    r2 = (0.0023 * eta * (CebC1 + CebC2) * C[i_CS]) / (1 + (C[i_C]/132.0) + (C[i_X]/0.029) + (C[i_G]/0.34) + (C[i_F]/10.0) + eps)
    r3 = (0.07 * eta * Cef[1] * C[i_C]) / (24.3 * (1 + (C[i_X]/201.0) + (C[i_G]/3.9) + (C[i_F]/10.0)) + C[i_C] + eps)
    r4 = (0.0087 * eta * CebX3 * C[i_XS]) / (1 + (C[i_C]/24.3) + (C[i_X]/201.0) + (C[i_G]/2.34) + (C[i_F]/10.0) + eps)
    r5 = 0.5 * r4

    pH_G_factor = np.exp(-((pH - 5.3887586428)**2) / (2 * (0.0096983961**2)))
    pH_X_factor = np.exp(-((pH - 5.3752378194)**2) / (2 * (0.0093149827**2)))
    
    monod_G = C[i_G] / (1.342 + C[i_G] + (C[i_G]**2)/4890.0 + eps)
    eth_inh_G = max(0.0, 1 - (C[i_Eth]/103.0)**1.42)
    tox_inh_G = (0.75/(0.75+C[i_F])) * (2.74/(2.74+C[i_ACT])) * (2.0/(2.0+C[i_HMF]))
    qG = (1/0.47) * (0.000318 * pH_G_factor) * C[i_Cell] * monod_G * eth_inh_G * tox_inh_G
    
    monod_X = C[i_X] / (3.4 + C[i_X] + (C[i_X]**2)/81.3 + eps)
    eth_inh_X = max(0.0, 1 - (C[i_Eth]/100.2)**0.608)
    tox_inh_X = (0.35/(0.35+C[i_F])) * (0.2/(0.2+C[i_ACT])) * (10.0/(10.0+C[i_HMF]))
    qX = (1/0.4) * (0.00083444 * pH_X_factor) * C[i_Cell] * monod_X * eth_inh_X * tox_inh_X

    qF = 4.6706E-5 * C[i_Cell] * (C[i_F] / (0.05 + C[i_F] + eps))
    qHMF = (8.7576E-5 * C[i_Cell] * (C[i_HMF] / (C[i_HMF] + 0.5 + eps))) * (0.25 / (0.25 + C[i_F] + eps))
    qACT = 1.2292E-5 * C[i_Cell] * (C[i_ACT] / (C[i_ACT] + 2.5 + eps))

    R = np.zeros(15)
    R[i_CS], R[i_XS], R[i_LS] = -r1-r2, -r4-r5, 0.0
    R[i_C], R[i_G], R[i_X] = r1-r3, r2+r3-qG, r4-qX
    R[i_F], R[i_Eth], R[i_HMF] = -qF, qG*0.47 + qX*0.4, -qHMF
    R[i_ACT], R[i_CO2], R[i_AC] = qHMF*0.23392-qACT, qG*0.47 + qX*0.4 + qACT*0.1, r5
    
    sugar_sum = C[i_G] + C[i_X] + eps
    R[i_Cell] = ( (C[i_G]/sugar_sum)*(qG - 2.6944E-5*C[i_Cell])*0.115 + 
                  (C[i_X]/sugar_sum)*(qX - 1.8611E-5*C[i_Cell])*0.162 )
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
        dc2, dm2 = ode_system(c + 0.5 * dt * dc1, m + 0.5 * dt * dm1, F_in, F_out, Cin, params)
        dc3, dm3 = ode_system(c + 0.5 * dt * dc2, m + 0.5 * dt * dm2, F_in, F_out, Cin, params)
        dc4, dm4 = ode_system(c + dt * dc3, m + dt * dm3, F_in, F_out, Cin, params)
        
        c += (dt / 6.0) * (dc1 + 2.0*dc2 + 2.0*dc3 + dc4)
        m += (dt / 6.0) * (dm1 + 2.0*dm2 + 2.0*dm3 + dm4)
        
        c = np.maximum(c, 1e-8) # Ensure concentrations don't become negative
        m = np.maximum(m, 1) # Ensure mass doesn't become negative
        
        if np.any(np.isnan(c)) or np.max(c) > 3000.0:
            return c, m, True 
            
    return c, m, False

class FermentationEnv:
    def __init__(self, n_reactors=3, Mmax=None, max_flow_LF=None, max_flow_C5=None):
        self.n_reactors = n_reactors
        self.max_stage_time = 150.0
        self.n_stage = 5
        
        # Updated State Dimension: 
        # [15 concentrations + 1 mass + 1 stage + 1 timer] * n_reactors 
        # + 1 (Storage Unit Mass) 
        # + 2 (Remaining LF and C5 stocks)
        self.stateDim = (18) * self.n_reactors + 3 
        
        self.actionDim = 4 * self.n_reactors # [stage_trigger, flow_lf, flow_c5, flow_reactor_out]
        self.max_flow_out_reac = 5000.0 / 3600.0  # Max outflow per reactor in kg/s
        
        # Resource Capacities
        self.initial_lf = 300000.0  # Total available LF in kg
        self.initial_c5 = 300000.0  # Total available C5 in kg
        
        # Central Storage Unit Config
        self.S_max = 400000.0        # Maximum capacity [kg]
        self.S_min = 5000.0          # Minimum threshold [kg]
        self.S_out_rate = 4000.0/3600.0     # Constant output rate [kg/s]
        self.S_initial = 350000.0    # Starting mass [kg]
        
        def array_expand(arr, default_value, size):
            if arr is None:
                return np.full(size, default_value, dtype=np.float64)
            arr = np.array(arr, dtype=np.float64)
            if arr.size > size:
                raise ValueError(f"Array length {arr.size} exceeds number of reactors {size}.")
            elif arr.size < size:
                padding = np.full(size - arr.size, default_value, dtype=np.float64)
                arr = np.concatenate([arr, padding])
            return arr

        # Initialize configuration as NumPy arrays
        self.Mmax = array_expand(Mmax, 220000.0, self.n_reactors)
        self.max_flow_LF = array_expand(max_flow_LF, (2487/3600), self.n_reactors)
        self.max_flow_C5 = array_expand(max_flow_C5, (628/3600), self.n_reactors)
        
        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        
        # Feed concentrations
        self.C_C5 = np.zeros(15)
        _C5_vals = {'CS':1.2, 'XS':0.5, 'LS':0.7, 'G':10.0, 'X':29.7, 'F':0.5, 'AC':4.1, 'ACT':0.1, 'HMF':0.3}
        for k, v in _C5_vals.items(): self.C_C5[self.idx[k]] = v
        
        self.C_LF = np.zeros(15)
        _LF_vals = {'CS':50.0, 'XS':1.0, 'LS':78.0, 'G':98.0, 'X':59.0, 'F':0.2, 'E':4.9, 'AC':16.0, 'ACT':0.1, 'HMF':0.1, 'Base':8.6}
        for k, v in _LF_vals.items(): self.C_LF[self.idx[k]] = v
        
        self.base_credits = np.array([10.0, 60.0, 120.0, 70.0, 2.0])
        self.time_step_duration = 3600.0
        self.n_inner_steps_unstable = 20 
        self.n_inner_steps_stable = 10    
        self.max_steps = 600
        self.params = np.zeros(1)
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
        # Initialize previous action for the smoothing penalty calculation
        self.prev_action = np.zeros(self.actionDim)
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
        current_base_credits = self.base_credits[self.current_stage].reshape(-1, 1)
        norm_credit_rem = (self.stage_credits.reshape(-1, 1) / current_base_credits)
        
        # 5. Normalize Central Storage Mass (S)
        # Scaled by the storage capacity of 400,000 kg
        norm_S = np.array([self.S_mass / self.S_max])
        
        # 6. Normalize Remaining Feedstock Stocks
        # Scaled by their respective initial total amounts
        norm_LF_stock = np.array([self.total_lf / self.initial_lf])
        norm_C5_stock = np.array([self.total_c5 / self.initial_c5])
        
        # --- Grouping Per Reactor ---
        # Each reactor block: [C(15), M(1), Stage(1), Credit(1)] = 18 elements
        reactor_states = np.hstack([norm_C, norm_M, norm_stage, norm_credit_rem])
        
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
    
    def check_feasibility(self, states_norm, actions_batch, tolerance=1.0):
        """
        Vectorized feasibility engine. Handles both 3D pretraining batches 
        and 1D/2D inference steps.
        """
        # 1. Shape Normalization: Ensure inputs are treated as [K, N, Dim]
        # K = Batch size (states), N = Sample size (actions)
        if states_norm.ndim == 1:
            states_norm = states_norm[np.newaxis, :] # [1, 57]
        
        if actions_batch.ndim == 1:
            # Standard PPO step: single action for a single state
            actions_batch = actions_batch[np.newaxis, np.newaxis, :] # [1, 1, 12]
        elif actions_batch.ndim == 2:
            # Batch of single actions per state
            actions_batch = actions_batch[:, np.newaxis, :] # [K, 1, 12]

        batch_k = actions_batch.shape[0]
        samples_n = actions_batch.shape[1]

        # 2. Action Reshaping and Scaling
        a = (np.clip(actions_batch, -1.0, 1.0) + 1.0) / 2.0
        a_reshaped = a.reshape(batch_k, samples_n, self.n_reactors, 4)
        
        # 3. State Extraction

        m_indices = np.array([15 + (i * 18) for i in range(self.n_reactors)])
        stage_indices = np.array([16 + (i * 18) for i in range(self.n_reactors)])
        
        
        current_m = (states_norm[:, m_indices] * self.Mmax)[:, np.newaxis, :]
        current_stages = np.round(states_norm[:, stage_indices] * 4.0).astype(int)
        current_stages = current_stages[:, np.newaxis, :]
        current_storage = (states_norm[:, -3] * self.S_max)[:, np.newaxis]
        current_lf_stock = (states_norm[:, -2] * self.initial_lf)[:, np.newaxis]
        current_c5_stock = (states_norm[:, -1] * self.initial_c5)[:, np.newaxis]
        
        # 4. Predicted Mass Flow
        f_in_lf = a_reshaped[:, :, :, 1] * self.max_flow_LF
        f_in_c5 = a_reshaped[:, :, :, 2] * self.max_flow_C5
        f_out_reac = a_reshaped[:, :, :, 3] * self.max_flow_out_reac
        
        #Violation logic: It shouldn't overflow max mass capacity
        m_next = current_m + (f_in_lf + f_in_c5 - f_out_reac) * self.time_step_duration
        
        # Violation logic: flow > 0 when it should be 0
        # Stage 0: ONLY LF (C5 and Out must be 0)
        v0_c5 = np.where(current_stages == 0, f_in_c5, 0.0)/self.max_flow_C5
        v0_out = np.where(current_stages == 0, f_out_reac, 0.0)/self.max_flow_out_reac

        # Stage 1: LF & C5 (Out must be 0)
        v1_out = np.where(current_stages == 1, f_out_reac, 0.0)/self.max_flow_out_reac
        # Stage 2: Batch (LF, C5, and Out must be 0)
        v2_lf = np.where(current_stages == 2, f_in_lf, 0.0)/self.max_flow_LF
        v2_c5 = np.where(current_stages == 2, f_in_c5, 0.0)/self.max_flow_C5
        v2_out = np.where(current_stages == 2, f_out_reac, 0.0)/self.max_flow_out_reac
        # Stage 3: Harvest (LF and C5 must be 0)
        v3_lf = np.where(current_stages == 3, f_in_lf, 0.0)/self.max_flow_LF
        v3_c5 = np.where(current_stages == 3, f_in_c5, 0.0)/self.max_flow_C5
        
        #Stage 4: Cleanup (LF, C5, and Out must be 0)
        v4_lf = np.where(current_stages == 4, f_in_lf, 0.0)/self.max_flow_LF
        v4_c5 = np.where(current_stages == 4, f_in_c5, 0.0)/self.max_flow_C5
        v4_out = np.where(current_stages == 4, f_out_reac, 0.0)/self.max_flow_out_reac

        req_lf_total = np.sum(f_in_lf * self.time_step_duration, axis=-1)
        req_c5_total = np.sum(f_in_c5 * self.time_step_duration, axis=-1)

        total_inflow_to_storage = np.sum(f_out_reac * self.time_step_duration, axis=-1)
        storage_next = current_storage + total_inflow_to_storage - (self.S_out_rate * self.time_step_duration)
        
        multipliers = (a_reshaped[:, :, :, 0] * 0.75) + 1.25
        v4_mult_err = np.where(current_stages == 4, np.abs(multipliers - 1.0), 0.0)
        
        # 5. Error Calculations 
        m_under_err = np.maximum(0, 10*tolerance - m_next) / self.Mmax
        m_over_err = np.maximum(0, m_next - (self.Mmax * tolerance)) / self.Mmax
        m_err = np.sum(m_under_err + m_over_err, axis=-1)
        f_err = np.sum(v0_c5 + v0_out + v1_out + v2_lf + v2_c5 + v2_out + v3_lf + v3_c5 + v4_lf + v4_c5 + v4_out + v4_mult_err, axis=-1)/(4 * self.n_reactors*tolerance)
        
        # Starvation is scaled by total initial capacity
        # Normalize by the requested amount to show the % of the demand that couldn't be met
        max_possible_req_c5 = self.max_flow_C5.sum() * self.time_step_duration
        max_possible_req_lf = self.max_flow_LF.sum() * self.time_step_duration
        lf_starve_err = np.maximum(0, req_lf_total - current_lf_stock) / (max_possible_req_lf + 1e-8)
        c5_starve_err = np.maximum(0, req_c5_total - current_c5_stock) / (max_possible_req_c5 + 1e-8)
        

        storage_under_err = np.maximum(0, self.S_min * tolerance - storage_next) / self.S_max
        storage_over_err = np.maximum(0, storage_next - self.S_max * tolerance) / self.S_max
        storage_deplete_err = storage_under_err + storage_over_err
        
        total_err = m_err + f_err + lf_starve_err + c5_starve_err + storage_deplete_err
        
        # 6. Scoring Output
        # Smooth exponential for pretraining gradients; binary-like for PPO step termination.
        g_score = np.exp(-10.0 * total_err).astype(np.float32)
        if batch_k == 1: # Only print during inference/training steps to avoid log spam
            print(f"M_err: {m_err.mean():.2f} | F_err: {f_err.mean():.2f} | Starve: {lf_starve_err.mean():.2f} | Storage: {storage_deplete_err.mean():.2f}")
        # If this is a single action check (Inference in main.py), return a hard binary flag.
        if batch_k == 1 and samples_n == 1:
            return 1.0 if g_score[0, 0] > 0.98 else 0.0
        
        return g_score # [K, N] array for Pretraining

    def generate_partial_states(self, batch_size):
        """
        High-speed vectorized state generation.
        Updated to support the normalized Time Credit Drain system.
        """
        # 1. Pre-allocate the matrix [batch_size, stateDim]
        states = np.zeros((batch_size, self.stateDim))
        
        # 2. Vectorized Reactor randomization for ALL reactors at once
        mass_ratios = np.random.uniform(0.1, 1.1, (batch_size, self.n_reactors)) 
        furfural = np.random.uniform(0.0, 4.5, (batch_size, self.n_reactors))
        glucose = np.random.uniform(0.0, 140.0, (batch_size, self.n_reactors))
        xylose = np.random.uniform(0.0, 140.0, (batch_size, self.n_reactors))
        
        # 3. Fill reactor blocks using slice assignment
        for i in range(self.n_reactors):
            base = i * 18
            states[:, base + 4] = glucose[:, i] / 200.0    # Normalized Glucose
            states[:, base + 5] = xylose[:, i] / 200.0     # Normalized Xylose
            states[:, base + 6] = furfural[:, i] / 200.0   # Normalized Furfural
            states[:, base + 15] = mass_ratios[:, i]       # Normalized Mass
            states[:, base + 9] = 1.47 / 100.0             # Fixed Biomass baseline
            
            # Randomize the stage (0 to 4)
            states[:, base + 16] = np.random.randint(0, 5, batch_size) / 4.0
            
            # NEW: Randomize Normalized Credit Remaining [0.0, 1.0]
            # This ensures the Feasibility Policy learns to handle the beginning, 
            # middle, and end of every stage.
            states[:, base + 17] = np.random.uniform(0.0, 1.0, batch_size)

        # 4. Fill Global Stocks (Randomized to ensure stock-out awareness)
        states[:, -3] = np.random.uniform(0.1, 1.0, batch_size) # Storage mass
        states[:, -2:] = np.random.beta(0.5, 0.5, (batch_size, 2)) # LF and C5 stocks
                
        return states.astype(np.float32)
        

    def step(self, action):
        # 1. Action Processing (Mapping raw outputs to physical values)
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        a_reshaped = a.reshape(self.n_reactors, 4)
        
        # Action[0] is the Time Multiplier m_t. Map [0, 1] -> [0.5, 2.0]
        multipliers = (a_reshaped[:, 0] * 1.5) + 0.5 
        
        total_reactor_outflow, total_harvested_eth = 0.0, 0.0

        # 2. Time Credit Drain & Stage Progress
        dt_hours = self.time_step_duration / 3600.0 
        
        for i in range(self.n_reactors):
            m_t = multipliers[i]
            
            # Enforce Multiplier = 1.0 for Cleanup (Stage 4) via environment override
            if self.current_stage[i] == 4:
                m_t = 1.0 
            
            self.stage_credits[i] -= m_t * dt_hours
            
            # Check for stage completion
            if self.stage_credits[i] <= 0:
                if self.current_stage[i] == 4:
                    self.current_stage[i] = 0
                    self._reset_single_reactor(i) # Credits reset to Stage 0 inside here
                else:
                    self.current_stage[i] += 1
                    self.stage_credits[i] = self.base_credits[self.current_stage[i]]

        # 3. Physics Execution (Flow restrictions removed; delegated to Feasibility Policy)
        current_n_steps = self.n_inner_steps_unstable if self.time_step_count < 20 else self.n_inner_steps_stable
        simulation_dt = self.time_step_duration / current_n_steps
        instability_detected = False

        for i in range(self.n_reactors):
            # Directly apply agent's requested flows
            f_in_lf = a_reshaped[i, 1] * self.max_flow_LF[i]
            f_in_c5 = a_reshaped[i, 2] * self.max_flow_C5[i]
            
            # Outflow: still mass-limited for numerical stability
            max_possible_f = max(0.0, (self.M[i] - 10.0) / self.time_step_duration)
            f_out_reac = min(a_reshaped[i, 3] * self.max_flow_out_reac, max_possible_f)
            
            total_harvested_eth += (f_out_reac * self.C[i, self.idx['Eth']]) * self.time_step_duration
            total_reactor_outflow += f_out_reac
            
            # Global Stock Depletion
            act_lf_mass = min(f_in_lf * self.time_step_duration, self.total_lf)
            act_c5_mass = min(f_in_c5 * self.time_step_duration, self.total_c5)
            self.total_lf -= act_lf_mass
            self.total_c5 -= act_c5_mass
            
            # Physical integration
            f_lf_act = act_lf_mass / self.time_step_duration
            f_c5_act = act_c5_mass / self.time_step_duration
            
            Cin = (f_c5_act * self.C_C5 + f_lf_act * self.C_LF) / (f_lf_act + f_c5_act) if (f_lf_act + f_c5_act) > 0 else np.zeros(15)

            c_new, m_new, unstable = integrate_rk4(self.C[i], self.M[i], (f_lf_act + f_c5_act), f_out_reac, Cin, self.params, simulation_dt, current_n_steps)
            self.C[i], self.M[i] = c_new, m_new
            if unstable: instability_detected = True

        # 4. Storage Update
        self.S_mass += (total_reactor_outflow * self.time_step_duration - self.S_out_rate * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)

        # 5. Reward Calculation
        is_feasible = self.check_feasibility(self.get_state_norm(), action)
        prod_reward = 20 * (total_harvested_eth / 1e6)
        alive_bonus = 0.1 if (is_feasible == 1.0 and not instability_detected) else 0.0

        # Track penalties for the 'info' return
        starvation_penalty = 0.0
        eff_penalty = 0.0
        for i in range(self.n_reactors):
            if self.total_lf <= 0 and a_reshaped[i, 1] > 0.01: starvation_penalty += 2.0 * a_reshaped[i, 1]
            if self.total_c5 <= 0 and a_reshaped[i, 2] > 0.01: starvation_penalty += 2.0 * a_reshaped[i, 2]
            if self.current_stage[i] == 3: eff_penalty += 0.05

        smoothing_penalty = 0.01 * np.mean(np.square(a_clipped - self.prev_action))
        self.prev_action = a_clipped.copy()

        total_reward = (prod_reward + alive_bonus) - (smoothing_penalty + eff_penalty + starvation_penalty)
        self.time_step_count += 1
        
        # 6. Termination and Extended Info (Matching original structure)
        done = (self.time_step_count >= self.max_steps or is_feasible == 0.0 or instability_detected)

        info = {
            "prod": prod_reward,
            "starvation": starvation_penalty,
            "eth_harvested": total_harvested_eth,
            "lf_remaining": self.total_lf,
            "c5_remaining": self.total_c5,
            "is_feasible": is_feasible
        }

        return self.get_state_norm(), total_reward, done, info