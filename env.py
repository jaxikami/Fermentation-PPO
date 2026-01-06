import numpy as np
import math
from numba import njit


@njit(fastmath=True)
def calculate_rates_numba(C, params):
    """
    Calculates the reaction rates for the fermentation process.
    Optimized with Numba for high-speed simulation.
    """
    # Unpack Indices
    i_CS, i_XS, i_LS = 0, 1, 2
    i_C, i_G, i_X = 3, 4, 5
    i_F, i_E, i_AC = 6, 7, 8
    i_Cell, i_Eth, i_CO2 = 9, 10, 11
    i_ACT, i_HMF, i_Base = 12, 13, 14
    
    R = np.zeros(15)

    C_solids = C[i_CS] + C[i_XS] + C[i_LS]
    if C_solids < 1e-6: C_solids = 1e-6

    # Enzyme Adsorption/Kinetics (Simplified Langmuir-style)
    # Enzyme 1
    Ce_1 = params[23] * C[i_E]
    k_1 = params[29]
    max_ads_1 = params[26]
    b_1 = 1.0 + k_1 * C_solids * max_ads_1 - Ce_1 * k_1
    det_1 = b_1**2 + 4 * k_1 * Ce_1 
    Cef_1 = max(0.0, (-b_1 + np.sqrt(det_1)) / (2 * k_1))
    if Cef_1 > Ce_1: Cef_1 = Ce_1
    Ceb_1 = Ce_1 - Cef_1
    CebC_1 = Ceb_1 * (C[i_CS] / C_solids)

    # Enzyme 2
    Ce_2 = params[24] * C[i_E]
    k_2 = params[30]
    max_ads_2 = params[27]
    b_2 = 1.0 + k_2 * C_solids * max_ads_2 - Ce_2 * k_2
    det_2 = b_2**2 + 4 * k_2 * Ce_2
    Cef_2 = max(0.0, (-b_2 + np.sqrt(det_2)) / (2 * k_2))
    if Cef_2 > Ce_2: Cef_2 = Ce_2
    Ceb_2 = Ce_2 - Cef_2
    CebC_2 = Ceb_2 * (C[i_CS] / C_solids)

    # Enzyme 3
    Ce_3 = params[25] * C[i_E]
    k_3 = params[31]
    max_ads_3 = params[28]
    b_3 = 1.0 + k_3 * C_solids * max_ads_3 - Ce_3 * k_3
    det_3 = b_3**2 + 4 * k_3 * Ce_3
    Cef_3 = max(0.0, (-b_3 + np.sqrt(det_3)) / (2 * k_3))
    if Cef_3 > Ce_3: Cef_3 = Ce_3
    Ceb_3 = Ce_3 - Cef_3
    CebX_3 = Ceb_3 * (C[i_XS] / C_solids)

    eta = params[22]

    # Hydrolysis Rates
    denom_r1 = (1 + (C[i_C]/params[1]) + (C[i_X]/params[2]) + (C[i_G]/params[3]) + (C[i_F]/params[4]) + (C[i_Eth]/params[5]))
    r1 = (params[0] * eta * CebC_1 * C[i_CS]) / denom_r1

    denom_r2 = (1 + (C[i_C]/params[7]) + (C[i_X]/params[8]) + (C[i_G]/params[9]) + (C[i_F]/params[10]))
    r2 = (params[6] * eta * (CebC_1 + CebC_2) * C[i_CS]) / denom_r2

    denom_r3 = (params[12] * (1 + (C[i_X]/params[13]) + (C[i_G]/params[14]) + (C[i_F]/params[15])) + C[i_C])
    r3 = (params[11] * eta * Cef_2 * C[i_C]) / denom_r3

    denom_r4 = (1 + (C[i_C]/params[17]) + (C[i_X]/params[18]) + (C[i_G]/params[19]) + (C[i_F]/params[20]))
    r4 = (params[16] * eta * CebX_3 * C[i_XS]) / denom_r4

    r5 = params[21] * r4

    # Fermentation Rates (Inhibition and Toxicity)
    term_inh_G = (1 - (C[i_Eth] / params[39])**params[40])
    term_tox_G = (params[51] / (params[51] + C[i_F])) * (params[52] / (params[52] + C[i_ACT])) * (params[53] / (params[53] + C[i_HMF]))
    q_G = (1 / params[41]) * (params[32] * C[i_Cell] * (C[i_G] / (params[37] + C[i_G] + (C[i_G]**2 / params[38])))) * term_inh_G * term_tox_G
    if np.isnan(q_G): q_G = 0.0

    term_inh_X = (1 - (C[i_Eth] / params[46])**params[47])
    term_tox_X = (params[54] / (params[54] + C[i_F])) * (params[55] / (params[55] + C[i_ACT])) * (params[56] / (params[56] + C[i_HMF]))
    q_X = (1 / params[48]) * (params[33] * C[i_Cell] * (C[i_X] / (params[44] + C[i_X] + (C[i_X]**2 / params[45])))) * term_inh_X * term_tox_X
    if np.isnan(q_X): q_X = 0.0

    q_F = params[34] * C[i_Cell] * (C[i_F] / (params[57] + C[i_F]))
    q_HMF = (params[35] * C[i_Cell] * (C[i_HMF] / (C[i_HMF] + params[59]))) * (params[58] / (params[58] + C[i_F]))
    q_ACT = params[36] * C[i_Cell] * (C[i_ACT] / (C[i_ACT] + params[60]))

    growth_on_G = (q_G - params[43] * C[i_Cell]) * params[42]
    growth_on_X = (q_X - params[50] * C[i_Cell]) * params[49]
    denom_growth = C[i_G] + C[i_X]
    if denom_growth < 1e-6: denom_growth = 1e-6
    q_Cell = (C[i_G] * growth_on_G + C[i_X] * growth_on_X) / denom_growth

    R[i_CS] = -r1 - r2
    R[i_XS] = -r4 - r5
    R[i_LS] = 0.0
    R[i_C] = r1 - r3
    R[i_G] = r2 + r3 - q_G
    R[i_X] = r4 - q_X
    R[i_F] = -q_F
    R[i_E] = 0.0
    R[i_AC] = r5
    R[i_Eth] = q_G * params[41] + q_X * params[48]
    R[i_HMF] = -q_HMF
    R[i_ACT] = q_HMF * params[61] - q_ACT
    R[i_CO2] = q_G * params[63] + q_X * params[64] + q_ACT * params[62]
    R[i_Cell] = q_Cell
    R[i_Base] = 0.0
    
    return R

class FermentationEnv:
    def __init__(self, duration_mins=8400): 
        self.T = 35 + 273.15
        self.pH = 5.37
        self.Mmax = 220000

        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.n_species = len(self.species_names)
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        
        # Scaling flow rates
        self.max_flow_F = (2487 * (1/60) * (1/60)) * 5
        self.max_flow_C5 = (628 * (1/60) * (1/60)) * 5

        self.total_duration_seconds = duration_mins * 60
        self.time_step_duration = 13680.0 
        self.simulation_dt = 480.0 
        self.n_inner_steps = int(self.time_step_duration / self.simulation_dt)
        self.max_steps = int(self.total_duration_seconds / self.time_step_duration)

        self.stateDim = self.n_species + 1
        self.actionDim = 2

        # Initialize Parameters
        self.params = np.zeros(65, dtype=np.float64)
        self._initialize_params()

        # Input streams
        self._setup_feed_streams()

        self.M = 0.0
        self.C = np.zeros(self.n_species)
        self.time_step_count = 0
        self.done = False
        
        # JIT Warming
        _dummy_C = np.ones(15, dtype=np.float64)
        _ = calculate_rates_numba(_dummy_C, self.params)

    def _initialize_params(self):
        # Kinetic constants and inhibition parameters
        self.params[0] = 0.00034; self.params[1] = 0.0014; self.params[2] = 0.1007
        self.params[3] = 0.073; self.params[4] = 10.0; self.params[5] = 0.15
        self.params[6] = 0.0023; self.params[7] = 132.0; self.params[8] = 0.029
        self.params[9] = 0.34; self.params[10] = 10.0
        self.params[11] = 0.07; self.params[12] = 24.3; self.params[13] = 201.0
        self.params[14] = 3.9; self.params[15] = 10.0
        self.params[16] = 0.0087; self.params[17] = 24.3; self.params[18] = 201.0
        self.params[19] = 2.34; self.params[20] = 10.0
        self.params[21] = 0.5 
        
        eta_T = 0.3
        eta_severity = 1.0
        eta_pH = math.exp(-((self.pH - 5.178044612)**2) / (2 * ((1.088854751)**2)))
        self.params[22] = eta_severity * eta_T * eta_pH 
        
        self.params[23] = 0.5; self.params[24] = 0.3; self.params[25] = 0.2 
        self.params[26] = 0.015; self.params[27] = 0.01; self.params[28] = 0.01 
        self.params[29] = 0.84; self.params[30] = 0.1; self.params[31] = 0.1 
        
        K0G = 1; K1G = 5.388758642823563; K2G = 0.009698396119741
        K0X = 1; K1X = 5.375237819425663; K2X = 0.009314982725521
        qmax_G = 0.000318; qmax_X = 0.00083444
        
        self.params[32] = qmax_G * (K0G * math.exp(-(((self.pH - K1G)**2) / (2 * (K2G**2))))) 
        self.params[33] = qmax_X * (K0X * math.exp(-(((self.pH - K1X)**2) / (2 * (K2X**2))))) 
        self.params[34] = 4.6706E-5 
        self.params[35] = 8.7576E-5 
        self.params[36] = 1.2292E-5 
        
        self.params[37] = 1.342; self.params[38] = 4890.0; self.params[39] = 103.0
        self.params[40] = 1.42; self.params[41] = 0.47; self.params[42] = 0.115
        self.params[43] = 2.6944E-5
        self.params[44] = 3.4; self.params[45] = 81.3; self.params[46] = 100.2
        self.params[47] = 0.608; self.params[48] = 0.4; self.params[49] = 0.162
        self.params[50] = 1.8611E-5
        
        self.params[51] = 0.75; self.params[52] = 2.74; self.params[53] = 2.0
        self.params[54] = 0.35; self.params[55] = 0.2; self.params[56] = 10.0
        self.params[57] = 0.05; self.params[58] = 0.25; self.params[59] = 0.5
        self.params[60] = 2.5
        
        self.params[61] = 0.23392; self.params[62] = 0.1; self.params[63] = 0.47; self.params[64] = 0.4

    def _setup_feed_streams(self):
        def dict_to_arr(d):
            arr = np.zeros(self.n_species)
            for k, v in d.items():
                if k in self.idx: arr[self.idx[k]] = v
            return arr

        raw_C_C5liquid = {
            'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'C': 0, 'G': 10, 'X': 29.7,
            'F': 0.5, 'E': 0, 'AC': 4.1, 'Cell': 0, 'Eth': 0, 'CO2': 0,
            'ACT': 0.1, 'HMF': 0.3, 'Base': 0
        }
        self.arr_C_C5liquid = dict_to_arr(raw_C_C5liquid)

        raw_C_liquified_fibers = {
            'CS': 50, 'XS': 1, 'LS': 78, 'C': 0, 'G': 98, 'X': 59,
            'F': 0.2, 'E': 4.9, 'AC': 16, 'Cell': 0, 'Eth': 0, 'CO2': 0,
            'ACT': 0.1, 'HMF': 0.1, 'Base': 8.6
        }
        self.arr_C_liquified_fibers = dict_to_arr(raw_C_liquified_fibers)

        self.arr_C_base = np.zeros(self.n_species)
        self.arr_C_base[self.idx['Base']] = 270.0
        self.arr_C_acid = np.zeros(self.n_species)
        self.arr_C_acid[self.idx['AC']] = 100.0

    def _clip_state(self):
        self.M = np.clip(self.M, 0, self.Mmax)
        self.C = np.maximum(self.C, 0.0)

    def get_state_norm(self):
        norm_M = np.clip(self.M / self.Mmax, 0, 1)
        norm_C = np.clip(self.C / 1000.0, 0, 1)
        state_vec = np.concatenate(([norm_M], norm_C))
        return state_vec.astype(np.float32)

    def reset(self):
        self.time_step_count = 0
        self.done = False
        M0_fibers = 1e-8
        M0_yeast = 147.0
        M0_water = 2400.0
        self.M = M0_fibers + M0_yeast + M0_water
        self.C = np.zeros(self.n_species)
        self.C += (self.arr_C_liquified_fibers * M0_fibers) / self.M
        self.C[self.idx['Cell']] = (1000.0 * M0_yeast) / self.M
        self._clip_state()
        return self.get_state_norm()

    def step(self, action):
        if hasattr(action, 'detach'): 
            action = action.detach().cpu().numpy()
        action = np.asarray(action).flatten()
        act_fibers = np.clip(action[0], -1.0, 1.0)
        act_c5     = np.clip(action[1], -1.0, 1.0)
        self.target_F_fibers = (act_fibers + 1.0) / 2.0 * self.max_flow_F
        self.target_F_C5     = (act_c5 + 1.0) / 2.0 * self.max_flow_C5

        F_liquified_fibers = self.target_F_fibers
        F_C5liquid = self.target_F_C5
        F_base = 0.0
        F_acid = 0.0

        Fin = F_liquified_fibers + F_C5liquid + F_base + F_acid
        Cin = np.zeros(self.n_species)
        if Fin > 1e-6:
            mass_flow_in = (F_C5liquid * self.arr_C_C5liquid +
                            F_liquified_fibers * self.arr_C_liquified_fibers +
                            F_base * self.arr_C_base +
                            F_acid * self.arr_C_acid)
            Cin = mass_flow_in / Fin

        current_M = self.M
        current_C = self.C.copy()
        instability_detected = False

        # Internal Indices for Euler loop
        idx_G, idx_X, idx_Eth, idx_Cell = self.idx['G'], self.idx['X'], self.idx['Eth'], self.idx['Cell']
        Y_Eth_G, Y_Eth_X, Y_Cell_G, Y_Cell_X = 0.47, 0.40, 0.115, 0.162

        for _ in range(self.n_inner_steps):
            if current_M < 1e-6: break
            
            R = calculate_rates_numba(current_C, self.params)
            reaction_change = R * self.simulation_dt
            
            # --- FLUX LIMITER ---
            if current_C[idx_G] + reaction_change[idx_G] < 0:
                excess_G = -(current_C[idx_G] + reaction_change[idx_G])
                reaction_change[idx_G] += excess_G
                reaction_change[idx_Eth] -= excess_G * Y_Eth_G
                reaction_change[idx_Cell] -= excess_G * Y_Cell_G

            if current_C[idx_X] + reaction_change[idx_X] < 0:
                excess_X = -(current_C[idx_X] + reaction_change[idx_X])
                reaction_change[idx_X] += excess_X
                reaction_change[idx_Eth] -= excess_X * Y_Eth_X
                reaction_change[idx_Cell] -= excess_X * Y_Cell_X
            
            flow_change = (Fin * (Cin - current_C)) / current_M * self.simulation_dt
            current_C += reaction_change + flow_change
            current_M += Fin * self.simulation_dt
            
            # --- SAFETY CLAMP ---
            current_C = np.maximum(current_C, 0.0)
            if current_C[idx_Eth] > 100.0: current_C[idx_Eth] = 100.0
            
            if np.any(np.isnan(current_C)) or np.any(np.isinf(current_C)) or np.max(current_C) > 2000.0:
                instability_detected = True
                break
            
            current_M = np.clip(current_M, 0, self.Mmax)

        self.M, self.C = current_M, current_C
        self._clip_state()

        self.time_step_count += 1
        self.done = self.time_step_count >= self.max_steps

        # Reward Calculation
        reward = 0.0
        if instability_detected:
            self.done = True
            reward = -2.0 
        elif self.done:
            final_eth_mass_kg = (self.C[idx_Eth] * self.M) / 1000.0
            reward = min(final_eth_mass_kg, 13500.0) / 13500.0
        
        return self.get_state_norm(), reward, self.done