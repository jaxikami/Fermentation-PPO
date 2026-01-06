import numpy as np
import math
from numba import njit

@njit(fastmath=True)
def calculate_rates_numba(C, params):
    # Unpack Indices
    i_CS, i_XS, i_LS = 0, 1, 2
    i_C, i_G, i_X = 3, 4, 5
    i_F, i_E, i_AC = 6, 7, 8
    i_Cell, i_Eth, i_CO2 = 9, 10, 11
    i_ACT, i_HMF, i_Base = 12, 13, 14
    
    R = np.zeros(15)
    C_solids = C[i_CS] + C[i_XS] + C[i_LS]
    if C_solids < 1e-6: C_solids = 1e-6

    # Enzyme Adsorption/Kinetics (E1, E2, E3)
    # ... [Kinetics Logic] ...
    Ce_1 = params[23] * C[i_E]; k_1 = params[29]; max_ads_1 = params[26]
    b_1 = 1.0 + k_1 * C_solids * max_ads_1 - Ce_1 * k_1
    det_1 = b_1**2 + 4 * k_1 * Ce_1 
    Cef_1 = max(0.0, (-b_1 + np.sqrt(det_1)) / (2 * k_1))
    CebC_1 = (Ce_1 - Cef_1) * (C[i_CS] / C_solids)

    Ce_2 = params[24] * C[i_E]; k_2 = params[30]; max_ads_2 = params[27]
    b_2 = 1.0 + k_2 * C_solids * max_ads_2 - Ce_2 * k_2
    det_2 = b_2**2 + 4 * k_2 * Ce_2
    Cef_2 = max(0.0, (-b_2 + np.sqrt(det_2)) / (2 * k_2))
    CebC_2 = (Ce_2 - Cef_2) * (C[i_CS] / C_solids)

    Ce_3 = params[25] * C[i_E]; k_3 = params[31]; max_ads_3 = params[28]
    b_3 = 1.0 + k_3 * C_solids * max_ads_3 - Ce_3 * k_3
    det_3 = b_3**2 + 4 * k_3 * Ce_3
    Cef_3 = max(0.0, (-b_3 + np.sqrt(det_3)) / (2 * k_3))
    CebX_3 = (Ce_3 - Cef_3) * (C[i_XS] / C_solids)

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

    # Fermentation Rates
    term_inh_G = (1 - (C[i_Eth] / params[39])**params[40])
    term_tox_G = (params[51] / (params[51] + C[i_F])) * (params[52] / (params[52] + C[i_ACT])) * (params[53] / (params[53] + C[i_HMF]))
    q_G = (1 / params[41]) * (params[32] * C[i_Cell] * (C[i_G] / (params[37] + C[i_G] + (C[i_G]**2 / params[38])))) * term_inh_G * term_tox_G
    
    term_inh_X = (1 - (C[i_Eth] / params[46])**params[47])
    term_tox_X = (params[54] / (params[54] + C[i_F])) * (params[55] / (params[55] + C[i_ACT])) * (params[56] / (params[56] + C[i_HMF]))
    q_X = (1 / params[48]) * (params[33] * C[i_Cell] * (C[i_X] / (params[44] + C[i_X] + (C[i_X]**2 / params[45])))) * term_inh_X * term_tox_X

    q_F = params[34] * C[i_Cell] * (C[i_F] / (params[57] + C[i_F]))
    q_HMF = (params[35] * C[i_Cell] * (C[i_HMF] / (C[i_HMF] + params[59]))) * (params[58] / (params[58] + C[i_F]))
    q_ACT = params[36] * C[i_Cell] * (C[i_ACT] / (C[i_ACT] + params[60]))

    growth_on_G = (q_G - params[43] * C[i_Cell]) * params[42]
    growth_on_X = (q_X - params[50] * C[i_Cell]) * params[49]
    denom_growth = max(1e-6, C[i_G] + C[i_X])
    q_Cell = (C[i_G] * growth_on_G + C[i_X] * growth_on_X) / denom_growth

    R[i_CS], R[i_XS], R[i_LS], R[i_C] = -r1 - r2, -r4 - r5, 0.0, r1 - r3
    R[i_G], R[i_X], R[i_F], R[i_E], R[i_AC] = r2 + r3 - q_G, r4 - q_X, -q_F, 0.0, r5
    R[i_Eth] = q_G * params[41] + q_X * params[48]
    R[i_HMF], R[i_ACT] = -q_HMF, q_HMF * params[61] - q_ACT
    R[i_CO2] = q_G * params[63] + q_X * params[64] + q_ACT * params[62]
    R[i_Cell], R[i_Base] = q_Cell, 0.0
    return R

class FermentationEnv:
    def __init__(self, duration_mins=8400):
        self.T, self.pH, self.Mmax = 35 + 273.15, 5.37, 220000
        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.n_species = len(self.species_names)
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        self.max_flow_F = (2487/3600) * 5
        self.max_flow_C5 = (628/3600) * 5
        self.total_duration_seconds = duration_mins * 60
        self.time_step_duration, self.simulation_dt = 13680.0, 480.0
        self.n_inner_steps = int(self.time_step_duration / self.simulation_dt)
        self.max_steps = int(self.total_duration_seconds / self.time_step_duration)
        self.stateDim, self.actionDim = self.n_species + 1, 2
        self.params = self._init_params()
        self.arr_C_C5liquid = self._dict_to_arr({'CS': 1.2, 'XS': 0.5, 'LS': 0.7, 'G': 10, 'X': 29.7, 'F': 0.5, 'AC': 4.1, 'ACT': 0.1, 'HMF': 0.3})
        self.arr_C_liquified_fibers = self._dict_to_arr({'CS': 50, 'XS': 1, 'LS': 78, 'G': 98, 'X': 59, 'F': 0.2, 'E': 4.9, 'AC': 16, 'Base': 8.6, 'ACT': 0.1, 'HMF': 0.1})
        self.arr_C_base, self.arr_C_acid = np.zeros(15), np.zeros(15)
        self.arr_C_base[self.idx['Base']] = 270.0; self.arr_C_acid[self.idx['AC']] = 100.0
        self.reset()

    def _init_params(self):
        p = np.zeros(65)
        # Constants from provided script
        p[0:22] = [0.00034, 0.0014, 0.1007, 0.073, 10.0, 0.15, 0.0023, 132.0, 0.029, 0.34, 10.0, 0.07, 24.3, 201.0, 3.9, 10.0, 0.0087, 24.3, 201.0, 2.34, 10.0, 0.5]
        eta_pH = math.exp(-((self.pH - 5.178044612)**2) / (2 * ((1.088854751)**2)))
        p[22] = 1.0 * 0.3 * eta_pH 
        p[23:32] = [0.5, 0.3, 0.2, 0.015, 0.01, 0.01, 0.84, 0.1, 0.1]
        p[32] = 0.000318 * (math.exp(-(((self.pH - 5.3887)**2) / (2 * (0.00969**2)))))
        p[33] = 0.000834 * (math.exp(-(((self.pH - 5.3752)**2) / (2 * (0.00931**2)))))
        p[34:65] = [4.6706e-5, 8.7576e-5, 1.2292e-5, 1.342, 4890.0, 103.0, 1.42, 0.47, 0.115, 2.6944e-5, 3.4, 81.3, 100.2, 0.608, 0.4, 0.162, 1.8611e-5, 0.75, 2.74, 2.0, 0.35, 0.2, 10.0, 0.05, 0.25, 0.5, 2.5, 0.23392, 0.1, 0.47, 0.4]
        return p

    def _dict_to_arr(self, d):
        arr = np.zeros(self.n_species)
        for k, v in d.items(): arr[self.idx[k]] = v
        return arr

    def reset(self):
        self.time_step_count, self.done = 0, False
        self.M = 1e-8 + 147.0 + 2400.0
        self.C = (self.arr_C_liquified_fibers * 1e-8) / self.M
        self.C[self.idx['Cell']] = (1000.0 * 147.0) / self.M
        return self.get_state_norm()

    def get_state_norm(self):
        return np.concatenate(([np.clip(self.M/self.Mmax, 0, 1)], np.clip(self.C/1000.0, 0, 1))).astype(np.float32)

    def step(self, action):
        f_fib, f_c5 = (np.clip(action, -1, 1) + 1.0) / 2.0 * [self.max_flow_F, self.max_flow_C5]
        self.target_F_fibers, self.target_F_C5 = f_fib, f_c5
        fin = f_fib + f_c5
        cin = (f_c5 * self.arr_C_C5liquid + f_fib * self.arr_C_liquified_fibers) / fin if fin > 1e-6 else np.zeros(15)
        
        instability = False
        idx_G, idx_X, idx_Eth, idx_Cell = self.idx['G'], self.idx['X'], self.idx['Eth'], self.idx['Cell']
        
        for _ in range(self.n_inner_steps):
            if self.M < 1e-6: break
            R = calculate_rates_numba(self.C, self.params)
            d_reac = R * self.simulation_dt
            # Flux Limiter
            for i, y_e, y_c in [(idx_G, 0.47, 0.115), (idx_X, 0.40, 0.162)]:
                if self.C[i] + d_reac[i] < 0:
                    exc = -(self.C[i] + d_reac[i])
                    d_reac[i] += exc; d_reac[idx_Eth] -= exc * y_e; d_reac[idx_Cell] -= exc * y_c
            
            self.C += d_reac + (fin * (cin - self.C)) / self.M * self.simulation_dt
            self.M = np.clip(self.M + fin * self.simulation_dt, 0, self.Mmax)
            self.C = np.maximum(self.C, 0.0)
            if np.any(np.isnan(self.C)) or np.max(self.C) > 2000.0:
                instability = True; break

        self.time_step_count += 1
        self.done = self.time_step_count >= self.max_steps
        reward = -2.0 if instability else (min((self.C[idx_Eth]*self.M)/1000.0, 13500.0)/13500.0 if self.done else 0.0)
        if instability: self.done = True
        return self.get_state_norm(), reward, self.done