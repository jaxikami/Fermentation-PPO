import numpy as np
import math
from numba import njit

@njit(fastmath=True)
def calculate_rates_numba(C, params):
    """
    Calculates reaction rates using kinetics from BaseScript.py.
    Includes safety eps to prevent ZeroDivisionError during RL exploration.
    """
    # Indices for Species (j) mapped from BaseScript.j
    i_CS, i_XS, i_LS = 0, 1, 2
    i_C, i_G, i_X = 3, 4, 5
    i_F, i_E, i_AC = 6, 7, 8
    i_Cell, i_Eth, i_CO2 = 9, 10, 11
    i_ACT, i_HMF = 12, 13
    
    R = np.zeros(15)
    eps = 1e-10 # Universal safety floor for divisions

    # --- ENZYME EQUILIBRIUM (Adsorption) ---
    # C_solid = CS + XS + LS
    C_solid = max(C[i_CS] + C[i_XS] + C[i_LS], eps)
    
    # Solve for Free (Cef) and Bound (Ceb) enzymes 1, 2, 3
    # Quadratic: (k_ads)Cef^2 + (1 - alpha*E*k_ads + C_solid*max_ads*k_ads)Cef - alpha*E = 0
    Cef = np.zeros(4) 
    Ceb = np.zeros(4)
    
    for e in range(1, 4):
        alpha = params[24 + (e-1)] # alpha_enzymes
        m_ads = params[27 + (e-1)] # max_ads_enz
        k_ads = params[30 + (e-1)] # k_ads
        E_tot = alpha * C[i_E]
        
        a_q = k_ads
        b_q = 1.0 - E_tot * k_ads + C_solid * m_ads * k_ads
        c_q = -E_tot
        
        det = max(b_q**2 - 4 * a_q * c_q, 0.0)
        Cef[e] = (-b_q + np.sqrt(det)) / (2 * a_q + eps)
        Ceb[e] = max(0.0, E_tot - Cef[e])

    # --- EFFICIENCY & PH ---
    pH = params[60] # Supervisory control pH
    # Gaussian pH dependency
    eta_pH = np.exp(-((pH - 5.178044612)**2) / (2 * (1.088854751**2)))
    eta = params[22] * params[23] * eta_pH # eta_T * eta_severity * eta_pH

    # --- ENZYMATIC REACTION RATES ---
    # CebC[t,e] = Ceb[t,e] * CS / C_solid
    CebC_1 = Ceb[1] * C[i_CS] / C_solid
    CebC_2 = Ceb[2] * C[i_CS] / C_solid
    CebX_3 = Ceb[3] * C[i_XS] / C_solid

    # r1: CS -> C 
    r1_denom = 1 + (C[i_C]/params[1]) + (C[i_X]/params[2]) + (C[i_G]/params[3]) + (C[i_F]/params[4]) + (C[i_Eth]/params[5])
    r1 = (params[0] * eta * CebC_1 * C[i_CS]) / (r1_denom + eps)

    # r2: CS -> G
    r2_denom = 1 + (C[i_C]/params[7]) + (C[i_X]/params[8]) + (C[i_G]/params[9]) + (C[i_F]/params[10])
    r2 = (params[6] * eta * (CebC_1 + CebC_2) * C[i_CS]) / (r2_denom + eps)

    # r3: C -> G 
    r3_denom = params[12] * (1 + (C[i_X]/params[13]) + (C[i_G]/params[14]) + (C[i_F]/params[15])) + C[i_C]
    r3 = (params[11] * eta * Cef[2] * C[i_C]) / (r3_denom + eps)

    # r4: XS -> X 
    r4_denom = 1 + (C[i_C]/params[17]) + (C[i_X]/params[18]) + (C[i_G]/params[19]) + (C[i_F]/params[20])
    r4 = (params[16] * eta * CebX_3 * C[i_XS]) / (r4_denom + eps)

    # r5: XS -> AC 
    r5 = params[21] * r4

    # --- FERMENTATION RATES (q) ---
    q = np.zeros(15)
    
    # Glucose uptake
    pH_G = params[33] * np.exp(-((pH - params[34])**2) / (2 * (params[35]**2 + eps)))
    monod_G = C[i_G] / (params[37] + C[i_G] + (C[i_G]**2)/(params[38] + eps) + eps)
    eth_inh_G = max(0, 1 - ((C[i_Eth] + eps) / params[39])**params[40])
    tox_G = (params[41]/(params[41]+C[i_F]+eps)) * (params[42]/(params[42]+C[i_ACT]+eps)) * (params[43]/(params[43]+C[i_HMF]+eps))
    q[i_G] = (1/params[44]) * params[45] * pH_G * C[i_Cell] * monod_G * eth_inh_G * tox_G

    # Xylose uptake
    pH_X = params[50] * np.exp(-((pH - params[51])**2) / (2 * (params[52]**2 + eps)))
    monod_X = C[i_X] / (params[53] + C[i_X] + (C[i_X]**2)/(params[54] + eps) + eps)
    eth_inh_X = max(0, 1 - ((C[i_Eth] + eps) / params[55])**params[56])
    tox_X = (params[57]/(params[57]+C[i_F]+eps)) * (params[58]/(params[58]+C[i_ACT]+eps)) * (params[59]/(params[59]+C[i_HMF]+eps))
    q[i_X] = (1/params[61]) * params[62] * pH_X * C[i_Cell] * monod_X * eth_inh_X * tox_X

    # Inhibitor Uptake
    q[i_F] = params[63] * C[i_Cell] * C[i_F] / (params[64] + C[i_F] + eps)
    q[i_HMF] = params[65] * C[i_Cell] * C[i_HMF] / (C[i_HMF] + params[66] + eps) * (params[67]/(params[67] + C[i_F] + eps))
    q[i_ACT] = params[68] * C[i_Cell] * C[i_ACT] / (C[i_ACT] + params[69] + eps)

    # Cell growth
    growth_G = (q[i_G] - params[70] * C[i_Cell]) * params[71] # m_G, Y_Cell_G
    growth_X = (q[i_X] - params[72] * C[i_Cell]) * params[73] # m_X, Y_Cell_X
    q[i_Cell] = (C[i_G] * growth_G + C[i_X] * growth_X) / (C[i_G] + C[i_X] + eps)

    # --- NET REACTION RATES (R) ---
    R[i_CS] = -r1 - r2
    R[i_XS] = -r4 - r5
    R[i_C] = r1 - r3
    R[i_G] = r2 + r3 - q[i_G]
    R[i_X] = r4 - q[i_X]
    R[i_F] = -q[i_F]
    R[i_AC] = r5
    R[i_Eth] = q[i_G] * params[44] + q[i_X] * params[61]
    R[i_ACT] = q[i_HMF] * params[74] - q[i_ACT]
    R[i_HMF] = -q[i_HMF]
    R[i_CO2] = q[i_G] * params[75] + q[i_X] * params[76] + q[i_ACT] * params[77]
    R[i_Cell] = q[i_Cell]

    return R

class FermentationEnv:
    def __init__(self, duration_mins=9000):
        # --- UNIT HETEROGENEITY ---
        self.Mmax_1 = 220000 # Reactor 1 capacity [cite: 94]
        self.Mmax_2 = 150000 # Reactor 2 reduced capacity
        
        self.max_flow_LF_1 = 2487*(1/3600) * 2 #
        self.max_flow_C5_1 = 628*(1/3600) * 2  #
        
        self.max_flow_LF_2 = self.max_flow_LF_1 * 0.8
        self.max_flow_C5_2 = self.max_flow_C5_1 * 0.8

        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.n_species = len(self.species_names)
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        
        self.time_step_duration = 13680.0 
        self.simulation_dt = 480.0 
        self.n_inner_steps = int(self.time_step_duration / self.simulation_dt)
        self.max_steps = int((duration_mins * 60) / self.time_step_duration)

        self.stateDim = (self.n_species + 1) * 2 + 1
        self.actionDim = 4
        self.eps = 1e-12

        self.params = np.zeros(100)
        self._initialize_params_from_basescript()
        self._setup_feed_streams()

    def _initialize_params_from_basescript(self):
        p = self.params
        # Kinetic Constants
        p[0:6] = [0.00034, 0.0014, 0.1007, 0.073, 10, 0.15] # r1
        p[6:11] = [0.0023, 132, 0.029, 0.34, 10] # r2
        p[11:16] = [0.07, 24.3, 201, 3.9, 10] # r3
        p[16:21] = [0.0087, 24.3, 201, 2.34, 10] # r4
        p[21] = 0.5 # Beta_r5
        p[22], p[23] = 0.3, 1.0 # eta_T, eta_severity
        
        # Enzyme Equilibrium
        p[24:27] = [0.5, 0.3, 0.2] # alpha
        p[27:30] = [0.015, 0.01, 0.01] # max_ads
        p[30:33] = [0.84, 0.1, 0.1] # k_ads
        
        # Fermentation G
        p[33:36] = [1, 5.3887, 0.0096] # K0G, K1G, K2G
        p[37], p[38] = 1.342, 4890 # KSP, KIP
        p[39], p[40] = 103, 1.42 # PMP, gamma
        p[41:44] = [0.75, 2.74, 2] # Tox inhibitors
        p[44], p[45] = 0.47, 0.000318 # Y_Eth, qmax
        
        # Fermentation X
        p[50:53] = [1, 5.3752, 0.0093] # K0X, K1X, K2X
        p[53:57] = [3.4, 81.3, 100.2, 0.608] # KSP, KIP, PMP, gamma
        p[57:60] = [0.35, 0.2, 10] # Tox inhibitors
        p[61], p[62] = 0.4, 0.000834 # Y_Eth, qmax
        
        # Others
        p[63:65] = [4.6706e-5, 0.05] # F
        p[65:68] = [8.7576e-5, 0.5, 0.25] # HMF
        p[68:70] = [1.2292e-5, 2.5] # ACT
        p[70:74] = [2.6944e-5, 0.115, 1.8611e-5, 0.162] # Growth
        p[74:78] = [0.23392, 0.47, 0.4, 0.1] # Yields
        p[60] = 5.39 # pH supervisory

    def _setup_feed_streams(self):
        self.C_C5 = np.zeros(self.n_species)
        self.C_C5[[0,1,2,4,5,6,8,12,13]] = [1.2, 0.5, 0.7, 10, 29.7, 0.5, 4.1, 0.1, 0.3] #
        self.C_LF = np.zeros(self.n_species)
        self.C_LF[[0,1,2,4,5,6,7,8,12,13]] = [50, 1, 78, 98, 59, 0.2, 4.9, 16, 0.1, 0.1] #

    def reset(self):
        self.time_step_count = 0
        self.done = False
        self.total_raw_material = 0.0
        # M0 = M0_fibers + M0_water + M0_yeast
        M0 = 1e-8 + 2400 + 147 
        self.M1 = self.M2 = M0
        self.C1 = self.C2 = np.zeros(self.n_species)
        # C0[Cell] = (1000*yeast)/M0
        self.C1[self.idx['Cell']] = (1000 * 147) / (self.M1 + self.eps)
        self.C2[self.idx['Cell']] = self.C1[self.idx['Cell']]
        return self.get_state_norm()

    def step(self, action):
        action = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        flows = [
            (action[0] * self.max_flow_LF_1, action[1] * self.max_flow_C5_1),
            (action[2] * self.max_flow_LF_2, action[3] * self.max_flow_C5_2)
        ]

        step_material = 0.0
        for i in range(2):
            m, c, m_max = (self.M1, self.C1, self.Mmax_1) if i == 0 else (self.M2, self.C2, self.Mmax_2)
            f_lf, f_c5 = flows[i]
            F_tot = f_lf + f_c5
            step_material += F_tot * self.time_step_duration
            Cin = (f_c5 * self.C_C5 + f_lf * self.C_LF) / (F_tot + self.eps)

            for _ in range(self.n_inner_steps):
                R = calculate_rates_numba(c, self.params)
                # dCdt = final_time/M * (F*(Cin - C) + M*R)
                c += ((F_tot * (Cin - c)) / (m + self.eps) + R) * self.simulation_dt
                m += F_tot * self.simulation_dt
                c = np.maximum(c, 0.0)
                m = np.clip(m, 0, m_max)

            if i == 0: self.M1, self.C1 = m, c
            else: self.M2, self.C2 = m, c

        self.total_raw_material += step_material
        self.time_step_count += 1
        self.done = self.time_step_count >= self.max_steps
        
        eth_kg = (self.C1[self.idx['Eth']] * self.M1 + self.C2[self.idx['Eth']] * self.M2) / 1000.0
        reward = (eth_kg - (self.total_raw_material / 1000.0) * 0.1) / 20000.0
        return self.get_state_norm(), reward, self.done

    def get_state_norm(self):
        n1 = np.concatenate(([self.M1/self.Mmax_1], self.C1/1000.0))
        n2 = np.concatenate(([self.M2/self.Mmax_2], self.C2/1000.0))
        tp = [self.time_step_count / self.max_steps]
        return np.concatenate((n1, n2, tp)).astype(np.float32)