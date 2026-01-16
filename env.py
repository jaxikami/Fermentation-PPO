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
def ode_system(C, M, F_tot, Cin, params):
    R = calculate_rates_numba(C, params)
    dCdt = (F_tot * (Cin - C)) / (M + 1e-8) + R
    dMdt = F_tot 
    return dCdt, dMdt

# --- NEW: JIT-COMPILED INTEGRATION LOOP ---
@njit
def integrate_rk4(c_init, m_init, F_tot, Cin, params, dt, n_steps):
    """Performs RK4 integration for n_steps."""
    c = c_init.copy()
    m = m_init
    
    for _ in range(n_steps):
        dc1, dm1 = ode_system(c, m, F_tot, Cin, params)
        dc2, dm2 = ode_system(c + 0.5 * dt * dc1, m + 0.5 * dt * dm1, F_tot, Cin, params)
        dc3, dm3 = ode_system(c + 0.5 * dt * dc2, m + 0.5 * dt * dm2, F_tot, Cin, params)
        dc4, dm4 = ode_system(c + dt * dc3, m + dt * dm3, F_tot, Cin, params)
        c += (dt / 6.0) * (dc1 + 2.0*dc2 + 2.0*dc3 + dc4)
        m += (dt / 6.0) * (dm1 + 2.0*dm2 + 2.0*dm3 + dm4)
        c = np.maximum(c, 0.0)
        if np.any(np.isnan(c)) or np.max(c) > 2000.0:
            return c, m, True 
            
    return c, m, False

class FermentationEnv:
    def __init__(self):
        # (Same constants as before)
        self.Mmax_1 = 220000.0
        self.Mmax_2 = 220000.0
        self.max_flow_LF_1 = (2487/3600) * 4
        self.max_flow_C5_1 = (628/3600) * 4
        self.max_flow_LF_2 = self.max_flow_LF_1 / 6
        self.max_flow_C5_2 = self.max_flow_C5_1 / 6

        self.species_names = ['CS', 'XS', 'LS','C','G', 'X', 'F', 'E','AC','Cell','Eth','CO2','ACT','HMF','Base']
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        
        self.C_C5 = np.zeros(15)
        _C5_vals = {'CS':1.2, 'XS':0.5, 'LS':0.7, 'G':10.0, 'X':29.7, 'F':0.5, 'AC':4.1, 'ACT':0.1, 'HMF':0.3}
        for k, v in _C5_vals.items(): self.C_C5[self.idx[k]] = v
        
        self.C_LF = np.zeros(15)
        _LF_vals = {'CS':50.0, 'XS':1.0, 'LS':78.0, 'G':98.0, 'X':59.0, 'F':0.2, 'E':4.9, 'AC':16.0, 'ACT':0.1, 'HMF':0.1, 'Base':8.6}
        for k, v in _LF_vals.items(): self.C_LF[self.idx[k]] = v

        self.stateDim = (15 + 1) * 2
        self.actionDim = 4
        self.time_step_duration = 3600.0
        
        # --- TUNED EULER STEPS ---
        self.n_inner_steps_unstable = 20 
        self.n_inner_steps_stable = 10    
        
        self.max_steps = 200
        self.params = np.zeros(1)
        self.reset()

    def reset(self):
        self.time_step_count = 0
        self.M1, self.M2 = 2547.0, 2547.0 
        self.C1 = np.zeros(len(self.species_names))
        self.C1[self.idx['Cell']] = (1000 * 147.0) / self.M1 
        self.C2 = self.C1.copy()
        self.prev_total_ethanol = self._calculate_current_ethanol_mass()
        self.prev_action = np.zeros(self.actionDim)
        return self.get_state_norm()

    def _calculate_current_ethanol_mass(self):
        eth1 = (self.C1[self.idx['Eth']] * self.M1) / 1000.0
        eth2 = (self.C2[self.idx['Eth']] * self.M2) / 1000.0
        return eth1 + eth2

    def get_state_norm(self):
        s1 = np.append(self.C1 / 200.0, self.M1 / self.Mmax_1)
        s2 = np.append(self.C2 / 200.0, self.M2 / self.Mmax_2)
        return np.concatenate([s1, s2]).astype(np.float32)

    def step(self, action):
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        
        flows = [
            (a[0] * self.max_flow_LF_1, a[1] * self.max_flow_C5_1),
            (a[2] * self.max_flow_LF_2, a[3] * self.max_flow_C5_2)
        ]
        
        current_n_steps = self.n_inner_steps_unstable if self.time_step_count < 20 else self.n_inner_steps_stable
        simulation_dt = self.time_step_duration / current_n_steps

        smoothing_penalty = 0.005 * np.mean(np.square(a_clipped - self.prev_action))
        self.prev_action = a_clipped.copy()

        vol_penalty = 0.0
        conc_penalty = 0.0
        material_used_this_step = 0.0
        overflowed = False
        instability_detected = False

        for i in range(2):
            m, c = (self.M1, self.C1) if i == 0 else (self.M2, self.C2)
            m_max = self.Mmax_1 if i == 0 else self.Mmax_2
            f_lf, f_c5 = flows[i]
            F_tot = f_lf + f_c5
            material_used_this_step += F_tot * self.time_step_duration
            Cin = (f_c5 * self.C_C5 + f_lf * self.C_LF) / (F_tot + 1e-8)

            # --- CALL JITTED RK4    LOOP ---
            c, m, unstable = integrate_rk4(c, m, F_tot, Cin, self.params, simulation_dt, current_n_steps)
            
            if unstable:
                instability_detected = True
                

            # Toxin and sugar penalties (unchanged)
            one_third_mark = self.max_steps // 3
            if self.time_step_count > one_third_mark:
                if (c[self.idx['F']] / 3.5) > 1: conc_penalty += 50 * (c[self.idx['F']]/3.5 - 1)**2
                sugar_conc = c[self.idx['G']] + c[self.idx['X']]
                if (sugar_conc / 120.0) > 1: conc_penalty += 50 * (sugar_conc/120.0 - 1)**2

            m_ratio = m / m_max
            eps = 1e-8
            if (m_ratio > 0.8 and m_ratio < 1): vol_penalty += (-np.log(np.maximum(eps, 1.5 - m_ratio))) 
            if (m_ratio > 0.90 and m_ratio < 1): vol_penalty += 2 *(-np.log(np.maximum(eps, 1.3 - m_ratio)))
            if (m_ratio > 0.95 and m_ratio < 1): vol_penalty += 4 * ((-np.log(np.maximum(eps, 1.1 - m_ratio))))
            if m_ratio > 1.0:
                overflowed = True
                vol_penalty += 100 
                safe_dist = np.maximum(eps, 1.0 - m_ratio)
                vol_penalty += 6.0 * (-np.log(safe_dist) - np.log(0.05))
                
            if i == 0: self.M1, self.C1 = m, c
            else: self.M2, self.C2 = m, c

        current_eth_mass = self._calculate_current_ethanol_mass()
        eth_delta = max(0, current_eth_mass - self.prev_total_ethanol)
        self.prev_total_ethanol = current_eth_mass

        prod_reward = 10 * (eth_delta / 10000.0)
        mat_penalty = 3 * (material_used_this_step / 1000.0) / 10000.0
        alive_bonus = 0.01 if not overflowed else 0.0
        
        total_reward = alive_bonus + prod_reward - mat_penalty - vol_penalty - conc_penalty - smoothing_penalty
        
        if instability_detected or overflowed:
            return self.get_state_norm(), total_reward, True, {"alive": alive_bonus, "prod": prod_reward, "mat": mat_penalty, "vol": vol_penalty, "conc": conc_penalty, "smooth": smoothing_penalty}
        
        self.time_step_count += 1
        done = self.time_step_count >= self.max_steps or overflowed
        return self.get_state_norm(), total_reward, done, {"alive": alive_bonus, "prod": prod_reward, "mat": mat_penalty, "vol": vol_penalty, "conc": conc_penalty, "smooth": smoothing_penalty}