import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import csv
import tqdm
import math
import time
from collections import defaultdict
from numba import njit

# --- SCRIPT PARAMETERS ---
eval_only = False
TRAIN_EPISODES = 50000

# --- Setup Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ############################################################################
# --- NUMBA PHYSICS ENGINE (Unchanged) ---
# ############################################################################

@njit(fastmath=True)
def calculate_rates_numba(C, params):
    # Unpack Indices (hardcoded for speed/clarity in numba)
    i_CS, i_XS, i_LS = 0, 1, 2
    i_C, i_G, i_X = 3, 4, 5
    i_F, i_E, i_AC = 6, 7, 8
    i_Cell, i_Eth, i_CO2 = 9, 10, 11
    i_ACT, i_HMF, i_Base = 12, 13, 14
    
    R = np.zeros(15)

    C_solids = C[i_CS] + C[i_XS] + C[i_LS]
    if C_solids < 1e-6: C_solids = 1e-6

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

    # Fermentation Rates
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

# ############################################################################
# --- FERMENTATION ENVIRONMENT ---
# ############################################################################

class TimeProfiler:
    def __init__(self):
        self.total_times = defaultdict(float)
        self.current_starts = {}
    def start(self, category):
        self.current_starts[category] = time.perf_counter()
    def stop(self, category):
        if category in self.current_starts:
            elapsed = time.perf_counter() - self.current_starts[category]
            self.total_times[category] += elapsed
            del self.current_starts[category]

class FermentationEnv:
    def __init__(self, duration_mins=8400): 
        self.T = 35 + 273.15
        self.pH = 5.37
        self.Mmax = 220000

        self.species_names = ['CS', 'XS', 'LS', 'C', 'G', 'X', 'F', 'E', 'AC', 'Cell', 'Eth', 'CO2', 'ACT', 'HMF', 'Base']
        self.n_species = len(self.species_names)
        self.idx = {name: i for i, name in enumerate(self.species_names)}
        
        self.max_flow_F = (2487 * (1/60) * (1/60)) * 5
        self.max_flow_C5 = (628 * (1/60) * (1/60)) * 5

        self.total_duration_seconds = duration_mins * 60
        self.time_step_duration = 13680.0 
        self.simulation_dt = 480.0 
        self.n_inner_steps = int(self.time_step_duration / self.simulation_dt)
        self.max_steps = int(self.total_duration_seconds / self.time_step_duration)

        self.stateDim = self.n_species + 1
        self.actionDim = 2

        self.params = np.zeros(65, dtype=np.float64)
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

        def dict_to_arr(d):
            arr = np.zeros(self.n_species)
            for k, v in d.items():
                if k in self.idx:
                    arr[self.idx[k]] = v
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

        self.M = 0.0
        self.C = np.zeros(self.n_species)
        self.time_step_count = 0
        self.done = False
        self.reset()
        
        _dummy_C = np.ones(15, dtype=np.float64)
        _ = calculate_rates_numba(_dummy_C, self.params)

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

        # Indices
        idx_G = self.idx['G']
        idx_X = self.idx['X']
        idx_Eth = self.idx['Eth']
        idx_Cell = self.idx['Cell']
        
        # Yields
        Y_Eth_G = 0.47
        Y_Eth_X = 0.40
        Y_Cell_G = 0.115
        Y_Cell_X = 0.162

        for _ in range(self.n_inner_steps):
            if current_M < 1e-6:
                break
            
            # 1. Calculate Rates
            R = calculate_rates_numba(current_C, self.params)

            # 2. Calculate projected changes due to Reaction ONLY
            reaction_change = R * self.simulation_dt
            
            # --- BARRIER 1: STOICHIOMETRIC FLUX LIMITER ---
            # (Prevents creating Ethanol from non-existent sugar)
            
            # Check Glucose
            if current_C[idx_G] + reaction_change[idx_G] < 0:
                excess_G = -(current_C[idx_G] + reaction_change[idx_G])
                reaction_change[idx_G] += excess_G
                reaction_change[idx_Eth] -= excess_G * Y_Eth_G
                reaction_change[idx_Cell] -= excess_G * Y_Cell_G

            # Check Xylose
            if current_C[idx_X] + reaction_change[idx_X] < 0:
                excess_X = -(current_C[idx_X] + reaction_change[idx_X])
                reaction_change[idx_X] += excess_X
                reaction_change[idx_Eth] -= excess_X * Y_Eth_X
                reaction_change[idx_Cell] -= excess_X * Y_Cell_X
            
            # 3. Apply Flow (Dilution/Addition)
            flow_change = (Fin * (Cin - current_C)) / current_M * self.simulation_dt
            
            # 4. Update State
            current_C += reaction_change + flow_change
            current_M += Fin * self.simulation_dt
            
            # --- BARRIER 2: GLOBAL SAFETY CLAMP (The Fix) ---
            # Corrects Euler "double-dip" errors where Flow + Reaction > 100% removal
            current_C = np.maximum(current_C, 0.0)
            
            # 5. Instability Checks
            if current_C[idx_Eth] > 100.0:
                current_C[idx_Eth] = 100.0
            
            if np.any(np.isnan(current_C)) or np.any(np.isinf(current_C)) or np.max(current_C) > 2000.0:
                instability_detected = True
                break
            
            current_M = np.clip(current_M, 0, self.Mmax)

        self.M = current_M 
        self.C = current_C
        self._clip_state()

        self.time_step_count += 1
        self.done = self.time_step_count >= self.max_steps

        # --- REWARD CALCULATION ---
        reward = 0.0
        
        if instability_detected:
            self.done = True
            reward = -2.0 
        elif self.done:
            final_eth_mass_kg = (self.C[idx_Eth] * self.M) / 1000.0
            reward = min(final_eth_mass_kg, 13500.0) / 13500.0
        
        return self.get_state_norm(), reward, self.done

# ############################################################################
# --- PPO AGENT (Unchanged) ---
# ############################################################################

class PPOMemory:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )
        self.actor_mean = nn.Sequential(
            nn.Linear(256, action_dim), nn.Tanh()
        )
        self.actor_log_std = nn.Linear(256, action_dim)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
    def act(self, state):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        action_log_std = self.actor_log_std(base_output)
        action_log_std = torch.clamp(action_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(action_log_std)
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        action_logprob = torch.sum(dist.log_prob(action), dim=-1)
        return action.detach(), action_logprob.detach()
    def evaluate(self, state, action):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        action_log_std = self.actor_log_std(base_output)
        action_log_std = torch.clamp(action_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(action_log_std)
        dist = Normal(action_mean, action_std)
        action_logprobs = torch.sum(dist.log_prob(action), dim=-1)
        dist_entropy = torch.sum(dist.entropy(), dim=-1)
        state_values = self.critic(state)
        return action_logprobs, state_values, dist_entropy

class PPO_Agent:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coef):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coef = entropy_coef
        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_log_std.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])
        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.valueLoss = nn.SmoothL1Loss()
    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        return action.cpu().numpy().flatten(), action_logprob.cpu().numpy()
    def learn(self, memory):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal: discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(device)
        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            advantages = rewards - torch.squeeze(state_values).detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.valueLoss(torch.squeeze(state_values), rewards) - self.entropy_coef * dist_entropy
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()
        self.policy_old.load_state_dict(self.policy.state_dict())

# ############################################################################
# --- PLOTTING & MAIN ---
# ############################################################################

def plot_training_results(rewards, window):
    rewards_arr = np.array(rewards)
    y_min = np.percentile(rewards_arr, 1)
    y_max = np.percentile(rewards_arr, 99)
    y_range = y_max - y_min
    if y_range == 0: y_range = 1.0
    y_min -= 0.1 * y_range
    y_max += 0.1 * y_range
    x_axis = range(1, len(rewards) + 1)
    plt.figure(figsize=(12, 6))
    plt.plot(x_axis, rewards, alpha=0.3, label='Episode Reward', color='tab:blue')
    moving_avg = [np.mean(rewards[max(0, i - window + 1):i + 1]) for i in range(len(rewards))]
    plt.plot(x_axis, moving_avg, color='red', linewidth=2, label=f'{window}-Episode Moving Average')
    plt.ylim(y_min, y_max)
    plt.title('Reward vs Episode (Outliers Clipped)')
    plt.xlabel('Episode'); plt.ylabel('Reward (Total Ethanol kg)'); plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend(); plt.tight_layout(); plt.show()

def evaluate_policy(env, agent):
    print("Evaluating policy begins")
    time_vals = []; M_vals = []; F_fibers_vals = []; F_C5_vals = []
    C_vals = {name: [] for name in env.species_names}
    state = env.reset()
    total_reward = 0
    done = False
    time_vals.append(env.time_step_count * env.time_step_duration)
    M_vals.append(env.M)
    F_fibers_vals.append(env.target_F_fibers)
    F_C5_vals.append(env.target_F_C5)
    for i, name in enumerate(env.species_names): C_vals[name].append(env.C[i])
    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            base_output = agent.policy.actor_base(state_tensor)
            action_mean = agent.policy.actor_mean(base_output)
            action = action_mean.cpu().numpy()
        next_state, reward, done = env.step(action)
        total_reward += reward
        state = next_state
        time_vals.append(env.time_step_count * env.time_step_duration)
        M_vals.append(env.M)
        F_fibers_vals.append(env.target_F_fibers)
        F_C5_vals.append(env.target_F_C5)
        for i, name in enumerate(env.species_names): C_vals[name].append(env.C[i])
    
    # Calculate Final Mass Produced
    final_eth_mass_kg = (env.C[env.idx['Eth']] * env.M) / 1000.0
    print(f"Evaluation complete.")
    print(f"Total Reward (Capped Mass): {total_reward:.2f}")
    print(f"ACTUAL Total Ethanol Mass Produced: {final_eth_mass_kg:.2f} kg")
    
    time_hours = np.array(time_vals) / 3600.0
    plt.figure()
    plt.subplot(2, 2, 1)
    plt.plot(time_hours, C_vals['Eth'], label='Ethanol', color='green')
    plt.plot(time_hours, C_vals['G'], label='Glucose', color='blue')
    plt.plot(time_hours, C_vals['X'], label='Xylose', color='orange')
    plt.plot(time_hours, C_vals['Cell'], label='Biomass', color='red')
    plt.title('Key Concentrations'); plt.xlabel('Hours'); plt.grid(True); plt.legend()
    ax1 = plt.subplot(2, 2, 2)
    ax1.plot(time_hours, M_vals, color='tab:blue', label='Mass')
    ax2 = ax1.twinx()
    ax2.plot(time_hours, F_fibers_vals, color='tab:orange', linestyle='--', label='Fiber Flow')
    ax2.plot(time_hours, F_C5_vals, color='tab:green', linestyle=':', label='C5 Flow')
    ax2.set_ylim(bottom=0)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    plt.title('Mass and Flows'); plt.grid(True)
    plt.subplot(2, 2, 3)
    plt.plot(time_hours, C_vals['CS'], label='Cellulose')
    plt.plot(time_hours, C_vals['XS'], label='Xylan')
    plt.title('Substrates'); plt.xlabel('Hours'); plt.grid(True); plt.legend()
    plt.subplot(2, 2, 4)
    plt.plot(time_hours, C_vals['F'], label='Furfural')
    plt.plot(time_hours, C_vals['AC'], label='Acetic Acid')
    plt.title('Inhibitors'); plt.xlabel('Hours'); plt.grid(True); plt.legend()
    plt.tight_layout(); plt.show()
    return total_reward

if __name__ == "__main__":
    if eval_only:
        env = FermentationEnv(duration_mins=8400)
        agent = PPO_Agent(env.stateDim, env.actionDim, 0, 0, 0, 0, 0, 0)
        model_path = 'fermentation_ppo.pth'
        try:
            agent.policy.load_state_dict(torch.load(model_path, map_location=device))
            agent.policy.eval()
            evaluate_policy(env, agent)
        except FileNotFoundError: print(f"ERROR: Model file not found at '{model_path}'.")
    else:
        print(f"--- Training Mode (Numba Accelerated) ---")
        env = FermentationEnv(duration_mins=8400)
        update_timestep = env.max_steps * (TRAIN_EPISODES/500)
        K_epochs = 20
        eps_clip = 0.2
        gamma = 0.99
        lr_actor = 5e-6
        lr_critic = 1e-5
        initial_entropy_coeff = 0.01
        decay_end_episode = (2 / 3) * TRAIN_EPISODES
        agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, initial_entropy_coeff)
        memory = PPOMemory()
        save_interval = TRAIN_EPISODES // 10
        saving_prefix = "fermentation_ppo"
        all_rewards = []
        file_name = "training_log_fermentation_ppo2.csv"
        moving_avg_window_size = TRAIN_EPISODES // 100
        rewards_window = deque(maxlen=moving_avg_window_size)
        
        with open(file_name, mode='w', newline='') as file:
            writer = csv.writer(file)
            state_headers = ['Final_Mass'] + [f'Final_{name}' for name in env.species_names]
            writer.writerow(['Episode', 'TotalReward', 'AvgReward', 'EntropyCoeff'] + state_headers)
            
        pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
        global_env_timestep = 0 
        profiler = TimeProfiler()
        
        for episode in pbar:
            new_coeff = initial_entropy_coeff * (1.0 - (episode / decay_end_episode))
            agent.entropy_coeff = max(0.0, new_coeff)
            state = env.reset()
            current_ep_reward = 0
            done = False
            while not done:
                action, log_prob = agent.select_action(state)
                memory.states.append(torch.FloatTensor(state).to(device))
                memory.actions.append(torch.FloatTensor(action).to(device))
                memory.logprobs.append(torch.tensor(log_prob).to(device))
                next_state, reward, done = env.step(action)
                global_env_timestep += 1
                memory.rewards.append(reward)
                memory.is_terminals.append(done)
                state = next_state
                current_ep_reward += reward
                if global_env_timestep % update_timestep == 0 and global_env_timestep > 0:
                    agent.learn(memory)
                    memory.clear()
            rewards_window.append(current_ep_reward)
            moving_avg_reward = np.mean(rewards_window)
            pbar.set_description(f"{moving_avg_window_size}-Ep MA Reward: {moving_avg_reward:.5f}")
            if (episode) % save_interval == 0:
                torch.save(agent.policy.state_dict(), f"{saving_prefix}_episode_{episode}.pth")
            all_rewards.append(current_ep_reward)
            with open(file_name, mode='a', newline='') as file:
                writer = csv.writer(file)
                final_mass = [f"{env.M:.4f}"]
                final_concentrations = [f"{env.C[i]:.4f}" for i in range(env.n_species)]
                base_data = [episode, f"{current_ep_reward:.4f}", f"{moving_avg_reward:.4f}", f"{agent.entropy_coeff:.4f}"]
                writer.writerow(base_data + final_mass + final_concentrations)
        
        print(f"Training finished. Saving final model.")
        torch.save(agent.policy.state_dict(), "fermentation_ppo.pth")
        plot_training_results(all_rewards, moving_avg_window_size)
        evaluate_policy(env, agent)