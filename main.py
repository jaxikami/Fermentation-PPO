import torch
import numpy as np
import tqdm
from collections import deque
import os

import agent
import env

# Suppress library warnings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from env import FermentationEnv
from agent import PPO_Agent, PPOMemory, device
from utils import (
    initialize_csv, 
    log_to_csv, 
    plot_evaluation_results,
    plot_training_results
)

# --- CONFIGURATION ---
EVAL_ONLY = False        
TRAIN_EPISODES = 300000   
MODEL_PATH = 'fermentation_multi_ppo.pth'               
LOG_FILE = "training_log.csv"    

def run_evaluation(env, agent):
    """Deterministic evaluation run with Storage Unit tracking."""
    print(f"--- Evaluating {env.n_reactors}-Reactor Policy ---")
    state = env.reset()
    done = False
    
    reactor_histories = [{name: [] for name in env.species_names} for _ in range(env.n_reactors)]
    mass_histories = [[] for _ in range(env.n_reactors)]
    storage_history = [] # Track global storage mass
    
    flow_keys = []
    for i in range(env.n_reactors):
        flow_keys.extend([f'LF_{i+1}', f'C5_{i+1}', f'Out_{i+1}'])
    
    flows = {key: [] for key in flow_keys}
    flows['time'] = []

    def record_step(action_applied=None):
        current_time = env.time_step_count * env.time_step_duration
        flows['time'].append(current_time)
        storage_history.append(env.S_mass) # Record current storage
        
        for i in range(env.n_reactors):
            mass_histories[i].append(env.M[i])
            for j, name in enumerate(env.species_names):
                reactor_histories[i][name].append(env.C[i, j])

        if action_applied is not None:
            a = (np.clip(action_applied, -1.0, 1.0) + 1.0) / 2.0
            a_reshaped = a.reshape(env.n_reactors, 4)
            for i in range(env.n_reactors):
                flows[f'LF_{i+1}'].append(a_reshaped[i, 1] * env.max_flow_LF[i])
                flows[f'C5_{i+1}'].append(a_reshaped[i, 2] * env.max_flow_C5[i])
                # Include Outflow action
                flows[f'Out_{i+1}'].append(a_reshaped[i, 3] * env.max_flow_out_reac)
        else:
            for key in flow_keys: flows[key].append(0)

    record_step() 
    final_info = {}
    while not done:
        with torch.no_grad():
            action, _ = agent.select_action(state)
        state, reward, done, info = env.step(action)
        record_step(action)
        final_info = info
    
    # Pass storage_history to the plotting utility
    plot_evaluation_results(
        np.array(flows['time']) / 3600.0, 
        reactor_histories, 
        flows, 
        mass_histories, 
        storage_history
    )

def train():
    print(f"--- Training PPO (Device: {device}) ---")
    
    # --- SCALED CONFIGURATION ---
    # Alignment with env.py: 3 reactors with unique flow constraints
    n_reactors = 3
    Mmax = np.array([220000.0, 220000.0, 220000.0])
    max_flow_LF = np.array([(2487/3600), (2487/3600) * 4, (2487/3600) / 2])
    max_flow_C5 = np.array([(628/3600), (628/3600) * 4, (628/3600) / 2])
    
    env = FermentationEnv(
        n_reactors=n_reactors, 
        Mmax=Mmax, 
        max_flow_LF=max_flow_LF, 
        max_flow_C5=max_flow_C5
    ) 
    
    

    # Hyperparameters (Preserved as requested)
    update_timestep = env.max_steps * 10
    K_epochs = 10           
    eps_clip = 0.1          
    gamma = 0.99            
    lr_actor_init = 3e-5        
    lr_actor_min = 1e-7     
    lr_critic_init = 8e-5        
    lr_critic_min = 3e-7    
    initial_entropy = 0.02 
    min_entropy = 1e-5     
    
    # Early Leaving / Plateau Logic
    patience = 100           
    min_improvement = 1e-5
    best_avg_reward = -100000
    patience_counter = 0

    # Agent initialization uses dynamic env.stateDim and env.actionDim (4 * n_reactors)
    agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor_init, lr_critic_init, gamma, K_epochs, eps_clip, initial_entropy)
    memory = PPOMemory()
    
    all_rewards = []
    rewards_window = deque(maxlen=100)
    
    # TRACKING ALL REWARDS AND PENALTIES FROM ENV.PY
    track_keys = ["prod", "vol", "conc", "storage", "starvation", "alive"]
    full_comp_history = {k: [] for k in track_keys}
    comp_window = {k: deque(maxlen=100) for k in track_keys}
    global_step = 0
                 
    log_files = initialize_csv(LOG_FILE, env.n_reactors, env.species_names)
    pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
    for episode in pbar:
        # Learning rate and Entropy decay
        frac = 1.0 - (episode - 1.0) / TRAIN_EPISODES
        curr_lr_a = max(lr_actor_min, lr_actor_init * frac)
        curr_lr_c = max(lr_critic_min, lr_critic_init * frac)
        
        for i in range(len(agent.optimizer.param_groups) - 1):
            agent.optimizer.param_groups[i]['lr'] = curr_lr_a
        agent.optimizer.param_groups[-1]['lr'] = curr_lr_c
        agent.entropy_coeff = max(min_entropy, initial_entropy * frac)
        
        state = env.reset()
        ep_reward = 0
        ep_components = {k: 0.0 for k in track_keys}
        done = False 
        
        while not done:
            action, log_prob = agent.select_action(state)
            memory.states.append(torch.FloatTensor(state).to(device))
            memory.actions.append(torch.FloatTensor(action).to(device))
            memory.logprobs.append(torch.tensor(log_prob).to(device))
            
            # Action logic in env.py: [stage_trigger, flow_lf, flow_c5, flow_reactor_out]
            state, reward, done, info = env.step(action)
            
            # Accumulate all sub-rewards/penalties from the info dict
            for k in track_keys: 
                if k in info: ep_components[k] += info[k]
            
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            ep_reward += reward
            global_step += 1
            
            if global_step % update_timestep == 0:
                agent.learn(memory)
                memory.clear() 
        
        all_rewards.append(ep_reward)
        rewards_window.append(ep_reward)
        for k in ep_components:
            full_comp_history[k].append(ep_components[k])
            comp_window[k].append(ep_components[k])
        
        # FULL PROGRESS BAR: Displays all Reward and Penalty components
        pbar.set_description(
            f"Rwd:{np.mean(rewards_window):.1f}|"
            f"Eth:{np.mean(comp_window['prod']):.2f}|"
            f"Vol:{np.mean(comp_window['vol']):.1f}|"
            f"Tox:{np.mean(comp_window['conc']):.1f}|"
            f"Stg:{np.mean(comp_window['storage']):.1f}|"
            f"Strv:{np.mean(comp_window['starvation']):.1f}"
        )

        # Early Stopping check every 500 episodes
        if episode % 500 == 0:
            avg_reward = np.mean(rewards_window)
            improvement = (avg_reward - best_avg_reward) / (abs(best_avg_reward) + 1e-9)
            
            if improvement > min_improvement:
                best_avg_reward = avg_reward
                patience_counter = 0
                torch.save(agent.policy.state_dict(), f"best_{MODEL_PATH}")
            else:
                patience_counter += 1
            
            # Log representative data (Reactor 1 mass/conc) and all rewards to CSV
            comp_data = [ep_components[k] for k in track_keys]
            for i in range(env.n_reactors):
                # Construct data row: Common metrics + Reactor-specific Mass + Reactor-specific Concentrations
                log_data = (
                    [episode, ep_reward, avg_reward, agent.entropy_coeff] + 
                    comp_data + 
                    [env.M[i]] + 
                    list(env.C[i])
                )
                log_to_csv(log_files[i], log_data)
            
            if patience_counter >= patience:
                print(f"\n[Early Stopping] Plateau reached at episode {episode}.")
                break
        
    torch.save(agent.policy.state_dict(), MODEL_PATH)
    plot_training_results(all_rewards, full_comp_history)
    run_evaluation(env, agent)
    
if __name__ == "__main__":
    train()