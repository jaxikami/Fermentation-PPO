import torch
import numpy as np
import tqdm
from collections import deque
import os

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
    """Deterministic evaluation run for visualization with dynamic reactor tracking."""
    print(f"--- Evaluating {env.n_reactors}-Reactor Policy ---")
    state = env.reset()
    done = False
    
    # Dynamically create history for each reactor
    reactor_histories = [{name: [] for name in env.species_names} for _ in range(env.n_reactors)]
    mass_histories = [[] for _ in range(env.n_reactors)]
    
    # Track flows for each reactor: LF_i and C5_i
    flow_keys = []
    for i in range(env.n_reactors):
        flow_keys.extend([f'LF_{i+1}', f'C5_{i+1}'])
    
    flows = {key: [] for key in flow_keys}
    flows['time'] = []

    def record_step(action_applied=None):
        current_time = env.time_step_count * env.time_step_duration
        flows['time'].append(current_time)
        
        for i in range(env.n_reactors):
            mass_histories[i].append(env.M[i])
            for j, name in enumerate(env.species_names):
                reactor_histories[i][name].append(env.C[i, j])

        if action_applied is not None:
            a = (np.clip(action_applied, -1.0, 1.0) + 1.0) / 2.0
            a_reshaped = a.reshape(env.n_reactors, 2)
            for i in range(env.n_reactors):
                flows[f'LF_{i+1}'].append(a_reshaped[i, 0] * env.max_flow_LF[i])
                flows[f'C5_{i+1}'].append(a_reshaped[i, 1] * env.max_flow_C5[i])
        else:
            for key in flow_keys:
                flows[key].append(0)

    record_step() 
    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            # Use the actual agent's policy methods
            action, _ = agent.select_action(state)
        
        state, reward, done, _ = env.step(action)
        record_step(action)
    
    total_eth = env._calculate_current_ethanol_mass()
    print(f"Eval Complete: Total Ethanol Produced across {env.n_reactors} reactors: {total_eth:.2f} kg")
    
    # Note: Ensure your plot_evaluation_results can handle list of histories
    plot_evaluation_results(
        np.array(flows['time']) / 3600.0, 
        reactor_histories, 
        flows, 
        mass_histories
    )

def train():
    print(f"--- Training PPO (Device: {device}) ---")
    
    # --- SCALED CONFIGURATION ---
    n_reactors = 3
    Mmax = np.array([220000, 220000, 220000])
    max_flow_LF = np.array([
        (2487/3600), 
        (2487/3600) * 4, 
        (2487/3600) / 2
    ])
    
    max_flow_C5 = np.array([
        (628/3600), 
        (628/3600) * 4, 
        (628/3600) / 2
    ])
    env = FermentationEnv(
        n_reactors=n_reactors, 
        Mmax=Mmax, 
        max_flow_LF=max_flow_LF, 
        max_flow_C5=max_flow_C5
    ) 
    
    initialize_csv(LOG_FILE, env.species_names)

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
    
    patience = 100           
    min_improvement = 1e-4  
    best_avg_reward = -100000
    patience_counter = 0

    # Agent initialization uses dynamic env.stateDim and env.actionDim
    agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor_init, lr_critic_init, gamma, K_epochs, eps_clip, initial_entropy)
    memory = PPOMemory()
    
    all_rewards = []
    rewards_window = deque(maxlen=100)
    track_keys = ["alive", "prod", "mat", "vol", "conc", "smooth"]
    full_comp_history = {k: [] for k in track_keys}
    comp_window = {k: deque(maxlen=100) for k in track_keys}
    global_step = 0             
    
    pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
    for episode in pbar:
        frac = 1.0 - (episode - 1.0) / TRAIN_EPISODES
        curr_lr_a = max(lr_actor_min, lr_actor_init * frac)
        curr_lr_c = max(lr_critic_min, lr_critic_init * frac)
        
        # Adjust learning rates for actor (3 param groups usually) and critic (1 group)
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
            
            state, reward, done, components = env.step(action)
            for k in ep_components: 
                if k in components: ep_components[k] += components[k]
            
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
        
        pbar.set_description(
            f"Rwd:{np.mean(rewards_window):.2f}|"
            f"Prd:{np.mean(comp_window['prod']):.3f}|"
            f"Alv:{np.mean(comp_window['alive']):.3f}"
        )

        if episode % 500 == 0:
            avg_reward = np.mean(rewards_window)
            improvement = (avg_reward - best_avg_reward) / (abs(best_avg_reward) + 1e-9)
            
            if improvement > min_improvement:
                best_avg_reward = avg_reward
                patience_counter = 0
                torch.save(agent.policy.state_dict(), f"best_{MODEL_PATH}")
            else:
                patience_counter += 1

            # Log data for the first two reactors as a representative sample in CSV
            comp_data = [ep_components[k] for k in ["prod", "mat", "vol", "conc", "alive"]]
            log_data = [episode, ep_reward, avg_reward, agent.entropy_coeff] + comp_data + \
                       [env.M[0]] + list(env.C[0])
            log_to_csv(LOG_FILE, log_data)
            
            if patience_counter >= patience:
                print(f"\n[Early Stopping] Plateau reached at episode {episode}.")
                break
        
    torch.save(agent.policy.state_dict(), MODEL_PATH)
    plot_training_results(all_rewards, full_comp_history)
    run_evaluation(env, agent)
    
if __name__ == "__main__":
    train()