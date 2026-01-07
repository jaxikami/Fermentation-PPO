import torch
import numpy as np
import tqdm
from collections import deque
import os

# --- ENVIRONMENT WORKAROUND ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Import modular components from your local files
from env import FermentationEnv
from agent import PPO_Agent, PPOMemory, device
from utils import (
    initialize_csv, 
    log_to_csv, 
    plot_training_results, 
    plot_evaluation_results
)

# --- CONFIGURATION ---
EVAL_ONLY = False        
TRAIN_EPISODES = 50000   
MODEL_PATH = 'fermentation_multi_ppo.pth'               
LOG_FILE = "training_log_multi_reactor.csv"    

def run_evaluation(env, agent):
    """
    Executes a dual-reactor fermentation episode and visualizes integrated scheduling.
    """
    print("--- Evaluating Multi-Reactor Policy ---")
    state = env.reset()
    done = False
    
    # Data structure to store time-series for both reactors
    history_r1 = {name: [] for name in env.species_names}
    history_r1['M'] = []
    history_r2 = {name: [] for name in env.species_names}
    history_r2['M'] = []
    
    # Store control actions for the 4 flows
    flows = {'F1': [], 'C5_1': [], 'F2': [], 'C5_2': [], 'time': []}

    def record_step(action_applied=None):
        current_time = env.time_step_count * env.time_step_duration
        flows['time'].append(current_time)
        
        # Record Reactor 1
        history_r1['M'].append(env.M1)
        for i, name in enumerate(env.species_names):
            history_r1[name].append(env.C1[i])
            
        # Record Reactor 2
        history_r2['M'].append(env.M2)
        for i, name in enumerate(env.species_names):
            history_r2[name].append(env.C2[i])

        # Record Actions (scaled back to kg/s for visualization)
        if action_applied is not None:
            a = (np.clip(action_applied, -1.0, 1.0) + 1.0) / 2.0
            flows['F1'].append(a[0] * env.max_flow_LF_1)
            flows['C5_1'].append(a[1] * env.max_flow_C5_1)
            flows['F2'].append(a[2] * env.max_flow_LF_2)
            flows['C5_2'].append(a[3] * env.max_flow_C5_2)
        else:
            flows['F1'].append(0); flows['C5_1'].append(0)
            flows['F2'].append(0); flows['C5_2'].append(0)

    record_step() # Initial state
    
    total_reward = 0
    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            base_output = agent.policy.actor_base(state_tensor)
            action = agent.policy.actor_mean(base_output).cpu().numpy().flatten()
        
        state, reward, done = env.step(action)
        total_reward += reward
        record_step(action)
    
    # Summary of production [cite: 403, 416]
    eth1 = (env.C1[env.idx['Eth']] * env.M1) / 1000.0
    eth2 = (env.C2[env.idx['Eth']] * env.M2) / 1000.0
    print(f"Evaluation complete. Total Ethanol: {eth1+eth2:.2f} kg (R1: {eth1:.1f}, R2: {eth2:.1f})")
    
    plot_evaluation_results(
        np.array(flows['time']) / 3600.0, 
        history_r1, history_r2, flows
    )

def train():
    """
    Training loop for integrated control of heterogeneous parallel reactors.
    """
    print(f"--- Training Multi-Reactor PPO (Device: {device}) ---")
    
    env = FermentationEnv() 
    initialize_csv(LOG_FILE, env.species_names) 
    
    # --- HYPERPARAMETERS (Consistent with original) ---
    update_timestep = env.max_steps * 2 
    K_epochs = 20           
    eps_clip = 0.2          
    gamma = 0.999           
    lr_actor = 5e-6         
    lr_critic = 1e-5        
    initial_entropy = 0.1   
    decay_end = 0.7 * TRAIN_EPISODES 
    
    # StateDim: 33 (16 per reactor + time), ActionDim: 4 (2 per reactor) [cite: 328, 436]
    agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, initial_entropy)
    memory = PPOMemory()
    
    all_rewards = []
    rewards_window = deque(maxlen=TRAIN_EPISODES // 100) 
    global_step = 0             
    consecutive_stable_count = 0 
    prev_avg_reward = None
    
    pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
    for episode in pbar:
        agent.entropy_coeff = max(0.0, initial_entropy * (1.0 - (episode / decay_end)))
        
        state = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            action, log_prob = agent.select_action(state)
            
            memory.states.append(torch.FloatTensor(state).to(device))
            memory.actions.append(torch.FloatTensor(action).to(device))
            memory.logprobs.append(torch.tensor(log_prob).to(device))
            
            state, reward, done = env.step(action)
            
            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            ep_reward += reward
            global_step += 1
            
            if global_step % update_timestep == 0:
                agent.learn(memory)
                memory.clear() 
        
        all_rewards.append(ep_reward)
        rewards_window.append(ep_reward)
        avg_reward = np.mean(rewards_window)
        
        if prev_avg_reward is not None:
            rel_change = abs(prev_avg_reward - avg_reward) / (abs(prev_avg_reward) + 1e-9)
            if rel_change < 1e-4:
                consecutive_stable_count += 1
            else:
                consecutive_stable_count = 0 
        
        prev_avg_reward = avg_reward
        pbar.set_description(f"Avg: {avg_reward:.4f} | Stable: {consecutive_stable_count}")

        if consecutive_stable_count >= TRAIN_EPISODES // 1000:
            print(f"\nConvergence reached at episode {episode}.")
            break
            
        # Logging state for both reactors [cite: 680]
        log_data = [episode, ep_reward, avg_reward, agent.entropy_coeff] + \
                   [env.M1] + list(env.C1) + [env.M2] + list(env.C2)
        log_to_csv(LOG_FILE, log_data)
        
    torch.save(agent.policy.state_dict(), MODEL_PATH)
    plot_training_results(all_rewards, len(rewards_window))
    run_evaluation(env, agent)

if __name__ == "__main__":
    env_inst = FermentationEnv()
    if EVAL_ONLY:
        agent_inst = PPO_Agent(env_inst.stateDim, env_inst.actionDim, 0, 0, 0, 0, 0, 0)
        try:
            agent_inst.policy.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            agent_inst.policy.eval()
            run_evaluation(env_inst, agent_inst)
        except FileNotFoundError:
            print(f"Model file {MODEL_PATH} not found.")
    else:
        train()