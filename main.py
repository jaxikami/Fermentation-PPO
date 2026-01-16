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
    plot_evaluation_results
)

# --- CONFIGURATION ---
EVAL_ONLY = False        
TRAIN_EPISODES = 300000   
MODEL_PATH = 'fermentation_multi_ppo.pth'               
LOG_FILE = "training_log.csv"    

def plot_training_results(rewards, component_history, window=100):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 10))
    plt.subplot(3, 1, 1)
    plt.plot(rewards, alpha=0.3, color='gray')
    if len(rewards) >= window:
        avg_rew = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, len(rewards)), avg_rew, color='red')
    plt.title("Total Reward")
    
    plt.subplot(3, 1, 2)
    for k in ["prod", "alive"]:
        if len(component_history[k]) >= window:
            plt.plot(np.convolve(component_history[k], np.ones(window)/window, mode='valid'), label=k)
    plt.legend(); plt.title("Positive Components")

    plt.subplot(3, 1, 3)
    for k in ["mat", "vol", "conc", "smooth"]: # Added smooth here for visualization
        if len(component_history[k]) >= window:
            plt.plot(np.convolve(component_history[k], np.ones(window)/window, mode='valid'), label=k)
    plt.legend(); plt.title("Penalty Components")
    plt.tight_layout(); plt.show()

def run_evaluation(env, agent):
    """Deterministic evaluation run for visualization with 15-species tracking."""
    print("--- Evaluating 15-Species Multi-Reactor Policy ---")
    state = env.reset()
    done = False
    
    history_r1 = {name: [] for name in env.species_names}
    history_r2 = {name: [] for name in env.species_names}
    m1_history = []
    m2_history = []
    flows = {'F1': [], 'C5_1': [], 'F2': [], 'C5_2': [], 'time': []}

    def record_step(action_applied=None):
        current_time = env.time_step_count * env.time_step_duration
        flows['time'].append(current_time)
        m1_history.append(env.M1)
        m2_history.append(env.M2)
        for i, name in enumerate(env.species_names):
            history_r1[name].append(env.C1[i])
            history_r2[name].append(env.C2[i])

        if action_applied is not None:
            a = (np.clip(action_applied, -1.0, 1.0) + 1.0) / 2.0
            flows['F1'].append(a[0] * env.max_flow_LF_1)
            flows['C5_1'].append(a[1] * env.max_flow_C5_1)
            flows['F2'].append(a[2] * env.max_flow_LF_2)
            flows['C5_2'].append(a[3] * env.max_flow_C5_2)
        else:
            for key in ['F1', 'C5_1', 'F2', 'C5_2']: flows[key].append(0)

    record_step() 
    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            base_output = agent.policy.actor_base(state_tensor)
            action = agent.policy.actor_mean(base_output).cpu().numpy().flatten()
        
        state, reward, done, _ = env.step(action , )
        record_step(action)
    
    eth1 = (env.C1[env.idx['Eth']] * env.M1) / 1000.0
    eth2 = (env.C2[env.idx['Eth']] * env.M2) / 1000.0
    print(f"Eval Complete: Total Ethanol Produced: {eth1+eth2:.2f} kg")
    
    plot_evaluation_results(
        np.array(flows['time']) / 3600.0, 
        history_r1, 
        history_r2, 
        flows, 
        m1_history, 
        m2_history
    )

def train():
    print(f"--- Training PPO (Device: {device}) ---")
    env = FermentationEnv() 
    initialize_csv(LOG_FILE, env.species_names)

    update_timestep = env.max_steps * 100
    K_epochs = 10           
    eps_clip = 0.1          
    gamma = 0.99            
    lr_actor_init = 3e-5        
    lr_actor_min = 1e-7     
    lr_critic_init = 8e-5        
    lr_critic_min = 3e-7    
    initial_entropy = 0.02 
    min_entropy = 1e-5     
    
    # --- EARLY STOPPING CONFIG ---
    patience = 100           # Wait for 50 checks (5,000 episodes)
    min_improvement = 1e-4  # 0.01% relative increase required
    best_avg_reward = -100000
    patience_counter = 0
    # ------------------------------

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
        
        agent.optimizer.param_groups[0]['lr'] = curr_lr_a
        agent.optimizer.param_groups[1]['lr'] = curr_lr_a
        agent.optimizer.param_groups[2]['lr'] = curr_lr_a
        agent.optimizer.param_groups[3]['lr'] = curr_lr_c
            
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
            f"Mat:-{np.mean(comp_window['mat']):.3f}|"
            f"Vol:-{np.mean(comp_window['vol']):.3f}|"
            f"Cnc:-{np.mean(comp_window['conc']):.3f}|"
            f"Smth:-{np.mean(comp_window['smooth']):.3f}"
            f"|Alv:{np.mean(comp_window['alive']):.3f}"
        )

        if episode % 500 == 0:
            avg_reward = np.mean(rewards_window)
            
            # --- RELATIVE PERCENTAGE EARLY STOPPING LOGIC ---
            # Using absolute value in denominator to handle negative reward ranges
            improvement = (avg_reward - best_avg_reward) / (abs(best_avg_reward) + 1e-9)
            
            if improvement > min_improvement:
                best_avg_reward = avg_reward
                patience_counter = 0
                torch.save(agent.policy.state_dict(), f"best_{MODEL_PATH}")
            else:
                patience_counter += 1
            # ------------------------------------------------

            comp_data = [ep_components[k] for k in ["prod", "mat", "vol", "conc", "alive"]]
            log_data = [episode, ep_reward, avg_reward, agent.entropy_coeff] + comp_data + \
                       [env.M1] + list(env.C1) + [env.M2] + list(env.C2)
            log_to_csv(LOG_FILE, log_data)
            
            if patience_counter >= patience:
                print(f"\n[Early Stopping] No relative improvement > 0.1% for {patience * 500} episodes. Plateau reached.")
                break
        
    torch.save(agent.policy.state_dict(), MODEL_PATH)
    plot_training_results(all_rewards, full_comp_history)
    run_evaluation(env, agent)
    
if __name__ == "__main__":
    train()