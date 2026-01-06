import torch
import numpy as np
import tqdm
from collections import deque

# Import modular components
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
MODEL_PATH = 'fermentation_ppo.pth'
LOG_FILE = "training_log_fermentation_ppo.csv"

def run_evaluation(env, agent):
    """Executes a single episode using the trained policy and plots results."""
    print("--- Evaluating Policy ---")
    state = env.reset()
    done = False
    
    # Data collection for plotting
    history = {
        'time': [], 'M': [], 'F_fibers': [], 'F_C5': [],
        'C': {name: [] for name in env.species_names}
    }

    def record_step():
        history['time'].append(env.time_step_count * env.time_step_duration)
        history['M'].append(env.M)
        history['F_fibers'].append(env.target_F_fibers)
        history['F_C5'].append(env.target_F_C5)
        for i, name in enumerate(env.species_names):
            history['C'][name].append(env.C[i])

    record_step() # Record initial state
    
    total_reward = 0
    while not done:
        # Use mean action for evaluation (deterministic)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            base_output = agent.policy.actor_base(state_tensor)
            action = agent.policy.actor_mean(base_output).cpu().numpy().flatten()
        
        state, reward, done = env.step(action)
        total_reward += reward
        record_step()
    
    final_eth_mass = (env.C[env.idx['Eth']] * env.M) / 1000.0
    print(f"Evaluation complete. Total Ethanol Produced: {final_eth_mass:.2f} kg")
    
    plot_evaluation_results(
        np.array(history['time']) / 3600.0, 
        history['C'], 
        history['M'], 
        history['F_fibers'], 
        history['F_C5']
    )

def train():
    """Main training loop for the PPO agent."""
    print(f"--- Training Mode (Device: {device}) ---")
    
    env = FermentationEnv()
    initialize_csv(LOG_FILE, env.species_names)
    
    # Hyperparameters
    update_timestep = env.max_steps * (TRAIN_EPISODES / 500)
    K_epochs = 20
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 5e-6
    lr_critic = 1e-5
    initial_entropy = 0.01
    decay_end = (2 / 3) * TRAIN_EPISODES
    
    agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, initial_entropy)
    memory = PPOMemory()
    
    all_rewards = []
    rewards_window = deque(maxlen=TRAIN_EPISODES // 100)
    global_step = 0
    
    pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
    for episode in pbar:
        # Entropy decay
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
        
        pbar.set_description(f"Avg Reward: {avg_reward:.4f}")
        
        # Periodic Logging
        periodic_save = False
        if (episode % (TRAIN_EPISODES // 10) == 0 and periodic_save == True):
            torch.save(agent.policy.state_dict(), f"fermentation_ppo_ep{episode}.pth")
            
        # Log to CSV
        log_data = [episode, ep_reward, avg_reward, agent.entropy_coeff, env.M] + list(env.C)
        log_to_csv(LOG_FILE, log_data)
        
    print("Training finished. Saving final model.")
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
            print(f"Error: {MODEL_PATH} not found.")
    else:
        train()