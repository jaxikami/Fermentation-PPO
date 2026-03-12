import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from env import FermentationEnv
from main import n_reactors
from stage_gen import generate_random_states

# --- HARDWARE-AGNOSTIC CONFIG ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

temp_env = FermentationEnv(n_reactors=n_reactors)
BASE_STATE_DIM = temp_env.stateDim 
# Including one-hot states (not strictly needed but consistent)
INPUT_DIM = BASE_STATE_DIM + (4 * n_reactors) 

# Hyperparameters
BATCH_K = 256
TRAIN_STEPS = 50000
LEARNING_RATE = 3e-4

# We'll reuse the one-hot logic
from pretrain_loop import get_one_hot_state

class SafetyCritic(nn.Module):
    """
    Predicts the Time To Failure (TTF) from 0 to 200 hours.
    Returns a normalized survival score [0, 1] where 1.0 means full 200hr survival.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid() # Output [0, 1] mapped to [0, 200]
        )
        
    def forward(self, state):
        return self.net(state)

def generate_cbf_dataset(env, n_samples=25000, save_path="cbf_data.npz"):
    print(f"Generating {n_samples} Trajectories for the Safety Critic dataset...")
    states, ttfs = generate_random_states(env, n_samples)
    np.savez(save_path, states=states, ttfs=ttfs)
    print(f"Saved {len(states)} states to {save_path}")
    return states, ttfs

def train_safety_critic():
    env = FermentationEnv(n_reactors=n_reactors)
    critic = SafetyCritic(INPUT_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    
    data_path = "cbf_data.npz"
    if os.path.exists(data_path):
        print("Loading existing CBF dataset...")
        data = np.load(data_path)
        states_np = data['states']
        ttfs_np = data['ttfs']
    else:
        states_np, ttfs_np = generate_cbf_dataset(env)
        
    # TTF is out of 200. Convert [0, 200] -> [0.0, 1.0] for the Sigmoid
    ttfs_norm_np = ttfs_np / 200.0
        
    states_t = torch.FloatTensor(states_np).to(DEVICE)
    ttfs_t = torch.FloatTensor(ttfs_norm_np).unsqueeze(1).to(DEVICE)
    
    n_data = len(states_t)
    
    pbar = tqdm(range(TRAIN_STEPS), desc="Training Safety Critic")
    for step in pbar:
        idx = torch.randint(0, n_data, (BATCH_K,))
        batch_states = states_t[idx]
        batch_ttfs = ttfs_t[idx]
        
        oh_states = get_one_hot_state(batch_states, n_reactors)
        
        preds = critic(oh_states)
        loss = criterion(preds, batch_ttfs)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 100 == 0:
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
    torch.save(critic.state_dict(), "safety_critic.pth")
    print("Safety Critic successfully trained and saved.")

if __name__ == "__main__":
    train_safety_critic()
