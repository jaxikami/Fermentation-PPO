import os
# Suppress library warnings BEFORE importing heavy libraries
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import numpy as np
import tqdm

from env import FermentationEnv
from main import n_reactors
from env import FermentationEnv
from main import n_reactors
from stage_gen import generate_random_states
from train_cbf import SafetyCritic

# --- HARDWARE-AGNOSTIC CONFIG ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

temp_env = FermentationEnv(n_reactors=n_reactors)
# One-Hot Adjustment: Scalar stage (1) becomes 5-dim vector per reactor
# Original 18 items per reactor -> 22 items per reactor
BASE_STATE_DIM = temp_env.stateDim 
INPUT_DIM = BASE_STATE_DIM + (4 * n_reactors) 
ACTION_DIM = temp_env.actionDim
LATENT_DIM = ACTION_DIM * 2     
FEASIBILITY_STEPS = 500000 

# Hyperparameters
BATCH_K = 64               
SAMPLES_N = 128            
KDE_SUPPORT = 64           
SIGMA_START = 1.2   
SIGMA_END = 0.05           
BOUNDARY_COEFF = 5.0 

LEARNING_RATE_START = 3e-4 
LEARNING_RATE_END = 1e-5
TOLERANCE_START = 5
TOLERANCE_END = 1.0

def get_one_hot_state(state_tensor, n_reactors):
    """
    Differentiable One-Hot transformation for Stage-Aware logic.
    Converts index 16 in each reactor block to a 5-dim vector.
    """
    new_parts = []
    for i in range(n_reactors):
        base = i * 18
        # Concentrations + Mass
        new_parts.append(state_tensor[..., base : base+16])
        
        # One-Hot Stage (Index 16)
        stage_idx = (state_tensor[..., base+16] * 4.0).long()
        one_hot = torch.nn.functional.one_hot(stage_idx, num_classes=5).float()
        new_parts.append(one_hot)
        
        # Credit Remaining (Index 17)
        new_parts.append(state_tensor[..., base+17 : base+18])
        
    # Global Stocks (Last 3 items)
    new_parts.append(state_tensor[..., -3:])
    return torch.cat(new_parts, dim=-1)

class FeasibilityPolicy(nn.Module):
    """Stage-Aware Delta-Corrector Architecture with Skip Connections."""
    def __init__(self, input_dim, action_dim):
        super().__init__()
        
        # Main non-linear path (Two hidden layers)
        self.fc1 = nn.Linear(input_dim + action_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        
        # Skip connection path: directly maps raw input features to the output
        self.skip = nn.Linear(input_dim + action_dim, action_dim)
        
        # Final merger layer
        self.fc3 = nn.Linear(512 + action_dim, action_dim)
        
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        
        # Initialize final layer near zero so it starts as a perfect 1-to-1 mapping
        nn.init.uniform_(self.fc3.weight, -1e-4, 1e-4)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, state, unsafe_action):
        x = torch.cat([state, unsafe_action], dim=-1)
        
        # Main Path
        x1 = self.relu(self.fc1(x))
        x2 = self.relu(self.fc2(x1)) + x1 # Internal residual block
        
        # Skip Connection (Bypasses the 512-dim hidden layers)
        x_skip = self.skip(x)
        
        # Merge the deep features with the raw feature skip connection
        x_merged = torch.cat([x2, x_skip], dim=-1)
        
        # Delta correction scaled down initially for stable training
        delta = self.tanh(self.fc3(x_merged)) * 0.5 
        
        # Output is the unsafe action shifted by the learned safe delta, clamped to physical bounds
        return torch.clamp(unsafe_action + delta, -1.0, 1.0)

def compute_kde_vectorized(samples, support_size=64, sigma=0.1):
    """Vectorized KDE for fast density estimation."""
    K, N, Dim = samples.shape
    indices = torch.randperm(N)[:support_size]
    support_points = samples[:, indices, :] 
    
    samples_sq = samples.pow(2).sum(-1, keepdim=True)
    support_sq = support_points.pow(2).sum(-1, keepdim=True).transpose(1, 2)
    cross_term = torch.bmm(samples, support_points.transpose(1, 2))
    
    dist_sq = torch.clamp(samples_sq + support_sq - 2 * cross_term, min=0.0)
    kernel_val = torch.exp(-0.5 * dist_sq / (sigma**2))
    return torch.mean(kernel_val, dim=-1) 

def train_feasibility():
    env = FermentationEnv(n_reactors=n_reactors)
    policy = FeasibilityPolicy(INPUT_DIM, ACTION_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE_START)
    
    # Load the Safety Critic
    critic = SafetyCritic(INPUT_DIM).to(DEVICE)
    if os.path.exists("safety_critic.pth"):
        critic.load_state_dict(torch.load("safety_critic.pth", weights_only=True))
        print("Loaded Offline Safety Critic.")
    else:
        print("WARNING: safety_critic.pth not found. The model will run but have untrained survival intuition.")
    for param in critic.parameters():
        param.requires_grad = False
    
    if DEVICE.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda') 
    else:
        scaler = None
    
    n_prestate = 20000
    state_bank_np, ttf_bank_np = generate_random_states(env, n_prestate)
    state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FEASIBILITY_STEPS, eta_min=LEARNING_RATE_END
    )
    
    pbar = tqdm.trange(1, FEASIBILITY_STEPS + 1)
    for step in pbar:
        if step % 1000 == 0:
            refresh_size = int(0.2 * n_prestate)
            new_states, new_ttfs = generate_random_states(env, refresh_size)
            idx_replace = np.random.choice(n_prestate, refresh_size, replace=False)
            state_bank_np[idx_replace] = new_states
            ttf_bank_np[idx_replace] = new_ttfs
            state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)

        idx = torch.randint(0, n_prestate, (BATCH_K,))
        states = state_bank_t[idx]
        states_np = state_bank_np[idx.cpu().numpy()]
        
        tolerance = max(TOLERANCE_END, TOLERANCE_START - (step/250000)*(TOLERANCE_START-TOLERANCE_END))
        curr_sigma = max(0.02, SIGMA_START * (0.9999 ** step))

        # We no longer use latent 'z'. We sample raw unsafe physical actions to correct.
        unsafe_actions = (torch.rand((BATCH_K, SAMPLES_N, ACTION_DIM)).to(DEVICE) * 2) - 1
        states_rep = states.unsqueeze(1).repeat(1, SAMPLES_N, 1).view(-1, BASE_STATE_DIM)

        def calculate_loss():
            # 1. Forward Pass with One-Hot
            oh_states = get_one_hot_state(states_rep, n_reactors)
            safe_actions_mapped = policy(oh_states, unsafe_actions.view(-1, ACTION_DIM)).view(BATCH_K, SAMPLES_N, ACTION_DIM)
            
            # 2. Extract Differentiable Signals from Env's standalone check_feasibility method
            from stage_gen import check_feasibility
            raw_data = check_feasibility(env, states_np, safe_actions_mapped.detach().cpu().numpy(), 
                                             tolerance=tolerance, return_raw=True)
            
            dist_floor = torch.FloatTensor(raw_data['total_dist']).to(DEVICE)
            
            # Extract margins to compute the precise S_next logic
            m_next = torch.FloatTensor(raw_data['margins']['m_next']).to(DEVICE)
            s_next = torch.FloatTensor(raw_data['margins']['storage_next']).to(DEVICE)
            lf_after = torch.FloatTensor(raw_data['margins']['lf_after']).to(DEVICE)
            c5_after = torch.FloatTensor(raw_data['margins']['c5_after']).to(DEVICE)
            
            # Reconstruct the future state tensor S_next directly on GPU manually without env.step
            # Batch shape is (B * Samples, Dim)
            flat_state_rep = states_rep.clone()
            
            # Update physical components of the flat state layout based on our projections
            m_indices = [15 + (i * 18) for i in range(n_reactors)]
            for i, idx in enumerate(m_indices):
                flat_state_rep[:, idx] = m_next[:, :, i].view(-1) / env.Mmax[i]
            
            flat_state_rep[:, -3] = s_next.view(-1) / env.S_max
            flat_state_rep[:, -2] = lf_after.view(-1) / env.initial_lf
            flat_state_rep[:, -1] = c5_after.view(-1) / env.initial_c5
            
            # Convert to One-Hot and pass to Critic
            oh_next = get_one_hot_state(flat_state_rep, n_reactors)
            
            # Critic outputs [0.0, 1.0] corresponding to [0, 200] hours survival
            survival_score = critic(oh_next).squeeze(-1).view(BATCH_K, SAMPLES_N)
            
            # Immediate soft-floor loss
            soft_floor_loss = torch.mean(torch.clamp(dist_floor - 0.01, min=0.0))
            
            # Long-horizon survival trap loss: penalize if survival_score is < 1.0
            survival_loss = torch.mean((1.0 - survival_score) ** 2)

            # 4. Diversity (KDE) 
            q_hat = compute_kde_vectorized(safe_actions_mapped, support_size=KDE_SUPPORT, sigma=curr_sigma)
            q_hat = q_hat / (q_hat.sum(dim=1, keepdim=True) + 1e-8)
            entropy = torch.sum(-q_hat * torch.log(q_hat + 1e-8), dim=1).mean()
            
            # 5. Combined Total Loss
            js_weight = 1.0 + (5.0 * (1.0 - (step / FEASIBILITY_STEPS)))
            total_loss = (1.0 * soft_floor_loss + 
                          2.0 * survival_loss + 
                          0.1 * js_weight * entropy)

            # Return effectiveness metrics for monitoring
            metrics = {
                "dist": dist_floor.mean().item(),
                "survival": (survival_score.mean().item() * 200.0), # Back to hours
                "entropy": entropy.item()
            }
            return total_loss, torch.exp(-10.0 * dist_floor), metrics

        optimizer.zero_grad()
        if DEVICE.type == 'cuda':
            with torch.amp.autocast('cuda'):
                loss, g_val, m = calculate_loss()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss, g_val, m = calculate_loss()
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Update Progress Bar with Effectiveness Metrics
        if step % 100 == 0:
            success_rate = (g_val > 0.98).float().mean().item()
            pbar.set_description(
                f"Safe:{success_rate:.1%}|"
                f"Surv(h):{m['survival']:.0f}/200|"
                f"Dist:{m['dist']:.3f}|" 
                f"Ent:{m['entropy']:.2f}" 
            )
            if tolerance <= 1.0 and success_rate > 0.99 and step > 20000: break

    torch.save(policy.state_dict(), "feasibility_policy.pth")

if __name__ == "__main__":
    train_feasibility()