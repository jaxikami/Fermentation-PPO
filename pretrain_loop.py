import torch
import torch.nn as nn
import numpy as np
import tqdm
import os
from env import FermentationEnv
from main import n_reactors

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
    """Stage-Aware Residual Architecture."""
    def __init__(self, input_dim, action_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim + latent_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, action_dim)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, state, z):
        x = torch.cat([state, z], dim=-1)
        x1 = self.relu(self.fc1(x))
        x2 = self.relu(self.fc2(x1)) + x1 
        return self.tanh(self.fc3(x2))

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
    policy = FeasibilityPolicy(INPUT_DIM, ACTION_DIM, LATENT_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE_START)
    
    if DEVICE.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda') 
    else:
        scaler = None
    
    n_prestate = 20000
    state_bank_np = env.generate_partial_states(n_prestate)
    state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FEASIBILITY_STEPS, eta_min=LEARNING_RATE_END
    )
    
    pbar = tqdm.trange(1, FEASIBILITY_STEPS + 1)
    for step in pbar:
        if step % 1000 == 0:
            refresh_size = int(0.2 * n_prestate)
            state_bank_np[np.random.choice(n_prestate, refresh_size)] = env.generate_partial_states(refresh_size)
            state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)

        idx = torch.randint(0, n_prestate, (BATCH_K,))
        states = state_bank_t[idx]
        states_np = state_bank_np[idx.cpu().numpy()]
        
        tolerance = max(TOLERANCE_END, TOLERANCE_START - (step/250000)*(TOLERANCE_START-TOLERANCE_END))
        curr_sigma = max(0.02, SIGMA_START * (0.9999 ** step))

        z = (torch.rand((BATCH_K, SAMPLES_N, LATENT_DIM)).to(DEVICE) * 2) - 1
        states_rep = states.unsqueeze(1).repeat(1, SAMPLES_N, 1).view(-1, BASE_STATE_DIM)

        def calculate_loss():
            # 1. Forward Pass with One-Hot
            oh_states = get_one_hot_state(states_rep, n_reactors)
            actions_raw = policy(oh_states, z.view(-1, LATENT_DIM)).view(BATCH_K, SAMPLES_N, ACTION_DIM)
            actions_scaled = (actions_raw + 1.0) / 2.0
            
            # 2. Extract Differentiable Signals from Env
            raw_data = env.check_feasibility(states_np, actions_raw.detach().cpu().numpy(), 
                                             tolerance=tolerance, return_raw=True)
            
            dist_floor = torch.FloatTensor(raw_data['total_dist']).to(DEVICE)
            f_mask = torch.FloatTensor(raw_data['flow_vio_mask']).to(DEVICE)
            t_mask = torch.FloatTensor(raw_data['time_vio_mask']).to(DEVICE)

            # 3. Soft-Floor & Violation Losses
            soft_floor_loss = torch.mean(torch.clamp(dist_floor - 0.01, min=0.0))
            
            actions_4d = actions_scaled.view(BATCH_K, SAMPLES_N, n_reactors, 4)
            logic_loss = torch.mean(actions_4d * f_mask)
            
            # Target mt=1.0 at action=0.3333
            time_loss = torch.mean(torch.pow(actions_4d[..., 0] - 0.3333, 2) * (t_mask > 0).float())

            # 4. Diversity (KDE)
            q_hat = compute_kde_vectorized(actions_raw, support_size=KDE_SUPPORT, sigma=curr_sigma)
            q_hat = q_hat / (q_hat.sum(dim=1, keepdim=True) + 1e-8)
            entropy = torch.sum(-q_hat * torch.log(q_hat + 1e-8), dim=1).mean()
            
            # 5. Combined Total Loss
            js_weight = 1.0 + (5.0 * (1.0 - (step / FEASIBILITY_STEPS)))
            total_loss = (1.0 * soft_floor_loss + 
                          10.0 * logic_loss + 
                          20.0 * time_loss + 
                          0.1 * js_weight * entropy)

            # Return effectiveness metrics for monitoring
            metrics = {
                "dist": dist_floor.mean().item(),
                "logic": logic_loss.item(),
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
                f"Dist:{m['dist']:.3f}|"   # Continuous distance to feasible floor
                f"Gate:{m['logic']:.3f}|"  # One-Hot Stage logic compliance
                f"Ent:{m['entropy']:.2f}"   # Diversity of safe strategies
            )
            if tolerance <= 1.0 and success_rate > 0.99 and step > 20000: break

    torch.save(policy.state_dict(), "feasibility_policy.pth")

if __name__ == "__main__":
    train_feasibility()