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
STATE_DIM = temp_env.stateDim
ACTION_DIM = temp_env.actionDim
LATENT_DIM = ACTION_DIM * 2     
FEASIBILITY_STEPS = 500000 

# Hyperparameters
BATCH_K = 64               
SAMPLES_N = 128            
KDE_SUPPORT = 64           
SIGMA_START = 1.2   
SIGMA_END = 0.05           
BOUNDARY_COEFF = 0.5

LEARNING_RATE_START = 3e-4 
LEARNING_RATE_END = 1e-5
TOLERANCE_START = 5
TOLERANCE_END = 1.0

class FeasibilityPolicy(nn.Module):
    """Residual Architecture for stable gradient flow."""
    def __init__(self, state_dim, action_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + latent_dim, 512)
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
    policy = FeasibilityPolicy(STATE_DIM, ACTION_DIM, LATENT_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE_START)
    
    # --- HARDWARE-SPECIFIC OPTIMIZER SETUP ---
    if DEVICE.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda') 
        print("Initialized GradScaler for CUDA.")
    else:
        scaler = None
        print("Running on CPU: Skipping GradScaler.")
    
    # Pre-generate state bank
    n_prestate = 20000
    print(f"Pre-generating {n_prestate} states...")
    state_bank_np = env.generate_partial_states(n_prestate)
    state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FEASIBILITY_STEPS, eta_min=LEARNING_RATE_END
    )
    
    pbar = tqdm.trange(1, FEASIBILITY_STEPS + 1)
    for step in pbar:
        if step % 1000 == 0 and step > 0:
            refresh_size = int(0.2 * n_prestate)
            new_states = env.generate_partial_states(refresh_size)
            replace_idx = np.random.choice(n_prestate, refresh_size, replace=False)
            state_bank_np[replace_idx] = new_states
            state_bank_t = torch.FloatTensor(state_bank_np).to(DEVICE)

        idx = torch.randint(0, n_prestate, (BATCH_K,))
        states = state_bank_t[idx]
        states_np = state_bank_np[idx.cpu().numpy()]
        
        half_steps = FEASIBILITY_STEPS // 2
        tolerance = (TOLERANCE_START - (step / half_steps) * (TOLERANCE_START - TOLERANCE_END)) if step <= half_steps else TOLERANCE_END
        curr_sigma = max(0.02, SIGMA_START * (0.9999 ** step))

        # --- TRAINING LOGIC WITH HARDWARE BRANCHING ---
        z = (torch.rand((BATCH_K, SAMPLES_N, LATENT_DIM)).to(DEVICE) * 2) - 1
        states_rep = states.unsqueeze(1).repeat(1, SAMPLES_N, 1).view(-1, STATE_DIM)

        def calculate_loss():
            actions = policy(states_rep, z.view(-1, LATENT_DIM)).view(BATCH_K, SAMPLES_N, ACTION_DIM)
            actions_np = actions.detach().cpu().numpy()
            g_val_np = env.check_feasibility(states_np, actions_np, tolerance=tolerance)
            g_val = torch.FloatTensor(g_val_np).to(DEVICE)

            q_hat = compute_kde_vectorized(actions, support_size=KDE_SUPPORT, sigma=curr_sigma)
            q_hat = q_hat / (q_hat.sum(dim=1, keepdim=True) + 1e-8)
            p_hat = g_val / (g_val.sum(dim=1, keepdim=True) + 1e-8)
            
            m_hat = 0.5 * (q_hat + p_hat)
            js_div = 0.5 * (torch.sum(q_hat * torch.log((q_hat + 1e-8) / (m_hat + 1e-8)), dim=1) + 
                             torch.sum(p_hat * torch.log((p_hat + 1e-8) / (m_hat + 1e-8)), dim=1)).mean()

            boundary_penalty = torch.mean(q_hat * (1.0 - g_val)) 
            dist_penalty = torch.mean(torch.norm(actions - z[:, :, :env.actionDim], dim=-1))
            js_weight = 1.0 + (5.0 * (1.0 - (step / FEASIBILITY_STEPS)))
            return js_div*js_weight + BOUNDARY_COEFF * boundary_penalty + 0.001 * dist_penalty, g_val

        optimizer.zero_grad()

        if DEVICE.type == 'cuda':
            # GPU Path: Use Autocast and Scaler
            with torch.amp.autocast('cuda'):
                loss, g_val = calculate_loss()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # CPU Path: Standard backprop
            loss, g_val = calculate_loss()
            loss.backward()
            optimizer.step()

        scheduler.step()

        if step % 100 == 0:
            success_rate = (g_val > 0.98).float().mean().item()
            curr_lr = optimizer.param_groups[0]['lr']
            avg_g_score = g_val.mean().item()
            pbar.set_description(
                f"Safe:{success_rate:.1%}|"
                f"AvgG:{avg_g_score:.4f}|"
                f"Tol:{tolerance:.2f}|"
                f"LR:{curr_lr:.2e}"
            )
            
            if tolerance <= 1.0 and success_rate > 0.99 and step > 15000:
                print(f"\nTarget achieved at step {step}.")
                break

    torch.save(policy.state_dict(), "feasibility_policy.pth")

if __name__ == "__main__":
    train_feasibility()