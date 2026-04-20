"""
Quick diagnostic to isolate why projection fails at 0% on stress tests.
Checks gradient flow, margin correlation, and per-step progress.
"""
import torch
import numpy as np
from train_am import ActionProjectionNetwork
from am_data_gen import _generate_raw_batch
from env_safe import FermentationEnv
from env_config import get_main_reactor_config
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg = get_main_reactor_config()
env = FermentationEnv(
    n_reactors=3, Mmax=cfg['Mmax'],
    max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
)

model = ActionProjectionNetwork(
    state_dim=env.stateDim, action_dim=env.actionDim).to(device)
policy_path = os.path.join("policy", "action_projection_network.pth")
model.load_state_dict(torch.load(policy_path, map_location=device, weights_only=True))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

n_reactors = env.n_reactors
M_MAX = torch.tensor(env.Mmax, device=device)
BACKOFF = 0.05
SAFE_BUFFER = 1.0 - BACKOFF

# --- Test 2 scenario: Stage 1, near-full reactor, max feed ---
N = 10
states, _, _, _, _, _, _, _ = _generate_raw_batch(N, bias=0.0)
states[:, :, 16:21] = torch.tensor([0., 1., 0., 0., 0.], device=device)
for i in range(n_reactors):
    states[:, i, 15] = (0.90 + torch.rand(N, device=device) * 0.08) * SAFE_BUFFER

for i in range(n_reactors):
    states[:, i, 25] = 0.3 + torch.rand(N, device=device) * 0.3

actions = torch.zeros(N, n_reactors, env.actionDim, device=device)
actions[:, :, 0] = 0.0
actions[:, :, 1] = 1.0  # max LF
actions[:, :, 2] = 1.0  # max C5
actions[:, :, 3] = -1.0

print("=" * 60)
print("DIAGNOSTIC: Test 2 Overflow Projection — 10 samples")
print("=" * 60)

# 1) Initial classification
with torch.no_grad():
    logit_init, margin_init = model(states, actions)
    p_init = torch.sigmoid(logit_init)
    print(f"\nInitial p(safe): {p_init.tolist()}")
    print(f"Initial margin:  {margin_init.tolist()}")

# 2) Check gradient flow
a_var = actions.clone().requires_grad_(True)
logit, margin = model(states, a_var)
margin.sum().backward()
print(f"\nGradient shape: {a_var.grad.shape}")
print(f"Gradient L2 norm per sample: {a_var.grad.norm(dim=-1)}")
print(f"Gradient values (sample 0):\n{a_var.grad[0]}")

# 3) Check stage mask
stage_mask = FermentationEnv.get_action_mask(states)
print(f"\nStage mask (sample 0):\n{stage_mask[0]}")

# 4) Masked gradient
grad_masked = a_var.grad * stage_mask
grad_masked[:, :, 0] = 0.0
print(f"\nMasked gradient (sample 0):\n{grad_masked[0]}")
print(f"Masked gradient L2 norm: {grad_masked.norm(dim=-1)}")

# 5) Step-by-step projection trace
print("\n--- Step-by-step projection ---")
a = actions.clone().detach()
lr = 0.25
threshold = 0.85

for step in range(10):
    a_var = a.clone().requires_grad_(True)
    logit, margin = model(states, a_var)
    p = torch.sigmoid(logit)
    
    margin.sum().backward()
    
    with torch.no_grad():
        grad = a_var.grad.clone()
        grad[:, :, 0] = 0.0
        grad = grad * stage_mask
        
        at_lower = (a_var.data <= -0.999) & (grad < 0)
        at_upper = (a_var.data >= 0.999) & (grad > 0)
        grad[at_lower | at_upper] = 0.0
        
        grad_norm = grad.norm(dim=-1, keepdim=True)
        
        p_min = p.min().item()
        unsafe_ratio = max(0.0, (threshold - p_min) / max(threshold, 1e-6))
        severity_scale = 0.35 + 1.65 * unsafe_ratio
        decay = 1.0 / np.sqrt(step + 1.0)
        
        grad_dir = grad / (grad_norm + 1e-8)
        trust_scale = torch.clamp(grad_norm, max=1.0)
        step_tensor = lr * severity_scale * decay * trust_scale
        
        a = a_var.data + step_tensor * grad_dir
        a = torch.clamp(a, -1.0, 1.0)
        
        print(f"  Step {step:3d} | p_min={p_min:.4f} p_mean={p.mean().item():.4f} "
              f"| grad_norm_mean={grad_norm.mean().item():.6f} "
              f"| step_size={step_tensor.mean().item():.6f} "
              f"| a[:,0,1:3] = {a[0, 0, 1:3].tolist()}")

# 6) Final check
with torch.no_grad():
    logit_final, margin_final = model(states, a)
    p_final = torch.sigmoid(logit_final)
    print(f"\nFinal p(safe): {p_final.tolist()}")
    print(f"Final a[0,:,1:] (LF, C5, out): {a[0, :, 1:]}")

# 7) Physical check
DRY_FLOOR_VALIDATE = 10.0 * (1.0 + 0.05)  # validate_am.py value
DRY_FLOOR_TRAIN = 50.0 * (1.0 + 0.05)     # am_data_gen.py value

F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0
F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0
F_MAX_OUT = env.max_flow_out_reac * 3600.0
S_MAX_PHYS = env.S_max
S_OUT_RATE = env.S_out_rate * 3600.0
CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * env.control_action_interval

norm_M = states[:, :, 15]
M_phys = norm_M * M_MAX
norm_S = states[:, 0, 25:26]
S_phys = norm_S * S_MAX_PHYS

a_rescaled = (a + 1.0) / 2.0
f_lf = a_rescaled[:, :, 1] * F_MAX_LF * stage_mask[:, :, 1]
f_c5 = a_rescaled[:, :, 2] * F_MAX_C5 * stage_mask[:, :, 2]
f_out = a_rescaled[:, :, 3] * F_MAX_OUT * stage_mask[:, :, 3]

M_next = M_phys + (f_lf + f_c5 - f_out) * CONTROL_INTERVAL
total_outflow_mass = torch.sum(f_out, dim=1, keepdim=True) * CONTROL_INTERVAL
S_next = S_phys + total_outflow_mass - S_OUT_RATE * CONTROL_INTERVAL

print(f"\n--- Physical Check (after projection) ---")
print(f"Overflow? (M_next > M_MAX*0.95): {(M_next > M_MAX * SAFE_BUFFER).any(dim=1).tolist()}")
print(f"Underflow? (M_next < DRY_FLOOR_validate={DRY_FLOOR_VALIDATE}): {(M_next < DRY_FLOOR_VALIDATE).any(dim=1).tolist()}")
print(f"Underflow? (M_next < DRY_FLOOR_train={DRY_FLOOR_TRAIN}): {(M_next < DRY_FLOOR_TRAIN).any(dim=1).tolist()}")
