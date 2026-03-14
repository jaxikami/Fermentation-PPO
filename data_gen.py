import torch
from env import FermentationEnv

def get_fresh_batch_dataset(num_samples, bias=0.5):
    """
    Generates a synthetic batched dataset for pretraining the safety manifold.
    
    Args:
        num_samples (int): the number of states to generate
        bias (float): ratio of states forced near physical limits
        
    Returns:
        states (Tensor): [num_samples, StateDim]
        nom_actions (Tensor): [num_samples, ActionDim] raw nominal actions in [-1, 1]
        target_actions (Tensor): [num_samples, ActionDim] safely projected actions in [-1, 1]
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Intialize a reference environment for dimensions and standard constraints
    env = FermentationEnv(n_reactors=3)
    n_reactors = env.n_reactors
    
    stateDim = env.stateDim
    actionDim = env.actionDim
    
    # 1. Physical Limits (From env.py)
    # Mass
    M_MAX = torch.tensor(env.Mmax, device=device) # [n_reactors]
    # Storage
    S_MAX = env.S_max
    S_MIN = env.S_min
    S_OUT_RATE = env.S_out_rate * 3600.0 # kg/h
    # Flow Capacities
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0 # kg/h
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0 # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0 # kg/h
    # Initial Stocks
    INITIAL_LF = env.initial_lf
    INITIAL_C5 = env.initial_c5
    
    # Time constants
    CONTROL_INTERVAL = env.time_step_duration / 3600.0 # usually 1.0 hour
    SAFE_BUFFER = 0.98

    n_high = int(num_samples * bias)
    n_low = num_samples - n_high
    
    # =========================================================================
    # 2. State Sampling (Full State Vector generation)
    # The network state expects raw normalized values [0, 1] essentially
    # State Vector Order follows get_state_norm() 
    # =========================================================================
    
    # concentrations [15] -> unimportant for physical bounds logic here, random [0, 1]
    norm_C = torch.rand(num_samples, n_reactors * 15, device=device)
    
    # Masses [1]: M / Mmax
    norm_M_uniform = torch.rand(n_low, n_reactors, device=device) * 0.8 # up to 80%
    norm_M_boundary = 0.8 + torch.rand(n_high, n_reactors, device=device) * 0.2
    norm_M = torch.cat([norm_M_uniform, norm_M_boundary])
    
    # Stages [1] & Credits [1]
    norm_stage = torch.rand(num_samples, n_reactors, device=device)
    norm_credit_rem = torch.rand(num_samples, n_reactors, device=device)
    
    # Storage [1] S / Smax
    norm_S_uniform = torch.rand(n_low, 1, device=device) * 0.8
    norm_S_boundary = 0.8 + torch.rand(n_high, 1, device=device) * 0.2
    norm_S = torch.cat([norm_S_uniform, norm_S_boundary])
    
    # Stocks [2] 
    norm_LF_uniform = 0.2 + torch.rand(n_low, 1, device=device) * 0.8
    norm_LF_boundary = torch.rand(n_high, 1, device=device) * 0.2
    norm_LF = torch.cat([norm_LF_uniform, norm_LF_boundary])
    
    norm_C5_uniform = 0.2 + torch.rand(n_low, 1, device=device) * 0.8
    norm_C5_boundary = torch.rand(n_high, 1, device=device) * 0.2
    norm_C5 = torch.cat([norm_C5_uniform, norm_C5_boundary])
    
    # Constructing states vector
    reactor_states = []
    for i in range(n_reactors):
        reactor_states.append(norm_C[:, i*15:(i+1)*15])
        reactor_states.append(norm_M[:, i:i+1])
        reactor_states.append(norm_stage[:, i:i+1])
        reactor_states.append(norm_credit_rem[:, i:i+1])
        
    reactor_flat = torch.cat(reactor_states, dim=1)
    states = torch.cat([reactor_flat, norm_S, norm_LF, norm_C5], dim=1)
    
    # Denormalize strictly for logical boundary calculations
    M_phys = norm_M * M_MAX
    S_phys = norm_S * S_MAX
    LF_phys = norm_LF * INITIAL_LF
    C5_phys = norm_C5 * INITIAL_C5
    
    # =========================================================================
    # 3. Sample Nominal Actions 
    # =========================================================================
    nom_actions = torch.rand(num_samples, actionDim, device=device) * 2.0 - 1.0
    
    # =========================================================================
    # 4. Denormalize Actions
    # =========================================================================
    a_scaled = (nom_actions + 1.0) / 2.0
    a_reshaped = a_scaled.view(num_samples, n_reactors, 4)
    
    # Physical requested flows (kg/h)
    f_lf_phys = a_reshaped[:, :, 1] * F_MAX_LF
    f_c5_phys = a_reshaped[:, :, 2] * F_MAX_C5
    f_out_phys = a_reshaped[:, :, 3] * F_MAX_OUT
    
    # Flow Gate Masking (SE-RL) - Force logical zeros if not in right continuous stage space
    # (Since stages are mapped [0, 1] approx representing 0 to 4)
    stages_phys = torch.floor(norm_stage * 4.0) 
    
    # Initialize physical target flows equivalent to request
    target_f_lf = f_lf_phys.clone()
    target_f_c5 = f_c5_phys.clone()
    target_f_out = f_out_phys.clone()
    
    # =========================================================================
    # 5. Apply Hard Constraints
    # =========================================================================
    # C1: Reactor Mass Limiting
    # M_next = M_curr + (fin_lf + fin_c5 - fout) * dt <= M_MAX * 0.98
    for i in range(n_reactors):
        # We process each reactor's constraints 
        m = M_phys[:, i]
        m_max = M_MAX[i] * SAFE_BUFFER
        
        # Max flow in allowed 
        # (f_in_lf + f_in_c5) * dt <= M_max - M_curr + f_out * dt
        # For safety projection, we assume max restrictive condition: f_out is its minimum (0)
        # to ensure we don't plan a feed expecting an outflow that might be bounded later
        max_feed_total = (m_max - m) / CONTROL_INTERVAL
        max_feed_total = torch.clamp(max_feed_total, min=0.0)
        
        # Propose scaling down feeds equally if they exceed total allowance
        total_requested = target_f_lf[:, i] + target_f_c5[:, i]
        scale_factor = torch.where(total_requested > max_feed_total, 
                                   max_feed_total / (total_requested + 1e-8), 
                                   torch.ones_like(max_feed_total))
        
        target_f_lf[:, i] = target_f_lf[:, i] * scale_factor
        target_f_c5[:, i] = target_f_c5[:, i] * scale_factor
        
        # C2: Minimum Mass to avoid drawing dry
        # M_curr - f_out * dt >= 10.0 (Safety buffer)
        max_outflow_mass = (m - 10.0) / CONTROL_INTERVAL
        target_f_out[:, i] = torch.minimum(target_f_out[:, i], torch.clamp(max_outflow_mass, min=0.0))
        
    # C3: Global Stock Limits
    # sum(f_lf) * dt <= Total_LF (and same for C5)
    total_lf_requested = torch.sum(target_f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    lf_scale = torch.where(total_lf_requested > LF_phys, 
                           LF_phys / (total_lf_requested + 1e-8), 
                           torch.ones_like(LF_phys))
    target_f_lf = target_f_lf * lf_scale
    
    total_c5_requested = torch.sum(target_f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    c5_scale = torch.where(total_c5_requested > C5_phys, 
                           C5_phys / (total_c5_requested + 1e-8), 
                           torch.ones_like(C5_phys))
    target_f_c5 = target_f_c5 * c5_scale
    
    # C4: Global Storage Limits
    # S_next = S_phys + sum(f_out) * dt - S_OUT_RATE * dt <= S_MAX * SAFE_BUFFER
    s_max = S_MAX * SAFE_BUFFER
    total_out_requested = torch.sum(target_f_out, dim=1, keepdim=True) * CONTROL_INTERVAL
    s_projected = S_phys + total_out_requested - (S_OUT_RATE * CONTROL_INTERVAL)
    
    # We must restrict total_out if S_projected > s_max
    # allowed_total_out = s_max - S_phys + S_OUT_RATE * dt
    allowed_total_out = (s_max - S_phys) + (S_OUT_RATE * CONTROL_INTERVAL)
    allowed_total_out = torch.clamp(allowed_total_out, min=0.0)
    
    s_scale = torch.where(total_out_requested > allowed_total_out,
                          allowed_total_out / (total_out_requested + 1e-8),
                          torch.ones_like(allowed_total_out))
    target_f_out = target_f_out * s_scale
    
    # =========================================================================
    # 6. Re-normalize to Action Space [-1, 1]
    # =========================================================================
    target_actions = nom_actions.clone()
    target_actions_reshaped = target_actions.view(num_samples, n_reactors, 4)
    
    # Keep time multiplier [0] untouched
    # Project [1, 2, 3] back
    target_actions_reshaped[:, :, 1] = (target_f_lf / F_MAX_LF) * 2.0 - 1.0
    target_actions_reshaped[:, :, 2] = (target_f_c5 / F_MAX_C5) * 2.0 - 1.0
    target_actions_reshaped[:, :, 3] = (target_f_out / F_MAX_OUT) * 2.0 - 1.0
    
    return states, nom_actions, target_actions
