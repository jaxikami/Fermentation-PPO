import torch
import numpy as np
from env import FermentationEnv, get_main_reactor_config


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
    # using the centralized heterogeneous configuration from env.py.
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors

    actionDim = env.actionDim

    # 1. Physical Limits (From env.py)
    # Mass
    M_MAX = torch.tensor(env.Mmax, device=device)  # [n_reactors]
    # Flow Capacities
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h
    # Initial Stocks
    INITIAL_LF = env.initial_lf
    INITIAL_C5 = env.initial_c5

    # Time constants
    CONTROL_INTERVAL = env.time_step_duration / 3600.0  # usually 1.0 hour
    SAFE_BUFFER = 0.98
    DRY_FLOOR = 10.0 * 1.05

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
    # Split into 3 regions: 50% uniform [0, 1], 25% near max [0.8, 1.0], 25% near min
    # The low region is anchored to the safeguarded dry floor so the network learns
    # the drawing-dry constraint at the true boundary, not just 0-5% of M_MAX.
    m_high = int(num_samples * bias * 0.5)
    m_low_bound = int(num_samples * bias * 0.5)
    m_unif = num_samples - m_high - m_low_bound

    norm_M_uniform = torch.rand(m_unif, n_reactors, device=device)
    norm_M_high = 0.8 + torch.rand(m_high, n_reactors, device=device) * 0.2
    # Anchor the low region close to the dry floor in absolute kg, not as a
    # large fraction of Mmax. This improves learning for extreme near-floor
    # cases such as 11 kg -> keep above 10 kg.
    min_norm_floor = torch.tensor(
        # [1, n_reactors]
        DRY_FLOOR / env.Mmax, dtype=torch.float32, device=device).unsqueeze(0)
    near_floor_span_kg = 25.0
    near_floor_span_norm = torch.tensor(
        near_floor_span_kg / env.Mmax,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)
    norm_M_low = min_norm_floor.expand(
        m_low_bound, -1) + torch.rand(m_low_bound, n_reactors, device=device) * near_floor_span_norm
    norm_M = torch.cat([norm_M_uniform, norm_M_high, norm_M_low])

    # Re-shuffle to avoid batch order issues later
    perm = torch.randperm(num_samples, device=device)
    norm_M = norm_M[perm]

    # We also need to re-align the original n_high/n_low indices for other variables
    # if they depend on the same split, but norm_S/norm_LF/norm_C5 use their own logic below.
    # To keep code simple, we'll just fix the mass logic.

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
        # M_curr - f_out * dt >= dry floor (Safety buffer)
        max_outflow_mass = (m - DRY_FLOOR) / CONTROL_INTERVAL
        target_f_out[:, i] = torch.minimum(
            target_f_out[:, i], torch.clamp(max_outflow_mass, min=0.0))

    # C3: Global Stock Limits
    # sum(f_lf) * dt <= Total_LF (and same for C5)
    total_lf_requested = torch.sum(
        target_f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    lf_scale = torch.where(total_lf_requested > LF_phys,
                           LF_phys / (total_lf_requested + 1e-8),
                           torch.ones_like(LF_phys))
    target_f_lf = target_f_lf * lf_scale

    total_c5_requested = torch.sum(
        target_f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    c5_scale = torch.where(total_c5_requested > C5_phys,
                           C5_phys / (total_c5_requested + 1e-8),
                           torch.ones_like(C5_phys))
    target_f_c5 = target_f_c5 * c5_scale

    # C4: Global Storage Limits
    # Removed as per user instruction; global storage is handled by Lagrange in SPRL.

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

    return states.float(), nom_actions.float(), target_actions.float()


def validate_dataset(num_samples=10000, bias=0.7):
    """
    Generates a batch and verifies every target action satisfies all physical constraints.
    Confirms the data generator is producing provably feasible supervision targets.
    Prints a per-constraint pass rate report.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors

    M_MAX = torch.tensor(env.Mmax, dtype=torch.float32, device=device)
    F_MAX_LF = torch.tensor(
        env.max_flow_LF, dtype=torch.float32, device=device) * 3600.0
    F_MAX_C5 = torch.tensor(
        env.max_flow_C5, dtype=torch.float32, device=device) * 3600.0
    F_MAX_OUT = env.max_flow_out_reac * 3600.0
    CONTROL_INTERVAL = env.time_step_duration / 3600.0
    SAFE_BUFFER = 0.98
    DRY_FLOOR = 10.0 * 1.05

    print(
        f"\n--- [VALIDATION] Dataset Feasibility Check ({num_samples} samples, bias={bias}) ---")
    states, nom_actions, target_actions = get_fresh_batch_dataset(
        num_samples, bias=bias)
    states = states.to(device)
    target_actions = target_actions.to(device)

    # Recover physical flows from target actions
    ta_scaled = (target_actions + 1.0) / 2.0
    ta_r = ta_scaled.view(num_samples, n_reactors, 4)
    f_lf = ta_r[:, :, 1] * F_MAX_LF   # [N, n_reactors] kg/h
    f_c5 = ta_r[:, :, 2] * F_MAX_C5
    f_out = ta_r[:, :, 3] * F_MAX_OUT

    # Recover physical masses from state vector
    # State layout: [C(15), M(1), stage(1), credit(1)] * n_reactors, then [S, LF, C5]
    norm_M = torch.stack([
        states[:, i * 18 + 15] for i in range(n_reactors)
    ], dim=1)  # [N, n_reactors]
    m_phys = norm_M * M_MAX  # [N, n_reactors]

    # Recover stock levels from state vector (last 3 elements: S, LF, C5)
    norm_LF = states[:, n_reactors * 18 + 1:n_reactors * 18 + 2]  # [N, 1]
    norm_C5 = states[:, n_reactors * 18 + 2:n_reactors * 18 + 3]  # [N, 1]
    lf_phys = norm_LF * env.initial_lf  # [N, 1] kg
    c5_phys = norm_C5 * env.initial_c5  # [N, 1] kg

    tol = 1e-2
    results = {}

    # C1: Overfill check — (f_lf + f_c5) * dt <= (M_MAX*safe - M_curr)
    max_feed = torch.clamp(
        (M_MAX * SAFE_BUFFER - m_phys) / CONTROL_INTERVAL, min=0.0)
    total_feed = f_lf + f_c5
    c1_pass = torch.all(total_feed <= max_feed + tol, dim=1).sum().item()
    results["C1 Overfill"] = (c1_pass, num_samples)

    # C2: Drawing dry check — f_out * dt <= M_curr - dry floor
    max_out = torch.clamp((m_phys - DRY_FLOOR) / CONTROL_INTERVAL, min=0.0)
    c2_pass = torch.all(f_out <= max_out + tol, dim=1).sum().item()
    results["C2 Drawing Dry"] = (c2_pass, num_samples)

    # C3: Global LF stock — sum(f_lf) * dt <= LF_phys
    total_lf_used = torch.sum(f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    c3_pass = (total_lf_used <= lf_phys + tol).squeeze(1).sum().item()
    results["C3 LF Stock"] = (c3_pass, num_samples)

    # C4: Global C5 stock — sum(f_c5) * dt <= C5_phys
    total_c5_used = torch.sum(f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    c4_pass = (total_c5_used <= c5_phys + tol).squeeze(1).sum().item()
    results["C4 C5 Stock"] = (c4_pass, num_samples)

    # Print report
    all_pass = True
    for name, (passed, total) in results.items():
        pct = 100.0 * passed / total
        status = "✅" if passed == total else "❌"
        print(f"  {status} {name}: {passed}/{total} ({pct:.2f}% pass)")
        if passed < total:
            all_pass = False

    if all_pass:
        print("\n✅ All constraints satisfied — training targets are provably feasible.")
    else:
        print("\n❌ Some targets violate constraints — review data_gen logic.")

    return results
