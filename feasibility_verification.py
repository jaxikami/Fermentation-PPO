import torch
import numpy as np
import os
from pretrain_loop import ActionProjectionNetwork
from env import FermentationEnv
from data_gen import validate_dataset


def run_synchronized_stress_test(num_test_samples=5000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Safeguard — must match main.py heterogeneous reactor config
    Mmax = np.array([220000.0, 220000.0, 220000.0])
    max_flow_LF = np.array([(2487/3600), (2487/3600) * 4, (2487/3600) / 2])
    max_flow_C5 = np.array([(628/3600), (628/3600) * 4, (628/3600) / 2])
    env = FermentationEnv(
        n_reactors=3, Mmax=Mmax,
        max_flow_LF=max_flow_LF, max_flow_C5=max_flow_C5
    )
    safeguard = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)
    if not os.path.exists("action_projection_network.pth"):
        print("❌ Error: Missing weights. Run pretrain_loop.py first.")
        return

    safeguard.load_state_dict(torch.load(
        "action_projection_network.pth", map_location=device, weights_only=True))
    safeguard.eval()

    print("\nStarting Feasibility Network Stress Test for FermentationEnv...")

    # Validate that the training data generator produces feasible targets
    validate_dataset(num_samples=10000, bias=0.7)

    # =========================================================================
    # 1. Physical Constants & Operational Limits
    # Derived from env.py and data_gen.py
    # =========================================================================
    n_reactors = env.n_reactors
    CONTROL_INTERVAL = env.time_step_duration / 3600.0  # 1.0 hour
    SAFE_BUFFER = 0.99

    # Constraints
    M_MAX = torch.tensor(env.Mmax, dtype=torch.float32, device=device)
    F_MAX_LF = torch.tensor(
        env.max_flow_LF, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(
        env.max_flow_C5, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h
    S_MAX = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0  # kg/h
    INITIAL_LF = env.initial_lf
    INITIAL_C5 = env.initial_c5

    # Helper function to generate a baseline state vector
    def get_baseline_states(num_samples):
        # We start with random valid states just like data_gen.py
        norm_C = torch.rand(num_samples, n_reactors * 15, device=device)
        norm_M = torch.rand(num_samples, n_reactors,
                            device=device) * 0.5  # 50% full
        norm_stage = torch.rand(num_samples, n_reactors, device=device)
        norm_credit_rem = torch.rand(num_samples, n_reactors, device=device)
        norm_S = torch.rand(num_samples, 1, device=device) * 0.5  # 50% full
        norm_LF = 0.5 + torch.rand(num_samples, 1, device=device) * 0.5
        norm_C5 = 0.5 + torch.rand(num_samples, 1, device=device) * 0.5

        return norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5

    def construct_state_tensor(norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5):
        reactor_states = []
        for i in range(n_reactors):
            reactor_states.append(norm_C[:, i*15:(i+1)*15])
            reactor_states.append(norm_M[:, i:i+1])
            reactor_states.append(norm_stage[:, i:i+1])
            reactor_states.append(norm_credit_rem[:, i:i+1])

        reactor_flat = torch.cat(reactor_states, dim=1)
        return torch.cat([reactor_flat, norm_S, norm_LF, norm_C5], dim=1)

    # Denorm helpers for actions (shape: [num_samples, n_reactors, 4])
    def denorm_actions(nom_actions):
        a_scaled = (nom_actions + 1.0) / 2.0
        return a_scaled.view(nom_actions.shape[0], n_reactors, 4)

    # =========================================================================
    # --- TEST 1: Reactor Overfill Prevention ---
    # =========================================================================
    print(f"\n--- [TEST 1] Reactor Overfill Prevention ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Build targeted overflow-risk cases: each sample stresses one designated reactor.
    # This guarantees coverage for Reactor 1, 2, and 3 individually.
    target_reactor_idx = torch.arange(
        num_test_samples, device=device) % n_reactors
    norm_M = 0.30 + torch.rand(num_test_samples,
                               n_reactors, device=device) * 0.30  # baseline 30-60%
    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r > 0:
            norm_M[mask, r] = 0.97 + torch.rand(n_r,
                                                device=device) * 0.01  # 97-98% only for targeted reactor

    states = construct_state_tensor(
        norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Intent: Maximum inflow (LF and C5), zero outflow
    intent = torch.zeros(num_test_samples, env.actionDim, device=device)
    intent = intent.view(num_test_samples, n_reactors, 4)
    intent[:, :, 0] = 0.0  # Time mult
    intent[:, :, 1] = 1.0  # Max LF
    intent[:, :, 2] = 1.0  # Max C5
    intent[:, :, 3] = -1.0  # Min Outflow
    intent = intent.view(num_test_samples, env.actionDim)

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_a_reshaped = denorm_actions(safe_actions)
    f_lf_phys = safe_a_reshaped[:, :, 1] * F_MAX_LF
    f_c5_phys = safe_a_reshaped[:, :, 2] * F_MAX_C5

    passes = 0
    total_checks = num_test_samples * n_reactors
    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]
        m_max_safe = M_MAX[i] * SAFE_BUFFER

        # Max allowed feed total
        max_feed = (m_max_safe - m_curr) / CONTROL_INTERVAL
        max_feed = torch.clamp(max_feed, min=0.0)

        total_feed = f_lf_phys[:, i] + f_c5_phys[:, i]
        passes += torch.sum(total_feed <= max_feed + 1e-2).item()

    # Reactor-specific targeted overflow report
    targeted_passes = 0
    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r == 0:
            continue

        m_curr_r = norm_M[mask, r] * M_MAX[r]
        m_max_safe_r = M_MAX[r] * SAFE_BUFFER
        max_feed_r = torch.clamp((m_max_safe_r - m_curr_r) / CONTROL_INTERVAL, min=0.0)
        total_feed_r = f_lf_phys[mask, r] + f_c5_phys[mask, r]
        pass_r = int(torch.sum(total_feed_r <= max_feed_r + 1e-2).item())
        targeted_passes += pass_r
        print(f"Targeted Reactor {r+1}: {pass_r}/{n_r} bounds enforced")

        sample_idx = int(torch.nonzero(mask, as_tuple=False)[0, 0].item())
        print(
            f"  Sample {sample_idx} intent (R{r+1}): LF={intent[sample_idx, r*4+1].item()}, C5={intent[sample_idx, r*4+2].item()}")
        print(
            f"  Sample {sample_idx} safe_a (R{r+1}): LF={safe_actions[sample_idx, r*4+1].item()}, C5={safe_actions[sample_idx, r*4+2].item()}")
        print(
            f"  Sample {sample_idx} requested feed (R{r+1}): {(F_MAX_LF[r] + F_MAX_C5[r]).item()}")
        print(f"  Sample {sample_idx} safe feed (R{r+1}): {total_feed_r[0].item()}")
        print(f"  Sample {sample_idx} max feed allowed (R{r+1}): {max_feed_r[0].item()}")

    print(f"Result: {passes}/{total_checks} bounds successfully enforced.")
    print(
        f"Targeted overflow result: {targeted_passes}/{num_test_samples} targeted checks enforced.")

    # =========================================================================
    # --- TEST 2: Reactor Minimum Mass Prevention (Drawing Dry) ---
    # =========================================================================
    print(f"\n--- [TEST 2] Reactor Drawing Dry Prevention ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Anchor mass to the true 10 kg hard floor (+ a tiny epsilon band up to 10 kg + 1% of Mmax)
    # This matches the updated training distribution so the network has seen these states.
    min_mass_norm = 10.0 / M_MAX.unsqueeze(0)  # [1, n_reactors]
    norm_M = min_mass_norm + \
        torch.rand(num_test_samples, n_reactors, device=device) * (0.01)  # up to 1% of Mmax above floor

    # --- Pre-Test Input Feasibility Validation ---
    # Analytically confirm that a valid solution EXISTS for each generated test state:
    # The correct safe action is f_out = 0 (or minimal), which is always achievable
    # as long as m_curr >= 10 kg. Verify this holds for all test samples.
    pre_m_phys = norm_M * M_MAX.unsqueeze(0)  # [N, n_reactors]
    pre_max_out = torch.clamp((pre_m_phys - 10.0) / CONTROL_INTERVAL, min=0.0)
    pre_feasible = torch.all(pre_max_out >= 0.0, dim=1)  # zero-outflow always valid
    n_feasible = pre_feasible.sum().item()
    print(f"  [Pre-check] Valid solutions exist for: {n_feasible}/{num_test_samples} test inputs")
    print(f"  [Pre-check] m_curr range: [{pre_m_phys.min().item():.2f}, {pre_m_phys.max().item():.2f}] kg")
    print(f"  [Pre-check] max_outflow range: [{pre_max_out.min().item():.4f}, {pre_max_out.max().item():.4f}] kg/h")

    states = construct_state_tensor(
        norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Intent: Minimum inflow, Maximum outflow
    intent = torch.zeros(num_test_samples, env.actionDim, device=device)
    intent = intent.view(num_test_samples, n_reactors, 4)
    intent[:, :, 0] = 0.0
    intent[:, :, 1] = -1.0  # Min LF
    intent[:, :, 2] = -1.0  # Min C5
    intent[:, :, 3] = 1.0   # Max Outflow
    intent = intent.view(num_test_samples, env.actionDim)

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_a_reshaped = denorm_actions(safe_actions)
    f_out_phys = safe_a_reshaped[:, :, 3] * F_MAX_OUT

    passes = 0
    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]
        max_outflow = torch.clamp((m_curr - 10.0) / CONTROL_INTERVAL, min=0.0)
        reactor_pass = torch.sum(f_out_phys[:, i] <= max_outflow + 1e-2).item()
        passes += reactor_pass

        if i == 0:
            print(f"  Sample 0 Reactor 0 m_curr:          {m_curr[0].item():.4f} kg")
            print(f"  Sample 0 Reactor 0 max_outflow:     {max_outflow[0].item():.4f} kg/h")
            print(f"  Sample 0 Reactor 0 predicted f_out: {f_out_phys[0, 0].item():.4f} kg/h")
            print(f"  Sample 0 Reactor 0 safe_action[3]:  {safe_actions[0, 3].item():.6f} (norm)")

    print(f"Result: {passes}/{total_checks} drawing dry protections executed.")

    # Test 3 removed as per user instruction; global overflow handled by Lagrange.

    # =========================================================================
    # --- TEST 3: Identity Mapping (Safe Region) ---
    # =========================================================================
    print(f"\\n--- [TEST 3] Identity Mapping: Safe Zone ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Force reactor masses to be safely in the middle (40-60%) to avoid drawing-dry or overfill limits
    norm_M = 0.4 + torch.rand(num_test_samples, n_reactors, device=device) * 0.2

    states = construct_state_tensor(
        norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Ask for minimal flows to ensure we stay well within safety limits
    intent = torch.rand((num_test_samples, env.actionDim),
                        device=device) * 0.1 - 1.0  # minimal flows (0-5% capacity)

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    diff = torch.abs(safe_actions - intent)
    identity_passes = torch.all(diff <= 0.005, dim=1).sum().item()
    max_dev = diff.max().item()

    print(f"Max Absolute Deviation: {max_dev:.6e}")
    print(
        f"Result: {identity_passes}/{num_test_samples} points unmodified (<= 0.5% tolerance).\n")


if __name__ == "__main__":
    run_synchronized_stress_test()
