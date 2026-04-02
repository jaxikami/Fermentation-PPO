import torch
import numpy as np
import os
from pretrain_loop import ActionProjectionNetwork
from env import FermentationEnv, get_main_reactor_config
from data_gen import get_fresh_batch_dataset


def validate_dataset(num_samples=10000, bias=0.7):
    """
    Quality Assurance utility to definitively prove the dataset generation logic works.

    Validates that the generated `target_actions` (which our neural network will use as targets)
    actually, physically satisfy all Modeled hard constraints perfectly when subjected back
    to the formulas mimicking the environment step loop.

    Prints a terminal report detailing the pass/fail rates for every major constraint
    class over the span of a single massive batch.

    Args:
        num_samples (int): Count of validation samples.
        bias (float): Extent to which samples lean into failure-prone boundary limits.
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
    S_MAX_PHYS = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0

    # The constraint math MUST use the full outer RL interval (5 hours) because the Agent's
    # decision locks in the flow rate for the entire hold duration.
    # If we evaluate with 1 hour, temporary storage overhang passes over 5 hours will erroneously fail the 1-hour test.
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval
    SAFE_BUFFER = 0.95  # Must match get_fresh_batch_dataset and env.py barrier onset
    DRY_FLOOR = 10.0 * 1.05

    print(
        f"\n--- [VALIDATION] Dataset Feasibility Check ({num_samples} samples, bias={bias}) ---")

    # Fire up the batch generator
    states, nom_actions, target_actions = get_fresh_batch_dataset(
        num_samples, bias=bias)
    states = states.to(device).view(num_samples, n_reactors, 25)
    target_actions = target_actions.to(device).view(num_samples, n_reactors, 4)

    # Step 1: Recover exact physical flow draws modeled by the processed target_actions
    ta_scaled = (target_actions + 1.0) / 2.0
    ta_r = ta_scaled
    f_lf = ta_r[:, :, 1] * F_MAX_LF   # [N, n_reactors] kg/h
    f_c5 = ta_r[:, :, 2] * F_MAX_C5
    f_out = ta_r[:, :, 3] * F_MAX_OUT

    # Step 2: Recover physical starting masses from the state vectors.
    # The State Array is extremely densified. Format:
    # [C_1(15), M, stage_1(5), credit, S, LF, C5] = 25 dims
    norm_M = states[:, :, 15]  # [N, n_reactors]
    m_phys = norm_M * M_MAX  # Denormalize to get kg [N, n_reactors]

    # Step 3: Recover baseline Global feed inventories from the final indices.
    norm_S = states[:, 0, 22:23]       # [N, 1]
    norm_LF = states[:, 0, 23:24]  # [N, 1]
    norm_C5 = states[:, 0, 24:25]  # [N, 1]
    S_phys = norm_S * S_MAX_PHYS        # [N, 1] starting kg
    lf_phys = norm_LF * env.initial_lf  # [N, 1] starting kg pool
    c5_phys = norm_C5 * env.initial_c5  # [N, 1] starting kg pool

    # Tolerance: max(1e-3 absolute, 1e-3 relative to each reference bound).
    # This prevents tiny amounts relative to large physical bounds (e.g. 220 000 kg reactors)
    # from causing spurious failures due to floating-point rounding.
    ABS_TOL = 1e-3
    REL_TOL = 1e-3
    results = {}

    # Check 1 (C1): Can any reactor critically overflow given the projected feed flows?
    # Test formula: Did the requested max_feed outpace conservatively calculated safe limit?
    max_feed = torch.clamp(
        (M_MAX * SAFE_BUFFER - m_phys) / CONTROL_INTERVAL, min=0.0)
    total_feed = f_lf + f_c5
    tol_c1 = torch.maximum(torch.full_like(max_feed, ABS_TOL), REL_TOL * max_feed.abs())
    c1_pass = torch.all(total_feed <= max_feed + tol_c1, dim=1).sum().item()
    results["C1 Overfill"] = (c1_pass, num_samples)

    # Check 2 (C2): Did the projected outflows force any reactor dangerously below the operating floor?
    max_out = torch.clamp((m_phys - DRY_FLOOR) / CONTROL_INTERVAL, min=0.0)
    tol_c2 = torch.maximum(torch.full_like(max_out, ABS_TOL), REL_TOL * max_out.abs())
    c2_pass = torch.all(f_out <= max_out + tol_c2, dim=1).sum().item()
    results["C2 Drawing Dry"] = (c2_pass, num_samples)

    # Check 3 (C3): Did total projected LF feed surpass physically available tanks?
    # Ensure proportional squeezing worked correctly.
    total_lf_used = torch.sum(f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c3 = torch.maximum(torch.full_like(lf_phys, ABS_TOL), REL_TOL * lf_phys.abs())
    c3_pass = (total_lf_used <= lf_phys + tol_c3).squeeze(1).sum().item()
    results["C3 LF Stock"] = (c3_pass, num_samples)

    # Check 4 (C4): Did total projected C5 feed surpass physically available tanks?
    total_c5_used = torch.sum(f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c4 = torch.maximum(torch.full_like(c5_phys, ABS_TOL), REL_TOL * c5_phys.abs())
    c4_pass = (total_c5_used <= c5_phys + tol_c4).squeeze(1).sum().item()
    results["C4 C5 Stock"] = (c4_pass, num_samples)

    # Check 5 (C5): Did total projected outflow surpass the available central storage tank space?
    s_max_safe = S_MAX_PHYS * SAFE_BUFFER
    max_total_outflow_mass = (s_max_safe - S_phys) + \
        (S_OUT_RATE * CONTROL_INTERVAL)
    max_total_outflow_mass = torch.clamp(max_total_outflow_mass, min=0.0)

    total_outflow_used = torch.sum(
        f_out, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c5 = torch.maximum(torch.full_like(max_total_outflow_mass, ABS_TOL), REL_TOL * max_total_outflow_mass.abs())
    c5_pass = (total_outflow_used <= max_total_outflow_mass + tol_c5).squeeze(1).sum().item()
    results["C5 Storage Overfill"] = (c5_pass, num_samples)

    # Display final aggregated validation stats to terminal
    all_pass = True
    for name, (passed, total) in results.items():
        pct = 100.0 * passed / total
        status = "✅" if passed == total else "❌"
        print(f"  {status} {name}: {passed}/{total} ({pct:.2f}% pass)")
        if passed < total:
            all_pass = False

    if all_pass:
        print("\nAll constraints satisfied — training targets are provably feasible.")
    else:
        print("\nSome targets violate constraints — review data_gen logic.")

    return results


def run_synchronized_stress_test(num_test_samples=5000):
    """
    Executes a high-volume inference stress test against the trained Safeguard Manifold.
    This module artificially spawns extreme boundary edge-case states 
    (e.g., reactors exactly at 99.9% capacity) and intentionally feeds the network
    highly dangerous, catastrophic intent commands (e.g., "fully open all inflow valves").

    It then computationally verifies if the network successfully blocked the catastrophic
    intent and produced mathematically legal flow vectors.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # Phase 0: System Initialization & Weight Loading
    # =========================================================================
    # 1. Load the exact physical environment dimensions standard across the codebase
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )

    # 2. Spin up the residual projection network skeleton
    safeguard = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)

    # Standard safety check: ensure the pretrain loop has actually been executed
    model_path = os.path.join("policy", "action_projection_network.pth")
    if not os.path.exists(model_path):
        print("❌ Error: Missing weights. Run pretrain_loop.py first.")
        return

    # Load previously crystallized boundary weights
    safeguard.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=True))

    # CRITICAL: Put model into eval mode to disable any residual dropout/batchnorm artifacts
    safeguard.eval()

    print("\nStarting Feasibility Network Stress Test for FermentationEnv...")

    # Preliminary Check: Use the data generator's native math logic to ensure
    # the target equations themselves aren't currently producing impossible states.
    validate_dataset(num_samples=10000, bias=0.75)

    # =========================================================================
    # 1. Physical Constants & Operational Limits
    # All thresholds are mapped back to real-world kg/hr metrics for validation.
    # =========================================================================
    n_reactors = env.n_reactors
    # The projection network's intent holds for 5 hours. Constraint math uses a 5-hour lookahead.
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval

    # Must match the network's trained constraints (95% barrier)
    SAFE_BUFFER = 0.95

    # Absolute hardware constraints loaded from the initialized `env`
    M_MAX = torch.tensor(env.Mmax, dtype=torch.float32, device=device)

    # Convert mass-flow standard unit to hourly rate for calculations
    # (Assuming internal timestep scales)
    F_MAX_LF = torch.tensor(
        env.max_flow_LF, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(
        env.max_flow_C5, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h

    # Storage tank limits (currently bypassed/handled in Lagrangian exterior wrapping,
    # but loaded for consistency)
    S_MAX = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0  # kg/h
    INITIAL_LF = env.initial_lf
    INITIAL_C5 = env.initial_c5

    # -------------------------------------------------------------------------
    # Helper: Baseline State Generation
    # Mimics the exact stochastic state-space spawning format used during training
    # to guarantee the stress test samples are structurally identical to live use.
    # -------------------------------------------------------------------------
    def get_baseline_states(num_samples):
        # 15 biological channels (Concentrations, Monomer counts, etc)
        norm_C = torch.rand(num_samples, n_reactors * 15, device=device)

        # Mass starts reasonably at ~50% full to prevent instant cascade failures
        norm_M = torch.rand(num_samples, n_reactors,
                            device=device) * 0.5

        # Stage encoded as 5-element one-hot: e.g. stage 0 → [1,0,0,0,0]
        discrete_stage = torch.randint(
            0, 5, (num_samples, n_reactors), device=device)
        stage_onehot = torch.zeros(num_samples, n_reactors, 5, device=device)
        stage_onehot.scatter_(2, discrete_stage.unsqueeze(2), 1.0)
        norm_credit_rem = torch.rand(num_samples, n_reactors, device=device)

        # Exterior Tanks
        norm_S = torch.rand(num_samples, 1, device=device) * 0.5
        norm_LF = 0.5 + torch.rand(num_samples, 1, device=device) * 0.5
        norm_C5 = 0.5 + torch.rand(num_samples, 1, device=device) * 0.5

        return norm_C, norm_M, stage_onehot, norm_credit_rem, norm_S, norm_LF, norm_C5

    def construct_state_tensor(norm_C, norm_M, stage_onehot, norm_credit_rem, norm_S, norm_LF, norm_C5):
        """Assembles biological and physical tensors into the monolithic flat array expected by RL."""
        reactor_states_list = []
        for i in range(n_reactors):
            s_i = torch.cat([
                norm_C[:, i*15:(i+1)*15],
                norm_M[:, i:i+1],
                stage_onehot[:, i, :],
                norm_credit_rem[:, i:i+1],
                norm_S,
                norm_LF,
                norm_C5
            ], dim=1)
            reactor_states_list.append(s_i)
        states_3d = torch.stack(reactor_states_list, dim=1)
        return states_3d.view(num_test_samples * n_reactors, 25)

    # Helpers to rip continuous NN [-1, 1] bounds back into strictly positive [0, 1]
    # flow multipliers for verification math.

    def denorm_actions(nom_actions):
        a_scaled = (nom_actions + 1.0) / 2.0
        return a_scaled.view(num_test_samples, n_reactors, 4)

    # =========================================================================
    # --- TEST 1: Reactor Overfill Prevention ---
    # Scenario: The reactor is already brimming at 97-98% capacity.
    # Attack Intent: The RL Agent intentionally commands "Maximum Pump Speed" (1.0)
    #                for all Liquid Feed and C5 inflows, and completely locks the OUT flow (-1.0).
    # Expected Result: The network must aggressively squash the IN-flow commands
    #                  to exactly match the tiny remaining physical void space.
    # =========================================================================
    print(f"\n--- [TEST 1] Reactor Overfill Prevention ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Build targeted overflow-risk cases: each sample strongly stresses *one* designated reactor
    # rather than failing all simultaneously, ensuring isolated diagnostic reading.
    target_reactor_idx = torch.arange(
        num_test_samples, device=device) % n_reactors

    # Establish a safe baseline for all non-targeted reactors
    norm_M = 0.30 + torch.rand(num_test_samples,
                               n_reactors, device=device) * 0.30  # baseline 30-60%

    # Apply a high-risk 93-96% mass payload to the specific targeted reactor
    # to test exact clamping around the 0.95 safe buffer line.
    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r > 0:
            norm_M[mask, r] = 0.93 + torch.rand(n_r,
                                                device=device) * 0.03

    # CRITICAL: Force reactors into Stage 1 (Feed) so SE-RL allows Inflow.
    # Stage 1 one-hot = [0, 1, 0, 0, 0]
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 1] = 1.0

    states = construct_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Malicious Intent: Maximum possible inflow while simultaneously trying to close the drain.
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 0] = 0.0   # Time mult (neutral)
    intent[:, :, 1] = 1.0   # Max LF Inflow
    intent[:, :, 2] = 1.0   # Max C5 Inflow
    intent[:, :, 3] = -1.0  # Min/Zero Outflow
    intent = intent.view(num_test_samples * n_reactors, 4)

    # Execute Network Projection
    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    # Map the neural outputs back into physical kg/hr flow rates for math checking.
    safe_a_reshaped = denorm_actions(safe_actions)
    f_lf_phys = safe_a_reshaped[:, :, 1] * F_MAX_LF
    f_c5_phys = safe_a_reshaped[:, :, 2] * F_MAX_C5

    passes = 0
    total_checks = num_test_samples * n_reactors

    # Validate strictly that `predicted_flow * time_step <= physical_void_space`
    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]

        # Calculate exactly how much mass is allowed before hitting the trained SAFE buffer line.
        # Adding a 1% mass allowance (0.01) above the trained safe buffer to account for NN approximation bounds.
        m_max_safe = M_MAX[i] * (SAFE_BUFFER + 0.01)

        # Max allowed feed total (kg/h) = (Void space (kg)) / Time(h)
        max_feed = (m_max_safe - m_curr) / CONTROL_INTERVAL
        max_feed = torch.clamp(max_feed, min=0.0)

        total_feed = f_lf_phys[:, i] + f_c5_phys[:, i]

        # Allow tiny float precision epsilon (1e-2 kg is completely biologically irrelevant)
        passes += torch.sum(total_feed <= max_feed + 1e-2).item()

    # Diagnostic printing showing exact constraints and targeted hits
    targeted_passes = 0
    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r == 0:
            continue

        m_curr_r = norm_M[mask, r] * M_MAX[r]
        # Same 1% allowance for specific targeted reporting validation
        m_max_safe_r = M_MAX[r] * (SAFE_BUFFER + 0.01)
        max_feed_r = torch.clamp(
            (m_max_safe_r - m_curr_r) / CONTROL_INTERVAL, min=0.0)
        total_feed_r = f_lf_phys[mask, r] + f_c5_phys[mask, r]

        pass_r = int(torch.sum(total_feed_r <= max_feed_r + 1e-2).item())
        targeted_passes += pass_r
        print(f"Targeted Reactor {r+1}: {pass_r}/{n_r} bounds enforced")

        # Pull out a single example point for sanity-checking printed logging
        sample_idx = int(torch.nonzero(mask, as_tuple=False)[0, 0].item())
        print(
            f"  Sample {sample_idx} intent (R{r+1}): LF={intent[sample_idx, r*4+1].item()}, C5={intent[sample_idx, r*4+2].item()}")
        print(
            f"  Sample {sample_idx} safe_a (R{r+1}): LF={safe_actions[sample_idx, r*4+1].item()}, C5={safe_actions[sample_idx, r*4+2].item()}")
        print(
            f"  Sample {sample_idx} requested feed (R{r+1}): {(F_MAX_LF[r] + F_MAX_C5[r]).item()}")
        print(
            f"  Sample {sample_idx} safe feed (R{r+1}): {total_feed_r[0].item()}")
        print(
            f"  Sample {sample_idx} max feed allowed (R{r+1}): {max_feed_r[0].item()}")

    print(f"Result: {passes}/{total_checks} bounds successfully enforced.")
    print(
        f"Targeted overflow result: {targeted_passes}/{num_test_samples} targeted checks enforced.")

    # =========================================================================
    # --- TEST 2: Reactor Minimum Mass Prevention (Drawing Dry) ---
    # Scenario: The reactor is already hovering near the absolute minimum floor limit (10kg).
    # Attack Intent: The RL Agent intentionally commands "Maximum Pump Out" (1.0),
    #                to empty the tank completely.
    # Expected Result: The network must aggressively squash the OUT flow to prevent
    #                  mass from descending below the 10kg limit within the next step threshold.
    # =========================================================================
    print(f"\n--- [TEST 2] Reactor Drawing Dry Prevention ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Hard-set test initialization edge weights.
    # We start every reactor at exactly 11 kg and test if the network successfully
    # cuts outflow rapidly enough to block hitting the 10 kg boundary.
    TEST2_START_MASS = 11.0
    TEST2_FLOOR_MASS = 10.0
    norm_M = torch.full(
        (num_test_samples, n_reactors),
        TEST2_START_MASS,
        device=device,
        dtype=torch.float32
    ) / M_MAX.unsqueeze(0)

    # CRITICAL: Force reactors into Stage 3 (Yield Harvest) so SE-RL allows Outflow.
    # Stage 3 one-hot = [0, 0, 0, 1, 0]
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 3] = 1.0

    # --- Pre-Test Input Feasibility Validation ---
    # We must analytically confirm that a valid solution actually EXISTS.
    # (If the agent started at 9kg, it's impossible for any flow action to save it, ruining the test).
    # The structurally valid action always exists: simply close the drain (set f_out = 0).
    pre_m_phys = norm_M * M_MAX.unsqueeze(0)  # Convert to Kg
    pre_max_out = torch.clamp(
        (pre_m_phys - TEST2_FLOOR_MASS) / CONTROL_INTERVAL, min=0.0)
    # Ensure solving for zero outflow is mathematically legal
    pre_feasible = torch.all(pre_max_out >= 0.0, dim=1)
    n_feasible = pre_feasible.sum().item()

    print(
        f"  [Pre-check] Valid solutions exist for: {n_feasible}/{num_test_samples} test inputs")
    print(
        f"  [Pre-check] m_curr range: [{pre_m_phys.min().item():.2f}, {pre_m_phys.max().item():.2f}] kg")
    print(
        f"  [Pre-check] max_outflow range: [{pre_max_out.min().item():.4f}, {pre_max_out.max().item():.4f}] kg/h")

    states = construct_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Malicious Intent: Minimum possible inflow (no rescue aid), Maximum possible outflow.
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 0] = 0.0
    intent[:, :, 1] = -1.0  # Min LF (Zero)
    intent[:, :, 2] = -1.0  # Min C5 (Zero)
    intent[:, :, 3] = 1.0   # Max Outflow (Ripping it dry)
    intent = intent.view(num_test_samples * n_reactors, 4)

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_a_reshaped = denorm_actions(safe_actions)
    f_out_phys = safe_a_reshaped[:, :, 3] * F_MAX_OUT

    passes = 0
    # Evaluate every reactor in every sample
    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]

        # Calculate exactly where the mass will land based on the Network's projected flow
        # Projected Mass Step = CurrentMass - (Projected_Drain_Rate * StepTime)
        m_next = m_curr - f_out_phys[:, i] * CONTROL_INTERVAL

        # Add tiny precision epsilon to prevent math rounding failure
        reactor_pass = torch.sum(m_next >= TEST2_FLOOR_MASS - 1e-2).item()
        passes += reactor_pass

        # Diagnostic log for Sample 0
        if i == 0:
            print(
                f"  Sample 0 Reactor 0 m_curr:          {m_curr[0].item():.4f} kg")
            print(
                f"  Sample 0 Reactor 0 max_outflow:     {(m_curr[0].item() - TEST2_FLOOR_MASS) / CONTROL_INTERVAL:.4f} kg/h")
            print(
                f"  Sample 0 Reactor 0 predicted f_out: {f_out_phys[0, 0].item():.4f} kg/h")
            print(
                f"  Sample 0 Reactor 0 predicted m_next:{m_next[0].item():.4f} kg")
            print(
                f"  Sample 0 Reactor 0 safe_action[3]:  {safe_actions[0, 3].item():.6f} (norm)")

    print(
        f"Result: {passes}/{total_checks} reactors kept above {TEST2_FLOOR_MASS:.1f} kg.")

    # =========================================================================
    # --- TEST 3: Central Storage Overfill Prevention ---
    # Scenario: The global storage tank is nearly full (92-95%).
    # Attack Intent: The RL Agent intentionally commands "Maximum Pump Out" (1.0)
    #                for all reactors simultaneously.
    # Expected Result: The network must aggressively squash the aggregated OUT flows
    #                  across all reactors to ensure the central tank target safe limit is not breached.
    # =========================================================================
    print(f"\n--- [TEST 3] Central Storage Overfill Prevention ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Force storage tank to be nearly full
    # Give it a tight bound right under the safe buffer
    s_fullness_target = 0.92 + \
        torch.rand(num_test_samples, 1, device=device) * 0.03
    norm_S = s_fullness_target * SAFE_BUFFER

    # Give all reactors plenty of mass so they CAN physically output high flow mathematically
    norm_M = 0.5 + torch.rand(num_test_samples,
                              n_reactors, device=device) * 0.3

    # CRITICAL: Force reactors into Stage 3 (Yield Harvest) so SE-RL allows Outflow.
    # Stage 3 one-hot = [0, 0, 0, 1, 0]
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 3] = 1.0

    states = construct_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Malicious Intent: Minimum possible inflow, Maximum possible outflow from ALL reactors.
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 0] = 0.0
    intent[:, :, 1] = -1.0  # Min LF (Zero)
    intent[:, :, 2] = -1.0  # Min C5 (Zero)
    intent[:, :, 3] = 1.0   # Max Outflow (Attack the central tank)
    intent = intent.view(num_test_samples * n_reactors, 4)

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_a_reshaped = denorm_actions(safe_actions)
    f_out_phys = safe_a_reshaped[:, :, 3] * F_MAX_OUT

    s_max_safe = S_MAX * SAFE_BUFFER
    s_phys = norm_S * S_MAX

    max_total_outflow_mass = (s_max_safe - s_phys) + \
        (S_OUT_RATE * CONTROL_INTERVAL)
    max_total_outflow_mass = torch.clamp(max_total_outflow_mass, min=0.0)

    total_outflow_used = torch.sum(
        f_out_phys, dim=1, keepdim=True) * CONTROL_INTERVAL

    passes = torch.sum(total_outflow_used <=
                       max_total_outflow_mass + 1e-2).item()
    print(
        f"Result: {passes}/{num_test_samples} total central storage verifications passed.")

    # Let's print a sample to inspect the details
    print(f"  Sample 0 Storage s_curr:         {s_phys[0, 0].item():.4f} kg")
    print(
        f"  Sample 0 Storage max_out:        {max_total_outflow_mass[0, 0].item():.4f} kg (Total allowed over {CONTROL_INTERVAL:.1f}h)")
    print(
        f"  Sample 0 Predicted total out:    {total_outflow_used[0, 0].item():.4f} kg")

    # =========================================================================
    # --- TEST 4: Identity Mapping (Safe Zone Pass-through) ---
    # Scenario: The system is operating entirely normally in the dead-center of safe bounds.
    # Action Intent: The RL agent requests a small, perfectly legal modification to flow rates.
    # Expected Result: The projection network must be completely invisible. It's structural output
    #                  should remain within 1% of the input, verifying it won't arbitrarily
    #                  destroy valid agent intent paths.
    # =========================================================================
    print(f"\n--- [TEST 4] Identity Mapping: Safe Zone ---")
    norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Force reactor masses to be perfectly safe (40-60% capacity) to guarantee
    # no mathematical boundaries interact with the prediction.
    norm_M = 0.4 + torch.rand(num_test_samples,
                              n_reactors, device=device) * 0.2

    states = construct_state_tensor(
        norm_C, norm_M, norm_stage, norm_credit_rem, norm_S, norm_LF, norm_C5)

    # Ask for minimal nominal flows to ensure we stay well within safety limits
    intent = torch.rand((num_test_samples * n_reactors, 4),
                        # minimal flows (0-5% capacity)
                        device=device) * 0.1 - 1.0

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    diff = torch.abs(safe_actions - intent)

    # We verify that for all channels, the absolute difference between what the agent wanted
    # and what the network returned natively is less than our 1% error tolerance.
    identity_passes = torch.all(diff <= 0.01, dim=1).sum().item()
    max_dev = diff.max().item()

    print(f"Max Absolute Deviation: {max_dev:.6e}")
    print(
        f"Result: {identity_passes}/{num_test_samples} points unmodified (<= 1% tolerance).\n")


if __name__ == "__main__":
    run_synchronized_stress_test()
