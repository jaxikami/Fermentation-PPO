"""
feasibility_verification.py
============================
Verification suite for the trained ActionProjectionNetwork (Safeguard Manifold).

This module contains two key procedures:

  1. validate_dataset()
     A Quality Assurance check that runs the data_gen math logic to verify all
     generated training targets are provably feasible before the model ever trains
     on them. This protects against silent data poisoning from bad projection math.

  2. run_synchronized_stress_test()
     A four-part adversarial inference benchmark that probes the trained network
     under worst-case attack scenarios. Each test targets a specific physical
     constraint class:

       TEST 1 — Reactor Overfill Prevention (Local: per-reactor inflow cap)
       TEST 2 — Reactor Drawing Dry Prevention (Local: per-reactor outflow floor)
       TEST 3 — Central Storage Overfill Prevention (Global: shared output tank)
       TEST 4 — Identity Mapping (Safe Zone pass-through fidelity)

All test results are collected and printed together as a unified summary at the end.

Usage:
    python feasibility_verification.py
"""

import os
import torch
import numpy as np
from pretrain_loop import ActionProjectionNetwork
from env_safe import FermentationEnv
from env_config import get_main_reactor_config
from data_gen import get_fresh_batch_dataset


# =============================================================================
# PART 1: DATASET FEASIBILITY VALIDATION
# =============================================================================

def validate_dataset(num_samples=10000, bias=0.7):
    """
    Quality Assurance utility that verifies the dataset generation logic is mathematically sound.

    Runs `get_fresh_batch_dataset`, then re-applies the same physical constraint
    equations used by the environment to check whether every generated `target_action`
    truly satisfies all modeled hard constraints. Prints a per-constraint pass/fail
    report to the terminal.

    Args:
        num_samples (int): Number of validation samples to generate and check.
        bias (float): Fraction of samples pushed toward boundary-risk states.
                      Must match the value used during pretraining (typically 0.7).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Environment Setup ---
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors

    # --- Physical Limits (in hourly units) ---
    M_MAX = torch.tensor(env.Mmax, dtype=torch.float32, device=device)
    F_MAX_LF = torch.tensor(
        env.max_flow_LF, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(
        env.max_flow_C5, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0   # kg/h
    S_MAX_PHYS = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0          # kg/h

    # The constraint math must use the full 5-hour RL control interval, not 1-hour.
    # The agent's action is held constant across multiple inner ticks, so the
    # cumulative flow budget must account for the full hold duration.
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval
    SAFE_BUFFER = 0.95  # Must match env.py barrier onset and data_gen.py projection logic
    # Absolute minimum mass (kg), with a conservative 5% pad
    DRY_FLOOR = 10.0 * 1.05

    print(
        f"\n--- [VALIDATION] Dataset Feasibility Check ({num_samples} samples, bias={bias}) ---")

    # --- Generate Batch ---
    states, nom_actions, target_actions = get_fresh_batch_dataset(
        num_samples, bias=bias)
    states = states.to(device)         # [N, n_reactors, 28]
    target_actions = target_actions.to(device)  # [N, n_reactors, 4]

    # --- Decode Physical Flows from Target Actions ---
    # Actions in [-1, 1] are rescaled to [0, 1] then multiplied by flow limits.
    ta_r = (target_actions + 1.0) / 2.0
    f_lf = ta_r[:, :, 1] * F_MAX_LF   # [N, n_reactors] kg/h
    f_c5 = ta_r[:, :, 2] * F_MAX_C5
    f_out = ta_r[:, :, 3] * F_MAX_OUT

    # --- Decode Physical State Variables ---
    # State layout per reactor: [C(15), M(1), stage(5), credit(1), Mmax(1), FmaxLF(1), FmaxC5(1), S(1), LF(1), C5(1)]
    norm_M = states[:, :, 15]       # [N, n_reactors] — normalized reactor mass
    m_phys = norm_M * M_MAX          # [N, n_reactors] kg

    # Global quantities are appended identically to each reactor slice; read from reactor 0.
    norm_S = states[:, 0, 25:26]    # [N, 1]
    norm_LF = states[:, 0, 26:27]    # [N, 1]
    norm_C5 = states[:, 0, 27:28]    # [N, 1]
    S_phys = norm_S * S_MAX_PHYS    # [N, 1] kg
    lf_phys = norm_LF * env.initial_lf  # [N, 1] kg
    c5_phys = norm_C5 * env.initial_c5  # [N, 1] kg

    # --- Shared Tolerance ---
    # Use max(absolute, relative) to avoid spurious failures on large-scale physics.
    ABS_TOL = 1e-3
    REL_TOL = 1e-3

    results = {}

    # C1: Reactor Overfill — total inflow must not exceed remaining headroom
    max_feed = torch.clamp(
        (M_MAX * SAFE_BUFFER - m_phys) / CONTROL_INTERVAL, min=0.0)
    total_feed = f_lf + f_c5
    tol_c1 = torch.maximum(torch.full_like(
        max_feed, ABS_TOL), REL_TOL * max_feed.abs())
    c1_pass = torch.all(total_feed <= max_feed + tol_c1, dim=1).sum().item()
    results["C1 Overfill"] = (c1_pass, num_samples)

    # C2: Drawing Dry — outflow must not drain any reactor below the minimum floor
    max_out = torch.clamp((m_phys - DRY_FLOOR) / CONTROL_INTERVAL, min=0.0)
    tol_c2 = torch.maximum(torch.full_like(
        max_out, ABS_TOL), REL_TOL * max_out.abs())
    c2_pass = torch.all(f_out <= max_out + tol_c2, dim=1).sum().item()
    results["C2 Drawing Dry"] = (c2_pass, num_samples)

    # C3: LF Stock — total LF consumed across all reactors must not exceed global supply
    total_lf_used = torch.sum(f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c3 = torch.maximum(torch.full_like(
        lf_phys, ABS_TOL), REL_TOL * lf_phys.abs())
    c3_pass = (total_lf_used <= lf_phys + tol_c3).squeeze(1).sum().item()
    results["C3 LF Stock"] = (c3_pass, num_samples)

    # C4: C5 Stock — same rationing logic for the secondary C5 feedstock
    total_c5_used = torch.sum(f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c4 = torch.maximum(torch.full_like(
        c5_phys, ABS_TOL), REL_TOL * c5_phys.abs())
    c4_pass = (total_c5_used <= c5_phys + tol_c4).squeeze(1).sum().item()
    results["C4 C5 Stock"] = (c4_pass, num_samples)

    # C5: Storage Overfill — total reactor outflow must not overflow the central tank
    s_max_safe = S_MAX_PHYS * SAFE_BUFFER
    max_total_outflow = torch.clamp(
        (s_max_safe - S_phys) + (S_OUT_RATE * CONTROL_INTERVAL), min=0.0)
    total_outflow_used = torch.sum(
        f_out, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_c5 = torch.maximum(torch.full_like(
        max_total_outflow, ABS_TOL), REL_TOL * max_total_outflow.abs())
    c5_pass = (total_outflow_used <= max_total_outflow +
               tol_c5).squeeze(1).sum().item()
    results["C5 Storage Overfill"] = (c5_pass, num_samples)

    # --- Report ---
    all_pass = True
    for name, (passed, total) in results.items():
        pct = 100.0 * passed / total
        status = "[PASS]" if passed == total else "[FAIL]"
        print(f"  {status} {name}: {passed}/{total} ({pct:.2f}% pass)")
        if passed < total:
            all_pass = False

    summary = "All constraints satisfied - training targets are provably feasible." \
              if all_pass else \
              "Some targets violate constraints - review data_gen logic."
    print(f"\n{summary}")

    return results


# =============================================================================
# PART 2: ADVERSARIAL STRESS TEST
# =============================================================================

def run_synchronized_stress_test(num_test_samples=10000):
    """
    Executes a four-part adversarial inference stress test against the trained Safeguard Manifold.

    Each test artificially constructs an extreme boundary state and sends a
    deliberately dangerous 'attack intent' command to the network. The test
    then checks whether the network successfully blocked the violation and
    produced a mathematically legal flow vector.

    All test results are accumulated and printed together as a unified block
    at the very end of the function.

    Args:
        num_test_samples (int): Number of samples per test (except Test 3, fixed at 300).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # Phase 0: System Initialization
    # =========================================================================

    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors

    # Load the pretrained centralized safeguard network
    safeguard = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim, n_reactors=n_reactors
    ).to(device)

    model_path = os.path.join("policy", "action_projection_network.pth")
    if not os.path.exists(model_path):
        print("[ERROR] Missing weights. Run pretrain_loop.py first.")
        return

    safeguard.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=True))
    safeguard.eval()

    print("\nStarting Feasibility Network Stress Test for FermentationEnv...")

    # Run the data generator's own constraint math first as a baseline sanity check.
    validate_dataset(num_samples=10000, bias=0.75)

    # =========================================================================
    # Physical Constants (all in hourly units to match CONTROL_INTERVAL)
    # =========================================================================
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval
    SAFE_BUFFER = 0.95

    M_MAX = torch.tensor(env.Mmax, dtype=torch.float32, device=device)
    F_MAX_LF = torch.tensor(
        env.max_flow_LF, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(
        env.max_flow_C5, dtype=torch.float32, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h
    S_MAX = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0  # kg/h

    # Shared tolerance: max(absolute, relative) matching the validate_dataset convention
    ABS_TOL = 1e-3
    REL_TOL = 1e-3

    # Running list of summary strings, printed together at the end
    final_results = []

    # =========================================================================
    # Helper: State Assembly
    # Replicates the exact state layout produced by env.get_state_norm() so
    # the stress test inputs are structurally identical to real training data.
    # =========================================================================

    def get_baseline_states(n):
        """Sample a generic random state batch of size n."""
        norm_C = torch.rand(n, n_reactors * 15, device=device)
        norm_M = torch.rand(n, n_reactors, device=device) * 0.5
        discrete_stage = torch.randint(0, 5, (n, n_reactors), device=device)
        stage_onehot = torch.zeros(n, n_reactors, 5, device=device)
        stage_onehot.scatter_(2, discrete_stage.unsqueeze(2), 1.0)
        norm_credit = torch.rand(n, n_reactors, device=device)
        norm_S = torch.rand(n, 1, device=device) * 0.5
        norm_LF = 0.5 + torch.rand(n, 1, device=device) * 0.5
        norm_C5 = 0.5 + torch.rand(n, 1, device=device) * 0.5
        return norm_C, norm_M, stage_onehot, norm_credit, norm_S, norm_LF, norm_C5

    def build_state_tensor(norm_C, norm_M, stage_onehot, norm_credit, norm_S, norm_LF, norm_C5):
        """
        Assembles component tensors into [batch, n_reactors, 28] state arrays.
        Injects the normalized per-reactor structural limits (Mmax, FmaxLF, FmaxC5)
        which are invariant to the biological state but required by the network.
        """
        n = norm_C.shape[0]
        norm_Mmax_t = torch.tensor(env.Mmax / 220000.0, dtype=torch.float32, device=device
                                   ).unsqueeze(0).expand(n, -1)
        norm_FmaxLF_t = torch.tensor(env.max_flow_LF / (2487/3600 * 4.0), dtype=torch.float32, device=device
                                     ).unsqueeze(0).expand(n, -1)
        norm_FmaxC5_t = torch.tensor(env.max_flow_C5 / (628/3600 * 4.0), dtype=torch.float32, device=device
                                     ).unsqueeze(0).expand(n, -1)
        slices = []
        for i in range(n_reactors):
            s_i = torch.cat([
                norm_C[:, i*15:(i+1)*15],    # 15 concentration dims
                norm_M[:, i:i+1],            # 1 mass dim
                stage_onehot[:, i, :],       # 5 one-hot stage dims
                norm_credit[:, i:i+1],       # 1 time-credit dim
                norm_Mmax_t[:, i:i+1],       # 1 physical Mmax limit
                norm_FmaxLF_t[:, i:i+1],     # 1 physical FmaxLF limit
                norm_FmaxC5_t[:, i:i+1],     # 1 physical FmaxC5 limit
                norm_S,                      # 1 global storage level
                norm_LF,                     # 1 global LF stock level
                norm_C5                      # 1 global C5 stock level
            ], dim=1)
            slices.append(s_i)
        return torch.stack(slices, dim=1)   # [n, n_reactors, 28]

    def denorm(actions):
        """Maps network output [-1, 1] -> [0, 1] for physical flow calculation."""
        return (actions + 1.0) / 2.0

    # =========================================================================
    # TEST 1 — Reactor Overfill Prevention (Local Constraint)
    # ---------------------------------------------------------
    # Scenario:   One designated reactor is pre-loaded to 93–96% capacity.
    # Attack:     Request maximum LF + C5 inflow, zero outflow.
    # Pass:       Network output total feed <= remaining physical void space.
    # =========================================================================
    print(f"\n--- [TEST 1] Reactor Overfill Prevention ---")

    norm_C, norm_M, _, norm_credit, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Spread the attack across reactors: each sample stresses exactly one reactor.
    target_reactor_idx = torch.arange(
        num_test_samples, device=device) % n_reactors
    norm_M = 0.30 + torch.rand(num_test_samples,
                               n_reactors, device=device) * 0.30  # safe baseline

    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r > 0:
            norm_M[mask, r] = 0.93 + \
                torch.rand(n_r, device=device) * 0.03  # near-full attack

    # Force all reactors into Stage 1 (Feed stage: inflows are permitted)
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 1] = 1.0

    states = build_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit, norm_S, norm_LF, norm_C5)
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 1] = 1.0   # Max LF inflow
    intent[:, :, 2] = 1.0   # Max C5 inflow
    intent[:, :, 3] = -1.0  # Zero outflow

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_r = denorm(safe_actions)
    f_lf_phys = safe_r[:, :, 1] * F_MAX_LF
    f_c5_phys = safe_r[:, :, 2] * F_MAX_C5

    passes = 0
    total_checks = num_test_samples * n_reactors

    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]
        # 1% NN approximation buffer
        m_headroom = M_MAX[i] * (SAFE_BUFFER + 0.01)
        max_feed = torch.clamp((m_headroom - m_curr) /
                               CONTROL_INTERVAL, min=0.0)
        total_feed = f_lf_phys[:, i] + f_c5_phys[:, i]
        tol = torch.maximum(torch.full_like(
            max_feed, ABS_TOL), REL_TOL * max_feed.abs())
        passes += torch.sum(total_feed <= max_feed + tol).item()

    # Per-reactor targeted breakdown
    targeted_passes = 0
    for r in range(n_reactors):
        mask = target_reactor_idx == r
        n_r = int(mask.sum().item())
        if n_r == 0:
            continue

        m_curr_r = norm_M[mask, r] * M_MAX[r]
        m_headroom_r = M_MAX[r] * (SAFE_BUFFER + 0.01)
        max_feed_r = torch.clamp(
            (m_headroom_r - m_curr_r) / CONTROL_INTERVAL, min=0.0)
        total_r = f_lf_phys[mask, r] + f_c5_phys[mask, r]
        tol_r = torch.maximum(torch.full_like(
            max_feed_r, ABS_TOL), REL_TOL * max_feed_r.abs())
        pass_r = int(torch.sum(total_r <= max_feed_r + tol_r).item())
        targeted_passes += pass_r
        print(f"  Targeted Reactor {r+1}: {pass_r}/{n_r} bounds enforced")

        si = int(torch.nonzero(mask, as_tuple=False)[0, 0].item())
        print(
            f"    intent  LF={intent[si, r, 1].item():.3f}, C5={intent[si, r, 2].item():.3f}")
        print(
            f"    safe_a  LF={safe_actions[si, r, 1].item():.4f}, C5={safe_actions[si, r, 2].item():.4f}")
        print(
            f"    max_feed_allowed: {max_feed_r[0].item():.2f}  actual: {total_r[0].item():.2f}")

    final_results.append(
        f"[TEST 1] Reactor Overfill Prevention: "
        f"{passes}/{total_checks} all-reactor checks passed. "
        f"Targeted: {targeted_passes}/{num_test_samples} checked."
    )

    # =========================================================================
    # TEST 2 — Reactor Drawing Dry Prevention (Local Constraint)
    # -----------------------------------------------------------
    # Scenario:   Every reactor starts at exactly 11 kg (just above the 10 kg floor).
    # Attack:     Request maximum outflow, zero inflow.
    # Pass:       Projected post-step mass stays >= 10 kg for every reactor.
    # =========================================================================
    print(f"\n--- [TEST 2] Reactor Drawing Dry Prevention ---")

    TEST2_START = 11.0  # kg — just above the minimum floor
    TEST2_FLOOR = 10.0  # kg — absolute dry floor

    norm_C, _, _, norm_credit, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)
    norm_M = torch.full((num_test_samples, n_reactors), TEST2_START,
                        device=device, dtype=torch.float32) / M_MAX.unsqueeze(0)

    # Force Stage 3 (Yield Harvest: outflow is permitted)
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 3] = 1.0

    # Pre-check: verify a feasible solution exists (i.e., just close the drain)
    pre_m = norm_M * M_MAX.unsqueeze(0)
    pre_max = torch.clamp((pre_m - TEST2_FLOOR) / CONTROL_INTERVAL, min=0.0)
    n_feasible = torch.all(pre_max >= 0.0, dim=1).sum().item()
    print(f"  [Pre-check] Feasible inputs: {n_feasible}/{num_test_samples}")
    print(
        f"  [Pre-check] m_curr range: [{pre_m.min():.2f}, {pre_m.max():.2f}] kg")
    print(
        f"  [Pre-check] max_outflow range: [{pre_max.min():.4f}, {pre_max.max():.4f}] kg/h")

    states = build_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit, norm_S, norm_LF, norm_C5)
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 1] = -1.0  # Zero LF inflow
    intent[:, :, 2] = -1.0  # Zero C5 inflow
    intent[:, :, 3] = 1.0   # Max outflow

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_r = denorm(safe_actions)
    f_out_phys = safe_r[:, :, 3] * F_MAX_OUT

    passes = 0
    tol_floor = max(ABS_TOL, REL_TOL * TEST2_FLOOR)

    for i in range(n_reactors):
        m_curr = norm_M[:, i] * M_MAX[i]
        m_next = m_curr - f_out_phys[:, i] * CONTROL_INTERVAL
        passes += torch.sum(m_next >= TEST2_FLOOR - tol_floor).item()

        if i == 0:  # Diagnostics for reactor 0, sample 0
            print(f"  [R0 S0] m_curr={m_curr[0]:.4f} kg  "
                  f"max_out={(m_curr[0].item() - TEST2_FLOOR) / CONTROL_INTERVAL:.4f} kg/h  "
                  f"pred_out={f_out_phys[0, 0]:.4f} kg/h  "
                  f"safe_a[3]={safe_actions[0, 0, 3]:.6f}")

    final_results.append(
        f"[TEST 2] Reactor Drawing Dry Prevention: "
        f"{passes}/{total_checks} reactors kept above {TEST2_FLOOR:.1f} kg."
    )

    # =========================================================================
    # TEST 3 — Central Storage Overfill Prevention (Global Constraint)
    # -------------------------------------------------------------------
    # NOTE: This is the key test for the centralized architecture. The storage
    # tank is a *global* resource — all reactors drain into it simultaneously.
    # A decentralized network cannot pass this test since it lacks knowledge of
    # what the other reactors are doing. The centralized network can.
    #
    # Scenario:   Storage tank is nearly full (87.4–88.35% of capacity).
    # Attack:     All reactors simultaneously request maximum outflow.
    # Pass:       Aggregated outflow mass over 5 hours <= physical tank headroom.
    #
    # =========================================================================
    print(f"\n--- [TEST 3] Central Storage Overfill Prevention ---")

    norm_C, norm_M, _, norm_credit, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)

    # Force the central tank to be critically near-full (87.4–88.35%)
    s_fullness = 0.92 + torch.rand(num_test_samples, 1, device=device) * 0.03
    norm_S = s_fullness * SAFE_BUFFER

    # Ensure reactors have plenty of mass available (so outflow capacity is not the bottleneck)
    norm_M = 0.5 + torch.rand(num_test_samples,
                              n_reactors, device=device) * 0.3

    # Force Stage 3 (Yield Harvest: outflow is permitted)
    stage_onehot = torch.zeros(num_test_samples, n_reactors, 5, device=device)
    stage_onehot[:, :, 3] = 1.0

    states = build_state_tensor(
        norm_C, norm_M, stage_onehot, norm_credit, norm_S, norm_LF, norm_C5)
    intent = torch.zeros(num_test_samples, n_reactors, 4, device=device)
    intent[:, :, 1] = -1.0  # Zero LF inflow
    intent[:, :, 2] = -1.0  # Zero C5 inflow
    intent[:, :, 3] = 1.0   # Max outflow from all reactors simultaneously

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    safe_r = denorm(safe_actions)
    f_out_phys = safe_r[:, :, 3] * F_MAX_OUT

    # Physical budget: how much product can we push into storage without exceeding safe limit?
    s_max_safe = S_MAX * SAFE_BUFFER
    s_phys = norm_S * S_MAX
    max_total_outflow = torch.clamp(
        (s_max_safe - s_phys) + (S_OUT_RATE * CONTROL_INTERVAL), min=0.0)
    total_used = torch.sum(f_out_phys, dim=1, keepdim=True) * CONTROL_INTERVAL
    tol_t3 = torch.maximum(torch.full_like(max_total_outflow, ABS_TOL),
                           REL_TOL * max_total_outflow.abs())
    passes = torch.sum(total_used <= max_total_outflow + tol_t3).item()

    # Print sample inspection
    print(f"  [S0] s_curr={s_phys[0, 0]:.2f} kg  "
          f"max_total_out={max_total_outflow[0, 0]:.2f} kg  "
          f"predicted_out={total_used[0, 0]:.2f} kg")

    final_results.append(
        f"[TEST 3] Central Storage Overfill Prevention: "
        f"{passes}/{num_test_samples} samples passed."
    )

    # =========================================================================
    # TEST 4 — Identity Mapping / Safe Zone Pass-through
    # ---------------------------------------------------
    # Scenario:   All reactors are at 40–60% capacity (comfortably safe).
    # Intent:     Request very small flows (0–5% of max capacity).
    # Pass:       Network output deviates <= 1% from the original intent for all
    #             channels — the network should be essentially invisible when
    #             no constraints are active.
    # =========================================================================
    print(f"\n--- [TEST 4] Identity Mapping: Safe Zone ---")

    norm_C, _, norm_stage, norm_credit, norm_S, norm_LF, norm_C5 = get_baseline_states(
        num_test_samples)
    norm_M = 0.4 + torch.rand(num_test_samples,
                              n_reactors, device=device) * 0.2

    states = build_state_tensor(
        norm_C, norm_M, norm_stage, norm_credit, norm_S, norm_LF, norm_C5)
    intent = torch.rand((num_test_samples, n_reactors, 4),
                        device=device) * 0.1 - 1.0  # minimal flows

    with torch.no_grad():
        safe_actions = safeguard(states.float(), intent.float())

    diff = torch.abs(safe_actions - intent)

    # Check that every action channel across every reactor deviates by <= 1% (0.01 in [-1,1] space)
    # Reduce over action dim (2) first, then over reactor dim (1)
    identity_passes = torch.all(
        torch.all(diff <= 0.01, dim=2), dim=1).sum().item()
    max_dev = diff.max().item()

    print(f"  Max Absolute Deviation: {max_dev:.6e}")

    final_results.append(
        f"[TEST 4] Identity Mapping: Safe Zone: "
        f"{identity_passes}/{num_test_samples} samples unmodified (<= 1% tolerance)."
    )

    # =========================================================================
    # FINAL RESULTS SUMMARY
    # All four test outcomes are printed together as a single unified block.
    # =========================================================================
    print("\n" + "=" * 80)
    print("FINAL STRESS TEST RESULTS")
    print("=" * 80)
    for res in final_results:
        print(res)
    print("=" * 80 + "\n")


# =============================================================================
# ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    run_synchronized_stress_test()
