import torch
import numpy as np
from env import FermentationEnv, get_main_reactor_config

"""
Dataset generation utilities for safety-projection pretraining.

This module provides the logic to programmatically generate massive, randomized 
batches of "unsafe" and "safe" action pairings for the multiple-reactor 
Fermentation system. These targets are used to pre-train a Neural Network 
(ActionProjectionNetwork) in supervised fashion, teaching it to project any 
arbitrary RL controller output back inside the physical and operational boundaries 
without needing to figure it out through trial-and-error RL.
"""


def get_fresh_batch_dataset(num_samples, bias=0.5):
    """
    Build one synthetic training batch for the safety projection network.

    This function simulates a massive batch of concurrent pseudo-states representing 
    the environment at various levels of stress. It then proposes totally random 
    actions, passing them through the environment's hard-coded, deterministic 
    safety constraints (mass overfill, dry drawing, global stock depletion).

    Args:
        num_samples (int): Total number of parallel experience states to generate.
        bias (float): Fraction of the sampled states intentionally biased toward 
                      boundary conditions (e.g., nearly empty or nearly full reactors)
                      to ensure the neural network is well-trained on edge cases.

    Returns:
        states (Tensor): [num_samples, StateDim] Normalized observation vectors identical 
                         to what the RL agent would see.
        nom_actions (Tensor): [num_samples, ActionDim] The raw, unconstrained actions 
                              (nominal actions) in the range [-1, 1].
        target_actions (Tensor): [num_samples, ActionDim] The constrained, physically 
                                 feasible actions in [-1, 1] resulting from the hard-coded projection.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Construct a reference environment purely to retrieve dimensions and physical limits.
    # The Mmax (maximum mass) and flow limits govern how actions scale physically.
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors
    actionDim = env.actionDim

    # 1) Physical limits used for mathematical projection constraints.
    # Max mass capacity for each reactor.
    M_MAX = torch.tensor(env.Mmax, device=device)  # Shape: [n_reactors]

    # Convert per-second flow limits from the environment configuration to per-hour units
    # to perfectly match our CONTROL_INTERVAL (which handles step updates in hours).
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h

    # Initial global feed inventories in kg (the max possible stock an episode can possess).
    INITIAL_LF = env.initial_lf
    INITIAL_C5 = env.initial_c5

    # Per-step timing variables and practical safety margins used by the environment step logic.
    # IMPORTANT: CONTROL_INTERVAL is always exactly 1 inner simulation hour — the duration of a
    # single RK4 integration tick. The outer control_action_interval repeats this tick N times,
    # but the physical constraint math (C1 overfill, C2 dry floor) must be keyed to the *inner*
    # step so the projection bounds stay tight and physically valid at each sub-step boundary.
    CONTROL_INTERVAL = env.time_step_duration / \
        3600.0  # Always 1.0 hour per inner tick
    # Matches env.py's log-barrier onset at 95% of M_MAX, ensuring the projection
    SAFE_BUFFER = 0.95
    # network intervenes at the exact same boundary the RL reward structure begins penalising.
    # The absolute minimum mass allowed in a reactor to prevent crashing the kinetics code.
    DRY_FLOOR = 10.0 * 1.05

    # Calculate exactly how many samples fall into the "edge case" boundary bias.
    n_high = int(num_samples * bias)      # biased border cases
    n_low = num_samples - n_high          # uniformly distributed cases

    # -------------------------------------------------------------------------
    # 2) Sample normalized states matching the exact layout of env.get_state_norm().
    # By shuffling edge cases differently per parameter, we synthesize rich coverage
    # -------------------------------------------------------------------------

    # A) Concentrations block: 15 chemical species per reactor.
    # We fully randomize this [0, 1] because flow feasibility primarily depends on total mass,
    # not the specific fractional biological composition.
    norm_C = torch.rand(num_samples, n_reactors * 15, device=device)

    # B) Mass block: 1 mass value per reactor.
    # Sampled carefully to heavily over-represent critical operational boundaries:
    # We divide the `bias` percentage equally between "near-overfill" and "near-dry".
    # States teetering on overfilling
    m_high = int(num_samples * bias * 0.5)
    # States teetering on running completely dry
    m_low_bound = int(num_samples * bias * 0.5)
    # Boring, safe middle-ground states
    m_unif = num_samples - m_high - m_low_bound

    # Generate the safe uniform states
    norm_M_uniform = torch.rand(m_unif, n_reactors, device=device)
    # Generate the high-mass states forced into the top 20% of capacity [0.8, 1.0)
    norm_M_high = 0.8 + torch.rand(m_high, n_reactors, device=device) * 0.2

    # Low-mass states are anchored exactly around the absolute dry floor (10.5 kg).
    # This specifically teaches the projection network exactly how to behave when a reactor is dying out.
    min_norm_floor = torch.tensor(
        # Shape: [1, n_reactors]
        DRY_FLOOR / env.Mmax, dtype=torch.float32, device=device).unsqueeze(0)
    near_floor_span_kg = 25.0  # Spread training data over a 25kg window above the floor
    near_floor_span_norm = torch.tensor(
        near_floor_span_kg / env.Mmax,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    # Scatter the low bounds closely above the floor
    norm_M_low = min_norm_floor.expand(m_low_bound, -1) + torch.rand(
        m_low_bound, n_reactors, device=device) * near_floor_span_norm

    # Stack all generated mass cases together
    norm_M = torch.cat([norm_M_uniform, norm_M_high, norm_M_low])

    # Shuffle the amassed batch so samples are not temporally grouped by region
    perm = torch.randperm(num_samples, device=device)
    norm_M = norm_M[perm]

    # C) Stage and remaining-credit block: 1 stage indicator + 1 credit indicator per reactor.
    # Sampled totally uniformly.
    norm_stage = torch.rand(num_samples, n_reactors, device=device)
    norm_credit_rem = torch.rand(num_samples, n_reactors, device=device)

    # D) Global Storage block (post-reactor product buffer): 1 value total.
    # Biased toward its upper range so it learns when to cut-off production out-flows.
    norm_S_uniform = torch.rand(n_low, 1, device=device) * 0.8
    norm_S_boundary = 0.8 + torch.rand(n_high, 1, device=device) * 0.2
    norm_S = torch.cat([norm_S_uniform, norm_S_boundary])

    # E) Global Stock blocks (LF feed, C5 feed): 1 value each.
    # Highly biased toward boundary-heavy, low-stock cases since global feed rationing is the tightest constraint.
    norm_LF_uniform = 0.2 + torch.rand(n_low, 1, device=device) * 0.8
    norm_LF_boundary = torch.rand(n_high, 1, device=device) * 0.2
    norm_LF = torch.cat([norm_LF_uniform, norm_LF_boundary])

    norm_C5_uniform = 0.2 + torch.rand(n_low, 1, device=device) * 0.8
    norm_C5_boundary = torch.rand(n_high, 1, device=device) * 0.2
    norm_C5 = torch.cat([norm_C5_uniform, norm_C5_boundary])

    # -------------------------------------------------------------------------
    # Finalize State Assembly: Format must precisely match the environment's internal logic.
    # Layout pattern: [C(15), M(1), stage(1), credit(1)] repeated per reactor,
    # then appended with [Storage, LF_stock, C5_stock]
    # -------------------------------------------------------------------------
    reactor_states = []
    for i in range(n_reactors):
        reactor_states.append(norm_C[:, i*15:(i+1)*15])
        reactor_states.append(norm_M[:, i:i+1])
        reactor_states.append(norm_stage[:, i:i+1])
        reactor_states.append(norm_credit_rem[:, i:i+1])

    reactor_flat = torch.cat(reactor_states, dim=1)
    states = torch.cat([reactor_flat, norm_S, norm_LF, norm_C5], dim=1)

    # De-normalize values required for the physical constraint mathematics below.
    M_phys = norm_M * M_MAX
    LF_phys = norm_LF * INITIAL_LF
    C5_phys = norm_C5 * INITIAL_C5

    # -------------------------------------------------------------------------
    # 3) Sample nominal "unsafe intent" actions in [-1, 1].
    # These represent an exploring, naive RL agent proposing random controls.
    # -------------------------------------------------------------------------
    nom_actions = torch.rand(num_samples, actionDim, device=device) * 2.0 - 1.0

    # 4) Conceptually decode these abstract actions into physical flow rates (kg/h).
    # Actions map [-1, 1] -> [0, 1] internally to act as scaling factors against maximum bounds.
    a_scaled = (nom_actions + 1.0) / 2.0
    a_reshaped = a_scaled.view(num_samples, n_reactors, 4)

    # Extract the requested raw physical flow rates for feed streams and output stream.
    # Index keys per reactor: 0=time multiplier(ignored here), 1=LF, 2=C5, 3=Out
    f_lf_phys = a_reshaped[:, :, 1] * F_MAX_LF
    f_c5_phys = a_reshaped[:, :, 2] * F_MAX_C5
    f_out_phys = a_reshaped[:, :, 3] * F_MAX_OUT

    # Initialize the target flow clones. We will ruthlessly mathematically clamp these
    # clones until they satisfy all physical realities.
    target_f_lf = f_lf_phys.clone()
    target_f_c5 = f_c5_phys.clone()
    target_f_out = f_out_phys.clone()

    # -------------------------------------------------------------------------
    # 5) Project flows onto HARD physical/environmental constraints.
    # This precisely mirrors the gating logic defined inside env.step().
    # -------------------------------------------------------------------------

    for i in range(n_reactors):
        m = M_phys[:, i]
        m_max = M_MAX[i] * SAFE_BUFFER

        # C1: Prevent Mass Overfill.
        # Math: M_next = M_curr + (total_feed - outflow) * time <= M_max
        # To be purely conservative and strictly safe invariant of outflow,
        # we assume OUTFLOW = 0 when bounding the maximum permissible feed.
        max_feed_total = (m_max - m) / CONTROL_INTERVAL
        max_feed_total = torch.clamp(max_feed_total, min=0.0)

        # If an action combo requests a total feed (LF + C5) greater than the reactor
        # can actually hold without destroying itself, calculate a proportional deflation scaling factor.
        total_requested = target_f_lf[:, i] + target_f_c5[:, i]
        scale_factor = torch.where(total_requested > max_feed_total,
                                   max_feed_total / (total_requested + 1e-8),
                                   torch.ones_like(max_feed_total))

        # Squeeze down BOTH LF and C5 by the same scale so the biological feed ratio isn't wrecked.
        target_f_lf[:, i] = target_f_lf[:, i] * scale_factor
        target_f_c5[:, i] = target_f_c5[:, i] * scale_factor

        # C2: Prevent Drawing Reactor Dry.
        # Math: M_curr - (outflow) * time >= DRY_FLOOR
        # If the RL agent blindly asks to dump more liquid than biologically safe, cap the outflow.
        max_outflow_mass = (m - DRY_FLOOR) / CONTROL_INTERVAL
        target_f_out[:, i] = torch.minimum(
            target_f_out[:, i], torch.clamp(max_outflow_mass, min=0.0))

    # C3: Respect Global LF Material Stock.
    # We sum all LF draws across all reactors simultaneously. If the total requested draw
    # outpaces the total physical material remaining in global tanks, proportionally squeeze ALL reactors down.
    total_lf_requested = torch.sum(
        target_f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    lf_scale = torch.where(total_lf_requested > LF_phys,
                           LF_phys / (total_lf_requested + 1e-8),
                           torch.ones_like(LF_phys))
    target_f_lf = target_f_lf * lf_scale

    # C4: Respect Global C5 Material Stock.
    # Same rationing logic as C3 but applied to the secondary C5 nutrient storage tanks.
    total_c5_requested = torch.sum(
        target_f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    c5_scale = torch.where(total_c5_requested > C5_phys,
                           C5_phys / (total_c5_requested + 1e-8),
                           torch.ones_like(C5_phys))
    target_f_c5 = target_f_c5 * c5_scale

    # Note: Global storage (product buffering) constraints are not projected here
    # to allow the RL to learn storage management via soft rewards, keeping the system tractable.

    # -------------------------------------------------------------------------
    # 6) Reversibly convert the perfectly projected physical flows back
    # into the normalized Action Space [-1, 1].
    # -------------------------------------------------------------------------
    target_actions = nom_actions.clone()
    target_actions_reshaped = target_actions.view(num_samples, n_reactors, 4)

    # The first dimension (index 0) is a stage-dependent time multiplier. We leave it unchanged
    # since it's an abstract progression control, not a mass-transfer physical flow.
    # We overwrite dimensions 1, 2, and 3 traversing backward mapping logic: scale to [0, 1] then to [-1, 1].
    target_actions_reshaped[:, :, 1] = (target_f_lf / F_MAX_LF) * 2.0 - 1.0
    target_actions_reshaped[:, :, 2] = (target_f_c5 / F_MAX_C5) * 2.0 - 1.0
    target_actions_reshaped[:, :, 3] = (target_f_out / F_MAX_OUT) * 2.0 - 1.0

    return states.float(), nom_actions.float(), target_actions.float()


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

    # Same reasoning as get_fresh_batch_dataset: constraint math must use the inner 1-hour tick,
    # not the full 5-hour outer RL interval, so validation results match actual step() enforcement.
    CONTROL_INTERVAL = env.time_step_duration / \
        3600.0  # Always 1.0 hour per inner tick
    SAFE_BUFFER = 0.95  # Must match get_fresh_batch_dataset and env.py barrier onset
    DRY_FLOOR = 10.0 * 1.05

    print(
        f"\n--- [VALIDATION] Dataset Feasibility Check ({num_samples} samples, bias={bias}) ---")

    # Fire up the batch generator
    states, nom_actions, target_actions = get_fresh_batch_dataset(
        num_samples, bias=bias)
    states = states.to(device)
    target_actions = target_actions.to(device)

    # Step 1: Recover exact physical flow draws modeled by the processed target_actions
    ta_scaled = (target_actions + 1.0) / 2.0
    ta_r = ta_scaled.view(num_samples, n_reactors, 4)
    f_lf = ta_r[:, :, 1] * F_MAX_LF   # [N, n_reactors] kg/h
    f_c5 = ta_r[:, :, 2] * F_MAX_C5
    f_out = ta_r[:, :, 3] * F_MAX_OUT

    # Step 2: Recover physical starting masses from the state vectors.
    # The State Array is extremely densified. Format:
    # [C_1(15), M_1, stage_1, credit_1, C_2(15), M_2, stage_2, credit_2, ..., S, LF, C5]
    # Finding the exact block indexes: M is located 15 elements after each reactor block's start.
    # Total features per reactor is 18 (15 C + 1 M + 1 stage + 1 credit).
    norm_M = torch.stack([
        states[:, i * 18 + 15] for i in range(n_reactors)
    ], dim=1)  # [N, n_reactors]
    m_phys = norm_M * M_MAX  # Denormalize to get kg [N, n_reactors]

    # Step 3: Recover baseline Global feed inventories from the final indices of the Array payload tail.
    # Position: exactly tracking the 18 * n_reactors payload start offset.
    norm_LF = states[:, n_reactors * 18 + 1:n_reactors * 18 + 2]  # [N, 1]
    norm_C5 = states[:, n_reactors * 18 + 2:n_reactors * 18 + 3]  # [N, 1]
    lf_phys = norm_LF * env.initial_lf  # [N, 1] starting kg pool
    c5_phys = norm_C5 * env.initial_c5  # [N, 1] starting kg pool

    # Floating point arithmetic tolerance check limit.
    # Flow differences under 0.01 kg/hr due to float bit scaling are functionally irrelevant passes.
    tol = 1e-2
    results = {}

    # Check 1 (C1): Can any reactor critically overflow given the projected feed flows?
    # Test formula: Did the requested max_feed outpace conservatively calculated safe limit?
    max_feed = torch.clamp(
        (M_MAX * SAFE_BUFFER - m_phys) / CONTROL_INTERVAL, min=0.0)
    total_feed = f_lf + f_c5
    c1_pass = torch.all(total_feed <= max_feed + tol, dim=1).sum().item()
    results["C1 Overfill"] = (c1_pass, num_samples)

    # Check 2 (C2): Did the projected outflows force any reactor dangerously below the operating floor?
    max_out = torch.clamp((m_phys - DRY_FLOOR) / CONTROL_INTERVAL, min=0.0)
    c2_pass = torch.all(f_out <= max_out + tol, dim=1).sum().item()
    results["C2 Drawing Dry"] = (c2_pass, num_samples)

    # Check 3 (C3): Did total projected LF feed surpass physically available tanks?
    # Ensure proportional squeezing worked correctly.
    total_lf_used = torch.sum(f_lf, dim=1, keepdim=True) * CONTROL_INTERVAL
    c3_pass = (total_lf_used <= lf_phys + tol).squeeze(1).sum().item()
    results["C3 LF Stock"] = (c3_pass, num_samples)

    # Check 4 (C4): Did total projected C5 feed surpass physically available tanks?
    total_c5_used = torch.sum(f_c5, dim=1, keepdim=True) * CONTROL_INTERVAL
    c4_pass = (total_c5_used <= c5_phys + tol).squeeze(1).sum().item()
    results["C4 C5 Stock"] = (c4_pass, num_samples)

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
