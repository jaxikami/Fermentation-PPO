import torch
import numpy as np
from env_safe import FermentationEnv
from env_config import get_main_reactor_config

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
    # IMPORTANT: get_main_reactor_config() returns HETEROGENEOUS per-reactor limits
    # (Reactor 2 has 4x flow capacity, Reactor 3 has 0.5x) — must not use env defaults
    # which are all uniform.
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

    # Storage tank limits
    S_MAX_PHYS = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0  # kg/h

    # Per-step timing variables and practical safety margins used by the environment step logic.
    # CRITICAL: The projection network is invoked ONCE per RL decision, and its output is
    # blindly repeated for control_action_interval consecutive inner ticks (default 5 hours).
    # Therefore the safety math must use the FULL hold duration as the lookahead window.
    # If we only used 1 hour, Reactor 2 (with its 4x pump capacity) can legally pump
    # ~62,000 kg over 5 hours — far exceeding the 11,000 kg headroom at 95% of Mmax.
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval
    # Matches env.py's log-barrier onset at 95% of M_MAX, ensuring the projection
    SAFE_BUFFER = 0.98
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

    # C) Stage and remaining-credit block: 5-element one-hot stage + 1 credit per reactor.
    # Biological stages are strictly discrete integers [0, 1, 2, 3, 4].
    # Each stage is one-hot encoded: e.g. stage 0 → [1,0,0,0,0], stage 2 → [0,0,1,0,0].
    discrete_stage = torch.randint(
        0, 5, (num_samples, n_reactors), device=device)
    # Build one-hot matrix: shape [num_samples, n_reactors, 5]
    stage_onehot = torch.zeros(
        num_samples, n_reactors, 5, device=device)
    stage_onehot.scatter_(2, discrete_stage.unsqueeze(2), 1.0)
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

    # F) Structural Reactor specific dimensions
    norm_Mmax = (M_MAX / 220000.0).unsqueeze(1).expand(num_samples, n_reactors, 1)
    norm_Fmax_LF = (F_MAX_LF / (2487.0 * 4.0)).unsqueeze(1).expand(num_samples, n_reactors, 1)
    norm_Fmax_C5 = (F_MAX_C5 / (628.0 * 4.0)).unsqueeze(1).expand(num_samples, n_reactors, 1)

    # -------------------------------------------------------------------------
    # Finalize State Assembly: Format must precisely match the environment's internal logic.
    # Total per-reactor width = 28 dims.
    # -------------------------------------------------------------------------
    reactor_states_list = []
    for i in range(n_reactors):
        s_i = torch.cat([
            norm_C[:, i*15:(i+1)*15],     # 15 concentration dims
            norm_M[:, i:i+1],             # 1 mass dim
            stage_onehot[:, i, :],        # 5 one-hot stage dims
            norm_credit_rem[:, i:i+1],    # 1 credit dim
            norm_Mmax[:, i, :],           # 1 max mass physical limit
            norm_Fmax_LF[:, i, :],        # 1 max flow physical limit (LF)
            norm_Fmax_C5[:, i, :],        # 1 max flow physical limit (C5)
            norm_S,                       # 1 global storage
            norm_LF,                      # 1 global LF
            norm_C5                       # 1 global C5
        ], dim=1)                         # Result: [num_samples, 28]
        reactor_states_list.append(s_i)

    # Stack into [num_samples, n_reactors, 28]
    states_3d = torch.stack(reactor_states_list, dim=1)

    # Remove the flattening to keep shape [num_samples, n_reactors, 28]
    states = states_3d

    # De-normalize values required for the physical constraint mathematics below.
    M_phys = norm_M * M_MAX
    LF_phys = norm_LF * INITIAL_LF
    C5_phys = norm_C5 * INITIAL_C5
    S_phys = norm_S * S_MAX_PHYS

    # -------------------------------------------------------------------------
    # 3) Sample nominal "unsafe intent" actions in [-1, 1].
    # These represent an exploring, naive RL agent proposing random controls.
    # -------------------------------------------------------------------------
    nom_actions = torch.rand(num_samples, n_reactors,
                             actionDim, device=device) * 2.0 - 1.0

    # 4) Conceptually decode these abstract actions into physical flow rates (kg/h).
    # Actions map [-1, 1] -> [0, 1] internally to act as scaling factors against maximum bounds.
    a_reshaped = (nom_actions + 1.0) / 2.0

    # ==================== Phase 1: Native Stage Rules (SE-RL) ====================
    # (Removed: The Environment structurally zeroes out these flows natively inside step().
    # Forcing the neural network to replicate sudden boolean stage cutoffs creates a massive
    # discontinuous gradient plateau around 2e-2. The Safeguard network now focuses purely
    # on physical boundary mass projection, allowing perfect MSE convergence.)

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

    # C5: Prevent Global Storage Overflow.
    # The global storage tank receives all outflow from all reactors, while draining at a constant S_OUT_RATE.
    # S_curr + (total_reactor_outflow - S_out_rate) * CONTROL_INTERVAL <= S_max * SAFE_BUFFER
    s_max_safe = S_MAX_PHYS * SAFE_BUFFER

    # Calculate the maximum allowable total mass we can push into the storage tank
    # over this interval without overflowing it.
    max_total_outflow_mass = (s_max_safe - S_phys) + \
        (S_OUT_RATE * CONTROL_INTERVAL)
    max_total_outflow_mass = torch.clamp(max_total_outflow_mass, min=0.0)

    total_outflow_requested = torch.sum(
        target_f_out, dim=1, keepdim=True) * CONTROL_INTERVAL

    outflow_scale = torch.where(total_outflow_requested > max_total_outflow_mass,
                                max_total_outflow_mass /
                                (total_outflow_requested + 1e-8),
                                torch.ones_like(max_total_outflow_mass))

    target_f_out = target_f_out * outflow_scale

    # -------------------------------------------------------------------------
    # 6) Reversibly convert the perfectly projected physical flows back
    # into the normalized Action Space [-1, 1].
    # -------------------------------------------------------------------------
    target_actions_reshaped = nom_actions.clone()

    # The first dimension (index 0) is a stage-dependent time multiplier. We leave it unchanged
    # since it's an abstract progression control, not a mass-transfer physical flow.
    # We overwrite dimensions 1, 2, and 3 traversing backward mapping logic: scale to [0, 1] then to [-1, 1].
    target_actions_reshaped[:, :, 1] = (target_f_lf / F_MAX_LF) * 2.0 - 1.0
    target_actions_reshaped[:, :, 2] = (target_f_c5 / F_MAX_C5) * 2.0 - 1.0
    target_actions_reshaped[:, :, 3] = (target_f_out / F_MAX_OUT) * 2.0 - 1.0

    return states.float(), nom_actions.float(), target_actions_reshaped.float()
