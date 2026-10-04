"""Dataset generation for safety boundary classifier pretraining.

This module generates (state, action, is_safe) tuples by sampling random
states and actions, then checking whether the action would cause immediate
constraint violations (reactor overflow/underflow, storage overflow) over
the next control interval using mass-balance forward simulation.

The safety label reflects the MDP-deterministic outcome: given a state and
action held constant for the control_action_interval, would the physical
constraints be violated?
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from env_config import get_main_reactor_config
from env_safe import FermentationEnv

# ─── Global Safety Parameters ────────────────────────────────────────────────
BACKOFF = 0.05
SAFE_BUFFER = 1.0 - BACKOFF
DRY_FLOOR = 50.0 * (1.0 + BACKOFF)


def _generate_raw_batch(num_samples, bias=0.8):
    """Generate a raw, unbalanced synthetic training batch.

    For each sample:
      1. Sample a random boundary-biased state.
      2. Sample a random action in [-1, 1].
      3. Forward-simulate the mass balance over the control interval.
      4. Label safe (1.0) if no constraint is violated, unsafe (0.0) otherwise.

    Three constraints are checked:
      - Reactor Overflow:   M_next > M_MAX * SAFE_BUFFER for any reactor
      - Reactor Underflow:  M_next < DRY_FLOOR for any reactor
      - Storage Overflow:   S_next > S_MAX * SAFE_BUFFER

    Args:
        num_samples: Total number of samples to generate.
        bias: Fraction biased toward boundary conditions.

    Returns:
        A tuple of:
            - states: Tensor [N, n_reactors, state_dim], normalized observation vectors.
            - actions: Tensor [N, n_reactors, action_dim], random actions in [-1, 1].
            - is_safe: Tensor [N], 1.0 if safe, 0.0 if any constraint violated.
            - min_margin: Tensor [N], signed distance to nearest constraint boundary.
            - reactor_overflow: Bool tensor [N], True if any reactor overflows.
            - reactor_underflow: Bool tensor [N], True if any reactor underflows.
            - storage_overflow: Bool tensor [N], True if storage overflows.
            - is_near_boundary_state: Bool tensor [N], True if any physical
              variable is close to a constraint limit (regardless of action
              outcome). Used to separate safe near-boundary samples from safe
              regular samples.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Construct a reference environment to retrieve dimensions and physical limits.
    # IMPORTANT: get_main_reactor_config() returns HETEROGENEOUS per-reactor limits
    # (Reactor 2 has 4x flow capacity, Reactor 3 has 0.5x).
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    n_reactors = env.n_reactors
    actionDim = env.actionDim

    # 1) Physical limits used for mass-balance safety checks.
    M_MAX = torch.tensor(env.Mmax, device=device)  # Shape: [n_reactors]
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0  # kg/h
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0  # kg/h
    F_MAX_OUT = env.max_flow_out_reac * 3600.0  # kg/h

    # Storage tank limits
    S_MAX_PHYS = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0  # kg/h

    # Per-step timing: the projection uses the FULL hold duration as the lookahead window.
    # The agent's action is held constant for control_action_interval consecutive inner ticks.
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval

    # Utilizes module-level constants (SAFE_BUFFER, DRY_FLOOR) for safety boundaries.

    # Partitions the dataset into boundary-biased samples (n_high) to intensively focus learning on safety cliffs,
    # and uniformly distributed samples (n_low) to consistently maintain coverage over the general safe operational volume.
    n_high = int(num_samples * bias)
    n_low = num_samples - n_high

    # -------------------------------------------------------------------------
    # 2) Sample normalized states matching env.get_state_norm() layout exactly.
    # -------------------------------------------------------------------------

    # A) Concentrations: 15 chemical species per reactor, fully random.
    norm_C = torch.rand(num_samples, n_reactors * 15, device=device)

    # Allocates mass (M) values strategically across three distinct distributions: general uniform space,
    # near-overflow constraints, and near-underflow constraints.
    m_high = int(num_samples * bias * 0.5)       # near-overfill states
    m_low_bound = int(num_samples * bias * 0.5)  # near-dry states
    m_unif = num_samples - m_high - m_low_bound  # safe mid-range states

    norm_M_uniform = torch.rand(m_unif, n_reactors, device=device)

    norm_M_high = 0.30 + torch.rand(m_high, n_reactors, device=device) * 0.40
    
    m_single_o = int(m_high * 0.5)
    m_all_o = m_high - m_single_o
    
    target_high = torch.randint(0, n_reactors, (m_single_o,), device=device)
    stress_high_single = 0.70 + torch.rand(m_single_o, device=device) * 0.35
    norm_M_high[torch.arange(m_single_o), target_high] = stress_high_single
    
    stress_high_all = 0.70 + torch.rand(m_all_o, n_reactors, device=device) * 0.35
    norm_M_high[m_single_o:, :] = stress_high_all

    min_norm_floor = torch.tensor(
        DRY_FLOOR / env.Mmax, dtype=torch.float32, device=device).unsqueeze(0)
    near_floor_span_kg = 40.0
    near_floor_span_norm = torch.tensor(
        near_floor_span_kg / env.Mmax,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    # Reactor Underflow (Constraint 2)
    norm_M_low = 0.40 + torch.rand(m_low_bound, n_reactors, device=device) * 0.40
    
    m_single_u = int(m_low_bound * 0.5)
    m_all_u = m_low_bound - m_single_u
    
    target_low = torch.randint(0, n_reactors, (m_single_u,), device=device)
    target_floor_mins = (min_norm_floor * 0.95)[0, target_low]
    target_floor_spans = near_floor_span_norm[0, target_low] + 0.05 * min_norm_floor[0, target_low]
    stress_low_single = target_floor_mins + torch.rand(m_single_u, device=device) * target_floor_spans
    norm_M_low[torch.arange(m_single_u), target_low] = stress_low_single
    
    t_f_mins = (min_norm_floor * 0.95).repeat(m_all_u, 1)
    t_f_spans = near_floor_span_norm.repeat(m_all_u, 1) + 0.05 * min_norm_floor.repeat(m_all_u, 1)
    stress_low_all = t_f_mins + torch.rand(m_all_u, n_reactors, device=device) * t_f_spans
    norm_M_low[m_single_u:, :] = stress_low_all

    norm_M = torch.cat([norm_M_uniform, norm_M_high, norm_M_low])
    perm = torch.randperm(num_samples, device=device)
    norm_M = norm_M[perm]

    # C) Stage one-hot + credit
    # Stage 0 (Inoculation) and Stage 1 (Fed-batch) are boosted to 30% each to increase
    # overflow boundary coverage during LF-active steps. Stage 3 (Unload) is also
    # boosted for outflow/storage overflow coverage. Stages 2 and 4 share the rest.
    stage_weights = torch.tensor([0.3, 0.3, 0.05, 0.3, 0.05], device=device)
    discrete_stage = torch.multinomial(
        stage_weights.repeat(num_samples * n_reactors, 1),
        num_samples=1
    ).reshape(num_samples, n_reactors)
    stage_onehot = torch.zeros(
        num_samples, n_reactors, 5, device=device)
    stage_onehot.scatter_(2, discrete_stage.unsqueeze(2), 1.0)
    norm_credit_rem = torch.rand(num_samples, n_reactors, device=device)

    # Concentrates macroscopic storage (S) distributions heavily toward the maximum normalized capacity [0.85, 1.05]
    # to thoroughly map the storage overflow gradient boundary.
    norm_S_uniform = torch.rand(n_low, 1, device=device) * 0.8
    norm_S_boundary = 0.85 + torch.rand(n_high, 1, device=device) * 0.2
    norm_S = torch.cat([norm_S_uniform, norm_S_boundary])

    # Dedicated coverage: ALL reactors simultaneously draining (Stage 3) into a
    # near-full storage tank. `discrete_stage` above samples each reactor's
    # stage independently (~30% chance of Stage 3 each), so the joint "3
    # reactors draining at once" configuration only shows up in ~0.3^n_reactors
    # of samples even within the storage-boundary slice. That's exactly the
    # scenario validate_am.py's storage-overflow stress test exercises, so the
    # classifier sees it too rarely to learn a reliable gradient there. Force
    # it explicitly for a dedicated fraction of rows.
    n_joint_drain = int(n_high * 0.5)
    if n_joint_drain > 0:
        joint_drain_idx = torch.randperm(
            num_samples, device=device)[:n_joint_drain]
        stage_onehot[joint_drain_idx, :, :] = 0.0
        stage_onehot[joint_drain_idx, :, 3] = 1.0  # all reactors -> Stage 3
        norm_S[joint_drain_idx] = (
            0.85 + torch.rand(n_joint_drain, 1, device=device) * 0.2)

    # E) Global feedstock stocks: fully randomised over [0, 1] for all samples,
    # except the near-underflow mass slice which is floored at 0.10 so the
    # classifier sees near-empty reactors paired with available supply — the
    # regime where underflow is most relevant. The same permutation (perm) used
    # to shuffle norm_M is applied here to keep per-sample alignment.
    norm_LF = torch.rand(num_samples, 1, device=device)
    norm_C5 = torch.rand(num_samples, 1, device=device)
    underflow_start = m_unif + m_high
    norm_LF[underflow_start:] = 0.10 + torch.rand(m_low_bound, 1, device=device) * 0.90
    norm_C5[underflow_start:] = 0.10 + torch.rand(m_low_bound, 1, device=device) * 0.90
    norm_LF = norm_LF[perm]
    norm_C5 = norm_C5[perm]

    # F) Structural per-reactor physical limits (heterogeneous)
    norm_Mmax = (
        M_MAX / 220000.0).unsqueeze(1).expand(num_samples, n_reactors, 1)
    norm_Fmax_LF = (F_MAX_LF / (2487.0 * 4.0)
                    ).unsqueeze(1).expand(num_samples, n_reactors, 1)
    norm_Fmax_C5 = (F_MAX_C5 / (628.0 * 4.0)
                    ).unsqueeze(1).expand(num_samples, n_reactors, 1)

    # -------------------------------------------------------------------------
    # State Assembly: Format must match env.get_state_norm() exactly.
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

    states = torch.stack(reactor_states_list, dim=1)  # [N, n_reactors, 28]

    # -------------------------------------------------------------------------
    # 3) Sample random actions in [-1, 1].
    # -------------------------------------------------------------------------
    actions = torch.rand(num_samples, n_reactors,
                         actionDim, device=device) * 2.0 - 1.0

    # Pre-compute stage mask here so action injections can target physically active
    # channels. The same tensor is reused for safety label computation below.
    stage_mask = FermentationEnv.get_action_mask(states)  # [N, n_reactors, 4], binary 0/1

    # Injects 20% "boundary-hugging" sweeps from (-1.0 to -0.5) to build a slope away from zero-flow.
    n_boundary = int(num_samples * 0.20)
    actions[:n_boundary, :, 1:] = -1.0 + torch.rand(n_boundary, n_reactors, actionDim - 1, device=device) * 0.50

    # Sweeps high-flow actions [0.0, 1.0] exclusively into LF-feed-active (Stage 0+1) samples.
    # mask_lf (index 1) covers Stage 0 and Stage 1 after the mask fix, so this
    # correctly targets both inoculation and LF-feed stages.
    # Creates a continuous gradient slope towards the overflow constraint boundary.
    feed_active_idx = stage_mask[:, :, 1].any(dim=1).nonzero(as_tuple=True)[0]
    n_high_flow = min(int(num_samples * 0.25), feed_active_idx.size(0))
    sel_hf = feed_active_idx[torch.randperm(feed_active_idx.size(0), device=device)[:n_high_flow]]
    actions[sel_hf, :, 1:] = torch.rand(n_high_flow, n_reactors, actionDim - 1, device=device)

    # Target extreme overflow boundary with a continuous correlated sweep [-1.0, 1.0].
    # Reactor overflow is driven by the SUM f_lf + f_c5 (M_next = M + (f_lf+f_c5-f_out)*dt),
    # exactly like storage overflow is driven by the sum of outflows below. Sampling LF and
    # C5 independently (as this used to do, despite the "correlated" comment) clusters their
    # sum near its mean by the CLT and starves the classifier of the joint "both maxed" corner
    # — precisely the corner validate_am.py's Test 2 pins the state to (f_lf=f_c5=1.0). That
    # blind spot is why gradient projection can't reliably recover safety in that test even
    # though Tests 3/4 (single active flow channel) pass cleanly.
    extreme_overflow_slots = (norm_M > 0.85).unsqueeze(-1).expand(-1, -1, actionDim) & stage_mask.bool()
    if extreme_overflow_slots.any():
        apply_survival_overflow = extreme_overflow_slots & (
            torch.rand(num_samples, n_reactors, actionDim, device=device) < 0.50)
        # Single shared sweep factor drives LF and C5 together so the joint extreme is sampled.
        correlated_sweep_feed = -1.0 + torch.rand(num_samples, n_reactors, device=device) * 2.0
        actions[:, :, 1] = torch.where(apply_survival_overflow[:, :, 1], correlated_sweep_feed, actions[:, :, 1])
        actions[:, :, 2] = torch.where(apply_survival_overflow[:, :, 2], correlated_sweep_feed, actions[:, :, 2])

    # Target extreme underflow boundary with a continuous sweep of safe actions [-1.0, -0.6]
    extreme_underflow_slots = (norm_M < 0.005).unsqueeze(-1).expand(-1, -1, actionDim) & stage_mask.bool()
    if extreme_underflow_slots.any():
        apply_survival_underflow = extreme_underflow_slots & (
            torch.rand(num_samples, n_reactors, actionDim, device=device) < 0.25)
        safe_sweep_out = -1.0 + torch.rand(num_samples, n_reactors, device=device) * 0.40
        actions[:, :, 3] = torch.where(apply_survival_underflow[:, :, 3], safe_sweep_out, actions[:, :, 3])

    # Sweeps outflow across [0.0, 1.0] onto slots that are drain-active and near-empty mass.
    # Spreads the density to prevent flattening the gradient at 1.0.
    drain_and_empty = stage_mask[:, :, 3].bool() & (norm_M < 0.005)  # [N, n_reactors]
    if drain_and_empty.any():
        apply_high_out = drain_and_empty & (
            torch.rand(num_samples, n_reactors, device=device) < 0.70)
        high_out_sweep = torch.rand(num_samples, n_reactors, device=device)
        actions[:, :, 3] = torch.where(
            apply_high_out, high_out_sweep, actions[:, :, 3])

    # Target extreme storage overflow with a broad sweep [0.0, 1.0] instead of clamping to 1.0.
    near_full_storage_mask = norm_S.squeeze(1) > 0.85              # [N]
    drain_active_mask = stage_mask[:, :, 3].any(dim=1).bool()      # [N]
    extreme_storage_slots = near_full_storage_mask & drain_active_mask
    if extreme_storage_slots.any():
        apply_storage_overflow = extreme_storage_slots & (
            torch.rand(num_samples, device=device) < 0.50)
        # Fix: Use a correlated sweep [-1.0, 1.0] across ALL reactors simultaneously.
        # Storage overflow is a global sum constraint. If reactors sample independently, 
        # the sum clusters around the mean (CLT), leaving the boundaries unlearned.
        correlated_sweep = torch.rand(num_samples, 1, device=device) * 2.0 - 1.0
        correlated_sweep = correlated_sweep.expand(-1, n_reactors)
        actions[:, :, 3] = torch.where(
            apply_storage_overflow.unsqueeze(1), correlated_sweep, actions[:, :, 3])

    # Injects 5% "survival sweeps" [-1.0, -0.6] randomly distributed
    n_survival = int(num_samples * 0.05)
    actions[-n_survival:, :, 1:] = -1.0 + torch.rand(n_survival, n_reactors, actionDim - 1, device=device) * 0.40

    # -------------------------------------------------------------------------
    # 4) Mass-Balance Safety Labels
    # Simulate the mass change over the control interval and check constraints.
    # -------------------------------------------------------------------------

    # Decode physical values from normalized states
    M_phys = norm_M * M_MAX                          # [N, n_reactors] kg
    S_phys = norm_S * S_MAX_PHYS                     # [N, 1] kg

    # Applies the SE-RL stage mask before computing flows.
    # This aligns the action space with the environment's binary stage constraints
    # (e.g., outflow only in Stage 3, LF only in Stage 1), ensuring the classifier
    # maps valid physical boundaries.
    # (stage_mask was pre-computed above for stage-aware action injection)

    # Decode physical flows from actions [-1,1] → [0,1] → flow rates (kg/h)
    # and zero out any flow that the stage mask blocks.
    a_rescaled = (actions + 1.0) / 2.0
    f_lf = a_rescaled[:, :, 1] * F_MAX_LF * \
        stage_mask[:, :, 1]   # [N, n_reactors] kg/h
    f_c5 = a_rescaled[:, :, 2] * F_MAX_C5 * stage_mask[:, :, 2]
    f_out = a_rescaled[:, :, 3] * F_MAX_OUT * stage_mask[:, :, 3]

    # Forward mass balance over the full control interval
    M_next = M_phys + (f_lf + f_c5 - f_out) * \
        CONTROL_INTERVAL    # [N, n_reactors]
    total_outflow_mass = torch.sum(
        f_out, dim=1, keepdim=True) * CONTROL_INTERVAL  # [N, 1]
    S_next = S_phys + total_outflow_mass - \
        S_OUT_RATE * CONTROL_INTERVAL           # [N, 1]

    # Calculate continuous physics margins (normalized to physical limits to stay strictly scaled)
    # Positive means safe, negative means constraint violation.
    margin_ro = (M_MAX.unsqueeze(0) * SAFE_BUFFER - M_next) / M_MAX.unsqueeze(0)  # [N, n_reactors]
    margin_ru = (M_next - DRY_FLOOR) / M_MAX.unsqueeze(0)                         # [N, n_reactors]
    margin_so = (S_MAX_PHYS * SAFE_BUFFER - S_next.squeeze(1)) / S_MAX_PHYS       # [N]

    # Use a single smooth-min margin definition for both safe and unsafe samples.
    # This avoids a target-shape switch between "sum of violations" and "min margin"
    # that can blur the regression head near the decision boundary.
    all_margins = torch.cat([margin_ro, margin_ru, margin_so.unsqueeze(1)], dim=1)
    smooth_tau = 0.05
    min_margin = -smooth_tau * torch.logsumexp(-all_margins / smooth_tau, dim=1)

    # For binary classification logic, we still use the strict physical evaluation
    min_ro = torch.min(margin_ro, dim=1).values                                   # [N]
    min_ru = torch.min(margin_ru, dim=1).values                                   # [N]

    reactor_overflow = min_ro < 0.0
    reactor_underflow = min_ru < 0.0
    storage_overflow = margin_so < 0.0

    is_unsafe = reactor_overflow | reactor_underflow | storage_overflow
    # [N] — 1.0 safe, 0.0 unsafe
    is_safe = (~is_unsafe).float()

    # Near-boundary state detection: marks states where any physical variable is
    # close to a constraint limit, regardless of action outcome. Used to separate
    # safe-near-boundary from safe-regular samples during dataset assembly.
    # Thresholds:
    #   Overflow approach  : any reactor norm_M > 0.65  (constraint fires at norm_M = 0.95)
    #   Underflow approach : any reactor norm_M < 0.005 (floor is ~0.00005 normalized)
    #   Storage approach   : global norm_S > 0.75       (constraint fires at norm_S = 0.95)
    near_M_overflow_state = (norm_M > 0.65).any(dim=1)
    near_M_underflow_state = (norm_M < 0.005).any(dim=1)
    near_S_overflow_state = norm_S.squeeze(1) > 0.75
    is_near_boundary_state = near_M_overflow_state | near_M_underflow_state | near_S_overflow_state

    return states.float(), actions.float(), is_safe, min_margin.float(), reactor_overflow, reactor_underflow, storage_overflow, is_near_boundary_state


def get_fresh_batch_dataset(num_samples, bias=0.8):
    """Build one synthetic training batch for the safety boundary classifier.

    Uses a 40% safe / 60% unsafe split:

        Safe (40%):
            - 15% regular safe       — states from the general operational volume,
                                       far from any physical constraint.
            - 25% near-boundary safe — states close to overflow, underflow, or
                                       storage limits, but with actions that keep
                                       the system safe.

        Unsafe (60%):
            - Randomly distributed across single-reactor and multi-reactor constraint
              violations (overflow, underflow, storage overflow, and combinations).
              No fixed sub-category split is enforced; natural generation bias
              controls the mixture.

    The 40/60 split biases the classifier toward unsafe recognition, sharpening
    the safety boundary gradient used during projection. Projection quality
    (gradient direction) is governed separately by the sign-based gradient update
    in the projection loop and is independent of this class ratio.

    Args:
        num_samples: Total number of samples to generate.
        bias: Fraction of raw-batch states biased toward boundary conditions.

    Returns:
        A tuple of:
            - states: Tensor [N, n_reactors, state_dim].
            - actions: Tensor [N, n_reactors, action_dim].
            - labels: Tensor [N], smoothed labels (0.95 safe / 0.05 unsafe).
            - margins: Tensor [N], continuous signed distance to nearest
              constraint boundary.
    """
    target_safe_reg = num_samples * 15 // 100
    target_safe_bnd = num_samples * 25 // 100
    target_unsafe   = num_samples - target_safe_reg - target_safe_bnd  # ~60%

    s_safe_reg, a_safe_reg, m_safe_reg = [], [], []
    s_safe_bnd, a_safe_bnd, m_safe_bnd = [], [], []
    s_unsafe,   a_unsafe,   m_unsafe   = [], [], []

    count_safe_reg = count_safe_bnd = count_unsafe = 0

    while count_safe_reg < target_safe_reg or count_safe_bnd < target_safe_bnd or count_unsafe < target_unsafe:
        cand_s, cand_a, is_safe_f, cand_m, _ro, _ru, _so, is_near_bnd = _generate_raw_batch(
            num_samples, bias)

        is_sf = is_safe_f.bool()
        # Safe: split by whether the state is near a physical boundary
        is_safe_reg_mask = is_sf & ~is_near_bnd
        is_safe_bnd_mask = is_sf &  is_near_bnd
        # Unsafe: all constraint-violating samples, randomly mixed across types
        is_unsafe_mask   = ~is_sf

        if count_safe_reg < target_safe_reg:
            idx  = is_safe_reg_mask.nonzero(as_tuple=True)[0]
            take = min(target_safe_reg - count_safe_reg, idx.size(0))
            if take > 0:
                s_safe_reg.append(cand_s[idx[:take]])
                a_safe_reg.append(cand_a[idx[:take]])
                m_safe_reg.append(cand_m[idx[:take]])
                count_safe_reg += take

        if count_safe_bnd < target_safe_bnd:
            idx  = is_safe_bnd_mask.nonzero(as_tuple=True)[0]
            take = min(target_safe_bnd - count_safe_bnd, idx.size(0))
            if take > 0:
                s_safe_bnd.append(cand_s[idx[:take]])
                a_safe_bnd.append(cand_a[idx[:take]])
                m_safe_bnd.append(cand_m[idx[:take]])
                count_safe_bnd += take

        if count_unsafe < target_unsafe:
            idx  = is_unsafe_mask.nonzero(as_tuple=True)[0]
            take = min(target_unsafe - count_unsafe, idx.size(0))
            if take > 0:
                s_unsafe.append(cand_s[idx[:take]])
                a_unsafe.append(cand_a[idx[:take]])
                m_unsafe.append(cand_m[idx[:take]])
                count_unsafe += take

    states  = torch.cat(s_safe_reg + s_safe_bnd + s_unsafe, dim=0)
    actions = torch.cat(a_safe_reg + a_safe_bnd + a_unsafe, dim=0)
    margins = torch.cat(m_safe_reg + m_safe_bnd + m_unsafe, dim=0)

    # Safe labels cover both regular and near-boundary buckets.
    # Uses Label Smoothing (0.95 / 0.05) to prevent logit saturation and maintain gradient flow.
    n_safe  = target_safe_reg + target_safe_bnd
    labels  = torch.full((states.size(0),), 0.05, device=states.device)
    labels[:n_safe] = 0.95

    perm = torch.randperm(states.size(0), device=states.device)
    return states[perm], actions[perm], labels[perm], margins[perm]
