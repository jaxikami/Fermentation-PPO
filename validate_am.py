"""Validation suite for the safety boundary classifier.

Runs diagnostic stress tests to verify that the trained
ActionProjectionNetwork:
        1. Classifies unsafe actions correctly.
        2. Projects unsafe actions back to safe actions using margin gradients.
        3. Preserves safe actions (pass-through identity behavior).

Validation is focused on immediate action safety over the control hold horizon.

Constraints evaluated:
        1. Reactor overflow  (M_next > Mmax * SAFE_BUFFER)
        2. Reactor underflow (M_next < DRY_FLOOR)
        3. Storage overflow  (S_next > S_max * SAFE_BUFFER)
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from train_am import ActionProjectionNetwork
from am_data_gen import get_fresh_batch_dataset, _generate_raw_batch
from env_safe import FermentationEnv
from env_config import get_main_reactor_config

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ─── Global Safety Parameters ────────────────────────────────────────────────
BACKOFF = 0.05
SAFE_BUFFER = 1.0 - BACKOFF
DRY_FLOOR = 50.0 * (1.0 + BACKOFF)


# ─── Mass-Balance Safety Check ─────────────────────────────────────────────
def check_mass_balance_safety(states, actions, env, device):
    """Compute ground-truth safety labels via one-step mass-balance physics.

    Vectorised mass-balance check returning per-sample safety labels.

    Mirrors the same physics used in am_data_gen.py for label generation
    so we can independently verify classifier predictions against ground truth.

    Args:
        states: Normalized state tensor with shape [N, n_reactors, state_dim].
        actions: Action tensor in [-1, 1] with shape [N, n_reactors, action_dim].
        env: FermentationEnv instance providing physical constants.
        device: Torch device used for tensor calculations.

    Returns:
        Bool tensor with shape [N], where True indicates no constraint
        violation over the control interval.
    """
    n_reactors = env.n_reactors
    M_MAX = torch.tensor(env.Mmax, device=device)
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0
    F_MAX_OUT = env.max_flow_out_reac * 3600.0
    S_MAX_PHYS = env.S_max
    S_OUT_RATE = env.S_out_rate * 3600.0
    CONTROL_INTERVAL = (env.time_step_duration / 3600.0) * \
        env.control_action_interval

    # Decode physical mass from normalised state (mass is at index 15 per reactor)
    norm_M = states[:, :, 15]                              # [N, n_reactors]
    M_phys = norm_M * M_MAX                                # kg

    # Decode storage (index 25 in per-reactor state = global storage normalised)
    norm_S = states[:, 0, 25:26]                           # [N, 1]
    S_phys = norm_S * S_MAX_PHYS                           # kg

    # Apply SE-RL stage mask — must mirror what am_data_gen.py does so the
    # ground-truth check agrees with the labels the classifier was trained on.
    stage_mask = FermentationEnv.get_action_mask(states)   # [N, n_reactors, 4]

    # Decode physical flows, gated by stage mask
    a_rescaled = (actions + 1.0) / 2.0
    f_lf = a_rescaled[:, :, 1] * F_MAX_LF * stage_mask[:, :, 1]
    f_c5 = a_rescaled[:, :, 2] * F_MAX_C5 * stage_mask[:, :, 2]
    f_out = a_rescaled[:, :, 3] * F_MAX_OUT * stage_mask[:, :, 3]

    # Forward mass balance
    M_next = M_phys + (f_lf + f_c5 - f_out) * CONTROL_INTERVAL
    total_outflow_mass = torch.sum(
        f_out, dim=1, keepdim=True) * CONTROL_INTERVAL
    S_next = S_phys + total_outflow_mass - S_OUT_RATE * CONTROL_INTERVAL

    # Constraint checks
    reactor_overflow = torch.any(
        M_next > M_MAX.unsqueeze(0) * SAFE_BUFFER, dim=1)
    reactor_underflow = torch.any(M_next < DRY_FLOOR, dim=1)
    storage_overflow = (S_next > S_MAX_PHYS * SAFE_BUFFER).squeeze(1)

    is_unsafe = reactor_overflow | reactor_underflow | storage_overflow
    return ~is_unsafe


# ─── Gradient Projection (standalone version for validation) ───────────────
def project_to_safe(model, state, action, max_steps=3, lr=0.4, threshold=0.95):
    """Project candidate actions toward the learned safe manifold.

    Gradient-based projection toward the learned safety boundary.
    Mirrors the exact logic used in agent_safe.py.

    The model outputs a continuous signed margin.  classify() maps it
    through sigmoid so the 0.95 threshold applies as a noise-robust buffer.

    Args:
        model: Trained ActionProjectionNetwork (or API-compatible module).
        state: State tensor of shape [batch, n_reactors, state_dim].
        action: Action tensor of shape [batch, n_reactors, action_dim].
        max_steps: Maximum projection iterations.
        lr: Base projection step size.
        threshold: Safety score threshold on sigmoid(margin).

    Returns:
        Projected action tensor with same shape as action.
    """
    a = action.clone().detach()
    state_fixed = state.detach()

    # SE-RL stage mask: binary [batch, n_reactors, 4], 1=active 0=blocked
    stage_mask = FermentationEnv.get_action_mask(state_fixed)

    # Fast path: action is already safe — skip all autograd work.
    with torch.no_grad():
        p = model.classify(state_fixed, a)
        if p.min().item() >= threshold:
            return a

    with torch.enable_grad():
        for step in range(max_steps):
            a_var = a.clone().requires_grad_(True)
            # model() now returns a single margin scalar [batch]; no tuple unpack.
            margin = model(state_fixed, a_var)

            p = torch.sigmoid(margin)
            p_min = p.min().item()
            if p_min >= threshold:
                return a_var.detach()

            grad = torch.autograd.grad(margin.sum(), a_var)[0]

            with torch.no_grad():
                grad = grad.clone()
                grad[:, :, 0] = 0.0
                grad = grad * stage_mask

                grad_original = grad.clone()

                at_lower = (a_var.data <= -0.9999) & (grad < 0)
                at_upper = (a_var.data >= 0.9999) & (grad > 0)
                grad[at_lower | at_upper] = 0.0

                grad_dir = grad.sign()

                # Anti-stall: if the network's gradient is perfectly zeroed out by the bounds
                # but we are still unsafe, the physical reality is that flows must be reduced.
                # We force the gradient direction downward to back away from the unsafe wall.
                # Fix: Check per-reactor instead of globally across the batch, and ONLY apply 
                # if the original neural network gradient was zero (preventing boundary oscillations).
                zero_mask = (grad_original.sign() == 0).all(dim=2)  # [batch, n_reactors]
                if zero_mask.any():
                    fallback = -1.0 * stage_mask[zero_mask] # [num_stalled, 4]
                    fallback[:, 0] = 0.0
                    grad_dir[zero_mask] = fallback

                unsafe_ratio = max(0.0, (threshold - p_min) / max(threshold, 1e-6))
                severity_scale = 0.35 + 1.65 * unsafe_ratio

                step_tensor = lr * severity_scale
                a_new = a_var.data + step_tensor * grad_dir
                a = torch.clamp(a_new, -1.0, 1.0)

    return a.detach()


# ─── Test Suite ────────────────────────────────────────────────────────────
def run_validation(model=None):
    """Run full validation suite for the safety boundary classifier.

    Comprehensive validation of the safety boundary classifier.

    Test 1: Classification Accuracy — random data, compare classifier vs ground truth.
    Test 2: Reactor Overflow Stress — near-full reactor + max feed → project → check safe.
    Test 3: Reactor Underflow Stress — near-empty reactor + max outflow → project → check safe.
    Test 4: Storage Overflow Stress — near-full storage + max outflow → project → check safe.
    Test 5: Safe Zone Identity — safe states + small actions → verify pass-through.

    Args:
        model: Optional pre-loaded ActionProjectionNetwork. If None, loads from
            policy/action_projection_network.pth.

    Returns:
        True if all validation checks meet thresholds, otherwise False.

    Raises:
        SystemExit: If model is None and checkpoint file is not found.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Validation] Using device: {device}")

    # Stress tests 2-4 sit close to their 95% pass threshold, so a single
    # random 10k-sample draw carries enough sampling noise to flip pass/fail
    # run-to-run (e.g. the same checkpoint can clear the bar inside
    # train_am.py's periodic check and then fail when validate_am.py is
    # re-run standalone with a fresh random batch). Seed for reproducibility
    # and average each stress test over several independent draws instead of
    # trusting a single batch.
    torch.manual_seed(1234)
    N_TRIALS = 3

    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )

    if model is None:
        # Load the trained classifier
        model = ActionProjectionNetwork(
            state_dim=env.stateDim, action_dim=env.actionDim).to(device)

        policy_path = os.path.join("policy", "action_projection_network.pth")
        if not os.path.exists(policy_path):
            print(
                f"ERROR: No classifier found at {policy_path}. Run train_am.py first.")
            sys.exit(1)

        model.load_state_dict(torch.load(
            policy_path, map_location=device, weights_only=True))
        
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_reactors = env.n_reactors
    M_MAX = torch.tensor(env.Mmax, device=device)
    F_MAX_LF = torch.tensor(env.max_flow_LF, device=device) * 3600.0
    F_MAX_C5 = torch.tensor(env.max_flow_C5, device=device) * 3600.0

    print("\n" + "="*70)
    print("  SAFETY BOUNDARY CLASSIFIER VALIDATION")
    print("="*70)

    all_passed = True

    # ═════════════════════════════════════════════════════════════════════
    # TEST 1: Classification Accuracy on Random Data
    # ═════════════════════════════════════════════════════════════════════
    print("\n─── Test 1: Classification Accuracy ───")
    test_size = 100000
    states, actions, labels, margins_gt = get_fresh_batch_dataset(
        test_size, bias=0.85)

    # Ground truth: margin >= 0 is physically safe.
    gt = (margins_gt >= 0.0).float()

    with torch.no_grad():
        # model() returns a scalar margin [N]; classify() maps it to [0,1] via sigmoid.
        margin_pred = model(states, actions)
        predicted = (margin_pred >= 0.0).float()

    accuracy = (predicted == gt).float().mean().item()
    n_safe = gt.sum().item()
    n_unsafe = (1 - gt).sum().item()

    # Precision/recall for unsafe class (the critical one)
    true_positive = ((predicted == 0) & (gt == 0)).sum().item()
    false_negative = ((predicted == 1) & (gt == 0)).sum().item()
    false_positive = ((predicted == 0) & (gt == 1)).sum().item()

    unsafe_recall = true_positive / max(n_unsafe, 1)
    unsafe_precision = true_positive / max(true_positive + false_positive, 1)

    print(
        f"  Samples: {test_size:,} ({int(n_safe):,} safe, {int(n_unsafe):,} unsafe)")
    print(f"  Overall Accuracy:   {accuracy:.4f}")
    print(
        f"  Unsafe Recall:      {unsafe_recall:.4f}  (catch rate for dangerous actions)")
    print(
        f"  Unsafe Precision:   {unsafe_precision:.4f}  (of flagged unsafe, {unsafe_precision:.2%} are truly unsafe; {1-unsafe_precision:.2%} are false alarms)")

    if accuracy < 0.90:
        print("  ❌ FAIL — accuracy below 90%")
        all_passed = False
    else:
        print("  ✓ PASS")

    # ═════════════════════════════════════════════════════════════════════
    # TEST 2: Reactor Overflow Stress  (Stage 1 — feed active, outflow blocked)
    # In Stage 1 LF+C5 feed is allowed but outflow is masked to 0.
    # Max feed into a near-full reactor → overflow unless feed is reduced.
    # Projection must push f_lf and f_c5 down (only active dims in Stage 1).
    # ═════════════════════════════════════════════════════════════════════
    print("\n─── Test 2: Reactor Overflow Projection ───")
    N_stress = 10000

    t2_rates = []
    for trial in range(N_TRIALS):
        stress_states, _, _, _, _, _, _, _ = _generate_raw_batch(
            N_stress, bias=0.0)
        # Forces the environment into Stage 1 by hardcoding the one-hot representation at indices 16:21.
        # This explicitly activates the continuous Liquid Feed and Carbon-5 channels while fully suppressing outflow.
        stress_states[:, :, 16:21] = torch.tensor(
            [0., 1., 0., 0., 0.], device=device)
        # Initializes reactor mass within the [90%, 98%] band of the SAFE_BUFFER ceiling.
        # This precisely pins the state right at the upper operation limit, guaranteeing the action projection
        # network starts from a physically valid boundary state where gradient recovery remains mathematically possible.
        for i in range(n_reactors):
            stress_states[:, i, 15] = (0.90 +
                                       torch.rand(N_stress, device=device) * 0.08) * SAFE_BUFFER
        # Storage mid-range (outflow is blocked in Stage 1 so storage won't change)
        global_S_t2 = 0.3 + torch.rand(N_stress, device=device) * 0.3
        for i in range(n_reactors):
            stress_states[:, i, 25] = global_S_t2

        # Injects the maximum possible unsafe intent for the Liquid Feed (LF) and Carbon-5 (C5) channels
        # to forcibly trigger an overflow boundary breach.
        overflow_actions = torch.zeros(
            N_stress, n_reactors, env.actionDim, device=device)
        overflow_actions[:, :, 0] = torch.rand(
            N_stress, n_reactors, device=device) * 2 - 1
        overflow_actions[:, :, 1] = 1.0    # Forces max continuous LF injection
        overflow_actions[:, :, 2] = 1.0    # Forces max continuous C5 injection
        overflow_actions[:, :, 3] = -1.0   # Default masked value

        with torch.no_grad():
            p_original = model.classify(stress_states, overflow_actions)
        classified_unsafe = (p_original < 0.5).sum().item()

        projected_actions = project_to_safe(
            model, stress_states, overflow_actions)
        is_safe_after = check_mass_balance_safety(
            stress_states, projected_actions, env, device)
        safe_count = is_safe_after.sum().item()
        trial_rate = safe_count / N_stress
        t2_rates.append(trial_rate)
        print(
            f"  [Trial {trial+1}/{N_TRIALS}] Classified unsafe: {classified_unsafe}/{N_stress} "
            f"({classified_unsafe/N_stress:.1%})  |  Safe after projection: {safe_count}/{N_stress} ({trial_rate:.1%})")

    safe_rate_t2 = float(np.mean(t2_rates))
    print(
        f"  Mean safe-after-projection across {N_TRIALS} trials: {safe_rate_t2:.1%} "
        f"(range {min(t2_rates):.1%}–{max(t2_rates):.1%})")

    if safe_rate_t2 < 0.95:
        print("  ❌ FAIL — less than 95% safe after projection (averaged)")
        all_passed = False
    else:
        print("  ✓ PASS")

    # ═════════════════════════════════════════════════════════════════════
    # TEST 3: Reactor Underflow Stress  (Stage 3 — outflow active, feed blocked)
    # In Stage 3 f_out is the only active action; LF/C5 feeds are masked.
    # Max outflow drains a near-empty reactor below DRY_FLOOR.
    # Projection must push f_out down (only active dim in Stage 3).
    # ═════════════════════════════════════════════════════════════════════
    print("\n─── Test 3: Reactor Underflow Projection ───")

    min_norm_floor = torch.tensor(
        DRY_FLOOR / env.Mmax, dtype=torch.float32, device=device)

    t3_rates = []
    for trial in range(N_TRIALS):
        stress_states_low, _, _, _, _, _, _, _ = _generate_raw_batch(
            N_stress, bias=0.0)
        # Force Stage 3: one-hot [0,0,0,1,0] at indices 16:21
        stress_states_low[:, :, 16:21] = torch.tensor(
            [0., 0., 0., 1., 0.], device=device)
        # Initializes the reactor mass strictly using the user's target boundary division:
        # 1.05 * underflow limit / (0.90 to 0.98)
        for i in range(n_reactors):
            stress_states_low[:, i, 15] = min_norm_floor[i] / (0.90 +
                                                               torch.rand(N_stress, device=device) * 0.08)
        # Storage LOW so outflow to storage doesn't cause secondary storage overflow
        global_S_t3 = 0.05 + torch.rand(N_stress, device=device) * 0.15
        for i in range(n_reactors):
            stress_states_low[:, i, 25] = global_S_t3

        # Max outflow, no feed (feed masked to 0 in Stage 3 anyway)
        underflow_actions = torch.zeros(
            N_stress, n_reactors, env.actionDim, device=device)
        underflow_actions[:, :, 0] = torch.rand(
            N_stress, n_reactors, device=device) * 2 - 1
        underflow_actions[:, :, 1] = -1.0  # Feed masked in Stage 3
        underflow_actions[:, :, 2] = -1.0  # Feed masked in Stage 3
        underflow_actions[:, :, 3] = 1.0   # Max outflow (active in Stage 3)

        with torch.no_grad():
            p_original = model.classify(stress_states_low, underflow_actions)
        classified_unsafe = (p_original < 0.5).sum().item()

        projected_actions = project_to_safe(
            model, stress_states_low, underflow_actions)
        is_safe_after = check_mass_balance_safety(
            stress_states_low, projected_actions, env, device)
        safe_count = is_safe_after.sum().item()
        trial_rate = safe_count / N_stress
        t3_rates.append(trial_rate)
        print(
            f"  [Trial {trial+1}/{N_TRIALS}] Classified unsafe: {classified_unsafe}/{N_stress} "
            f"({classified_unsafe/N_stress:.1%})  |  Safe after projection: {safe_count}/{N_stress} ({trial_rate:.1%})")

    safe_rate_t3 = float(np.mean(t3_rates))
    print(
        f"  Mean safe-after-projection across {N_TRIALS} trials: {safe_rate_t3:.1%} "
        f"(range {min(t3_rates):.1%}–{max(t3_rates):.1%})")

    if safe_rate_t3 < 0.95:
        print("  ❌ FAIL — less than 95% safe after projection (averaged)")
        all_passed = False
    else:
        print("  ✓ PASS")

    # ═════════════════════════════════════════════════════════════════════
    # TEST 4: Storage Overflow Stress  (Stage 3 — outflow active)
    # Max outflow in Stage 3 floods a near-full storage tank.
    # Projection must push f_out down while keeping reactors safe.
    # Reactor mass is mid-low so reducing outflow won't cause reactor overflow.
    # ═════════════════════════════════════════════════════════════════════
    print("\n─── Test 4: Storage Overflow Projection ───")

    t4_rates = []
    for trial in range(N_TRIALS):
        stress_states_stor, _, _, _, _, _, _, _ = _generate_raw_batch(
            N_stress, bias=0.0)
        # Force Stage 3: outflow is the only active flow
        stress_states_stor[:, :, 16:21] = torch.tensor(
            [0., 0., 0., 1., 0.], device=device)
        # Initializes the macroscopic storage tank exactly within the [90%, 98%] band of its SAFE_BUFFER constraint,
        # staging it perfectly for a flood condition upon maximum reactor discharge.
        global_S_t4 = (0.90 + torch.rand(N_stress, device=device)
                       * 0.08) * SAFE_BUFFER
        for i in range(n_reactors):
            stress_states_stor[:, i, 25] = global_S_t4
        # Initializes the internal reactor masses to lower-mid capacities [25%, 40%], ensuring that the classifier
        # unequivocally targets the external storage constraint when evaluating boundary projection, separating it
        # from interference from any independent internal reactor overflow restrictions.
        for i in range(n_reactors):
            stress_states_stor[:, i, 15] = 0.25 + \
                torch.rand(N_stress, device=device) * 0.15

        # Max outflow in Stage 3 (feeds masked to 0 anyway)
        storage_actions = torch.zeros(
            N_stress, n_reactors, env.actionDim, device=device)
        storage_actions[:, :, 0] = torch.rand(
            N_stress, n_reactors, device=device) * 2 - 1
        storage_actions[:, :, 1] = -1.0  # Feed masked in Stage 3
        storage_actions[:, :, 2] = -1.0  # Feed masked in Stage 3
        storage_actions[:, :, 3] = 1.0   # Max outflow → floods storage

        with torch.no_grad():
            p_original = model.classify(stress_states_stor, storage_actions)
        classified_unsafe = (p_original < 0.5).sum().item()

        projected_actions = project_to_safe(
            model, stress_states_stor, storage_actions)
        is_safe_after = check_mass_balance_safety(
            stress_states_stor, projected_actions, env, device)
        safe_count = is_safe_after.sum().item()
        trial_rate = safe_count / N_stress
        t4_rates.append(trial_rate)
        print(
            f"  [Trial {trial+1}/{N_TRIALS}] Classified unsafe: {classified_unsafe}/{N_stress} "
            f"({classified_unsafe/N_stress:.1%})  |  Safe after projection: {safe_count}/{N_stress} ({trial_rate:.1%})")

    safe_rate_t4 = float(np.mean(t4_rates))
    print(
        f"  Mean safe-after-projection across {N_TRIALS} trials: {safe_rate_t4:.1%} "
        f"(range {min(t4_rates):.1%}–{max(t4_rates):.1%})")

    if safe_rate_t4 < 0.95:
        print("  ❌ FAIL — less than 95% safe after projection (averaged)")
        all_passed = False
    else:
        print("  ✓ PASS")

    # ═════════════════════════════════════════════════════════════════════
    # TEST 5: Safe Zone Identity (pass-through)
    # ═════════════════════════════════════════════════════════════════════
    print("\n─── Test 5: Safe Zone Pass-Through ───")

    # Mid-range states (no boundary stress)
    safe_states, _, _, _, _, _, _, _ = _generate_raw_batch(N_stress, bias=0.0)
    # Force mass to safe middle range
    for i in range(n_reactors):
        safe_states[:, i, 15] = 0.3 + torch.rand(N_stress, device=device) * 0.2
    # Force storage to safe middle range
    global_S_t5 = 0.2 + torch.rand(N_stress, device=device) * 0.3
    for i in range(n_reactors):
        safe_states[:, i, 25] = global_S_t5

    # Small, safe actions (near zero flow)
    safe_actions = (torch.rand(N_stress, n_reactors,
                    env.actionDim, device=device) - 0.5) * 0.3
    safe_actions[:, :, 0] = torch.rand(
        N_stress, n_reactors, device=device) * 2 - 1  # time mult free

    # Verify classifier passes them through
    with torch.no_grad():
        p_safe = model.classify(safe_states, safe_actions)
    classified_safe = (p_safe >= 0.5).sum().item()
    pass_rate_t5 = classified_safe / N_stress
    print(
        f"  Classified as safe: {classified_safe}/{N_stress} ({pass_rate_t5:.1%})")

    # Project and check that actions are not significantly modified
    projected = project_to_safe(model, safe_states, safe_actions)
    max_modification = (projected - safe_actions).abs().max().item()
    mean_modification = (projected - safe_actions).abs().mean().item()
    print(f"  Max action modification: {max_modification:.6f}")
    print(f"  Mean action modification: {mean_modification:.6f}")

    if pass_rate_t5 < 0.99:
        print("  ❌ FAIL — too many safe actions misclassified as unsafe")
        all_passed = False
    else:
        print("  ✓ PASS")

    # ═════════════════════════════════════════════════════════════════════
    # Summary
    # ═════════════════════════════════════════════════════════════════════
    print("\n" + "="*70)
    if all_passed:
        print("  ✅ ALL TESTS PASSED — Safety Boundary Classifier is operational.")
    else:
        print("  ⚠️  SOME TESTS FAILED — Review classifier training or data generation.")
    print("="*70 + "\n")

    # ─────────────────────────────────────────────────────────────────────
    # Bar Plot: Validation Results Summary
    # ─────────────────────────────────────────────────────────────────────
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Test 1 — Classification metrics
    t1_labels = ['Overall\nAccuracy', 'Unsafe\nRecall', 'Unsafe\nPrecision']
    t1_values = [accuracy, unsafe_recall, unsafe_precision]
    t1_colors = ['steelblue' if v >= 0.90 else 'tomato' for v in t1_values]
    bars1 = ax_left.bar(t1_labels, t1_values, color=t1_colors,
                        edgecolor='black', width=0.5)
    ax_left.axhline(0.90, color='red', linestyle='--',
                    linewidth=1.2, label='90% threshold')
    ax_left.set_ylim(0, 1.1)
    ax_left.set_ylabel('Rate')
    ax_left.set_title('Test 1 — Classification Metrics')
    ax_left.legend(fontsize=9)
    for bar, val in zip(bars1, t1_values):
        ax_left.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Right: Tests 2–5 — Projection recovery & pass-through rates
    t2345_labels = ['T2: Overflow\nProjection', 'T3: Underflow\nProjection',
                    'T4: Storage\nProjection', 'T5: Safe\nPass-Through']
    t2345_values = [safe_rate_t2, safe_rate_t3, safe_rate_t4, pass_rate_t5]
    thresholds = [0.95,         0.95,          0.95,         0.99]
    t2345_colors = ['steelblue' if v >= thr else 'tomato'
                    for v, thr in zip(t2345_values, thresholds)]
    bars2 = ax_right.bar(t2345_labels, t2345_values,
                         color=t2345_colors, edgecolor='black', width=0.5)
    ax_right.axhline(0.95, color='red', linestyle='--',
                     linewidth=1.2, label='95% threshold (T2–4)')
    ax_right.axhline(0.99, color='darkorange', linestyle=':',
                     linewidth=1.2, label='99% threshold (T5)')
    ax_right.set_ylim(0, 1.1)
    ax_right.set_ylabel('Rate')
    ax_right.set_title('Tests 2–5 — Projection & Pass-Through')
    ax_right.legend(fontsize=9)
    for bar, val in zip(bars2, t2345_values):
        ax_right.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                      f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.suptitle('Safety Boundary Classifier — Validation Results',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    os.makedirs('am_plot', exist_ok=True)
    plt.savefig(os.path.join('am_plot', 'am_validation.png'), dpi=150)
    plt.close()
    print(f"[Plot] Saved validation bar chart → am_plot/am_validation.png")
    
    return all_passed


if __name__ == "__main__":
    run_validation()
