import os
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from env import FermentationEnv
from main import n_reactors
from pretrain_loop import FeasibilityPolicy, get_one_hot_state, INPUT_DIM, ACTION_DIM
from stage_gen import (
    _randomize_env_state,
    _get_guaranteed_safe_action,
    check_feasibility,
    _projected_min_margin,
    NEAR_BOUNDARY_MARGIN_MAX
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_near_boundary_states(env_instance, n_samples):
    """
    Generates states that are close to limits but have a guaranteed safe action.
    By skipping full survival time checks, this runs extremely fast.
    """
    states = []
    near_margin_cap = NEAR_BOUNDARY_MARGIN_MAX
    near_attempts = 0

    pbar = tqdm(total=n_samples, desc="Generating Near-Boundary States")
    while len(states) < n_samples:
        _randomize_env_state(env_instance, boundary_focused=True)
        initial_state = env_instance.get_state_norm()
        safe_action = _get_guaranteed_safe_action(
            env_instance, conservative=True)

        # Must have a guaranteed solution
        feasibility_score = float(check_feasibility(
            env_instance, initial_state, safe_action).squeeze())

        if feasibility_score <= 0.99:
            near_attempts += 1
            if near_attempts > 5000:
                near_margin_cap = min(0.08, near_margin_cap + 0.005)
                near_attempts = 0
            continue

        # Must be close to failing
        min_margin = _projected_min_margin(
            env_instance, initial_state, safe_action)
        if (min_margin >= 0.0) and (min_margin <= near_margin_cap):
            states.append(initial_state)
            pbar.update(1)
            near_attempts = 0
        else:
            near_attempts += 1
            if near_attempts > 5000:
                near_margin_cap = min(0.08, near_margin_cap + 0.005)
                near_attempts = 0

    pbar.close()
    return np.array(states, dtype=np.float32)


def verify_feasibility_net():
    env = FermentationEnv(n_reactors=n_reactors)
    policy = FeasibilityPolicy(INPUT_DIM, ACTION_DIM).to(DEVICE)
    policy_path = "feasibility_policy.pth"

    if not os.path.exists(policy_path):
        print(
            f"Error: {policy_path} not found. Ensure the policy is trained before verifying.")
        return

    policy.load_state_dict(torch.load(
        policy_path, map_location=DEVICE, weights_only=True))
    policy.eval()

    n_samples = 5000
    print(
        f"Generating {n_samples} close-to-failing states with guaranteed solutions...")
    states_np = generate_near_boundary_states(env, n_samples)

    # Generate random physical actions [-1, 1] meant to trigger violations
    unsafe_actions_np = (np.random.rand(n_samples, ACTION_DIM) * 2) - 1

    states_t = torch.FloatTensor(states_np).to(DEVICE)
    unsafe_actions_t = torch.FloatTensor(unsafe_actions_np).to(DEVICE)

    # Convert to one-hot for the policy
    oh_states = get_one_hot_state(states_t, n_reactors)

    print("Passing unsafe actions through the Feasibility Policy...")
    with torch.no_grad():
        safe_actions_t = policy(oh_states, unsafe_actions_t)

    safe_actions_np = safe_actions_t.cpu().numpy()

    print("Evaluating actual physical feasibility after correction...")
    # Add dummy samples dimension because check_feasibility supports (batch, samples, actions)
    raw_data = check_feasibility(
        env, states_np, safe_actions_np, return_raw=True)
    total_dist = raw_data['total_dist'].flatten()

    # Set threshold for numerical inaccuracies (zero violation check)
    numerical_threshold = 1e-4
    violations = np.sum(total_dist > numerical_threshold)
    success_rate = ((n_samples - violations) / n_samples) * 100

    max_dist = np.max(total_dist) if len(total_dist) > 0 else 0
    avg_dist = np.mean(total_dist) if len(total_dist) > 0 else 0

    print(f"\n--- Verification Results ---")
    print(f"Total States Tested            : {n_samples}")
    print(f"States with Violations         : {violations}")
    print(f"Success Rate                   : {success_rate:.2f}%")
    print(f"Max Violation Distance         : {max_dist:.6f}")
    print(f"Average Violation Distance     : {avg_dist:.6f}")

    # Optional: Save a visual plot of how close the states are
    try:
        plt.figure(figsize=(8, 5))
        plt.hist(total_dist, bins=50, color='blue', alpha=0.7)
        plt.axvline(x=numerical_threshold, color='red',
                    linestyle='dashed', linewidth=2, label='Violation Threshold')
        plt.title("Distribution of Feasibility Constraint Distances (Errors)")
        plt.xlabel("Total Distance from Safe Boundary")
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("feasibility_verification_errors.png")
        print("Saved error distribution plot to 'feasibility_verification_errors.png'.")
    except Exception as e:
        print(f"Failed to generate plot: {e}")

    if violations > 0:
        print(
            f"\nWARNING: Feasibility net failed to perfectly prevent violations in {violations} cases.")
        print("Though the net did not achieve 0 violations, it might still map practically feasible actions.")
    else:
        print("\nSUCCESS: Verification Passed! Feasibility net successfully allowed for 0 violations.")


if __name__ == "__main__":
    verify_feasibility_net()
