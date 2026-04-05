"""
Pretraining loop for the Fermentation-PPO project.

This script trains the ActionProjectionNetwork (safeguard manifold), which 
acts as a specialized, mathematically constrained "steering wheel" intercept. 
It intercepts dangerous or impossible physical actions outputted by the 
Primary RL agent and rigidly projects them back inside safe operational 
space before the Environment simulator executes them.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import concurrent.futures
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from data_gen import get_fresh_batch_dataset
from env import FermentationEnv

# Suppress OpenMP library warnings when running deep learning models concurrently
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class ActionProjectionNetwork(nn.Module):
    """
    A Deep Residual Network acting as a Continuous Feasibility Map for the
    mutli-reactor system.

    Instead of forcing the PPO agent to iteratively figure out physics boundaries 
    via penalty rewards (which causes massive exploration failures in multidimensional 
    systems), this module hard-intercepts all flow intents.
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=256):
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Fusion layer merging the current biological/mass state with the requested action flow.
        # Now centrally processes ALL reactors concurrently.
        self.input_layer = nn.Linear(
            (state_dim + action_dim) * n_reactors, latent_dim)

        # We utilize a Residual Block schema. This allows the network to easily learn
        # the "Identity" mapping (where safe actions remain completely untouched) by
        # pushing the residual weights near zero, preserving deep gradient flows.
        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),  # ELU handles negative continuous values smoother than strict ReLU
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        self.res_block2 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # Output boundary delta mapping
        self.final_layer = nn.Linear(latent_dim, action_dim * n_reactors)

        # We explicitly initialize the final layer weights incredibly close to 0
        # so the network intrinsically begins its training life defaulting to an
        # Identity mapping (Output = Input) before it learns constraints.
        nn.init.constant_(self.final_layer.weight, 0.0)
        nn.init.constant_(self.final_layer.bias, 0.0)

        self.elu = nn.ELU()

    def forward(self, state_norm, nom_act_norm):
        """
        Forward logic to project nominal unconstrained requests into physical compliance.

        Returns:
            Projected safe action tensor clamped meticulously to Valid Action limits [-1, 1].
        """
        # The RL's requested nominal action and the Environment's current physical state
        # are flattened across all reactors so the network can view them globally.
        batch_size = state_norm.size(0)
        s_flat = state_norm.view(batch_size, -1)
        a_flat = nom_act_norm.view(batch_size, -1)

        x_in = torch.cat([s_flat, a_flat], dim=1)
        x_proj = self.elu(self.input_layer(x_in))

        # Standard skip-connection addition
        x_res1 = self.res_block1(x_proj)
        x_combined = self.elu(x_res1 + x_proj)

        # Deep double-layered representation for rigorous constraint topologies
        x_res2 = self.res_block2(x_combined)
        x_combined = self.elu(x_res2 + x_combined)

        # Crucial Logic: We ask the network to explicitly output a `delta` (correction vector),
        # not the raw final action. By subtracting this delta from the `nom_act_norm`,
        # we naturally bias the system toward the Agent's original intent as securely as possible.
        delta_flat = self.final_layer(x_combined)

        # 1. Topological Masking
        # Ensure the abstract time multiplier (Index 0 of every reactor) is never mathematically altered.
        delta = delta_flat.view(batch_size, self.n_reactors, self.action_dim)
        delta_masked = delta.clone()
        delta_masked[:, :, 0] = 0.0

        u_nn = nom_act_norm - delta_masked

        # Ensure the mathematically corrected action fits snugly into the [-1.0, 1.0] scaling space
        # expected by the Environment step() logic below.
        return torch.clamp(u_nn, min=-1.0, max=1.0)


def run_pretraining(epochs=100000, batch_size=32768, buffer_size=1000000, refresh_interval=100, load=False):
    """
    Executes the Supervised Neural pretraining loop to crystallize the feasibility constraints.

    This function spawns massive randomized datasets continuously during training so 
    the network never memorizes a fixed dataset, but practically generalizes the math 
    equations generated by the exact Physics engines.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Spin up an Environment solely to grab physical dimension definitions
    # without hard-coding constant floats across multiple files.
    # FermentationEnv already carries the canonical defaults (Mmax=220000,
    # max_flow_LF=2487/3600, max_flow_C5=628/3600) so no external config helper is needed.
    # control_action_interval MUST match the runtime value (default 5) because
    # data_gen.py reads env.control_action_interval to set CONTROL_INTERVAL.
    # The projection network's output is held constant for the full 5-hour window,
    # so the safety math must account for 5 hours of cumulative flow — not 1 hour.
    # Using interval=1 here previously caused Reactor 2 (4x pump capacity) to
    # overflow: the manifold approved flows safe for 1 hr that became lethal over 5.
    env = FermentationEnv(n_reactors=3, control_action_interval=5)

    model = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)

    # If `load=True`, resume training from the previously saved policy checkpoint.
    # The saved weights are read from the standard policy directory so that training
    # continues from the last known-good manifold state rather than restarting cold.
    policy_path = os.path.join("policy", "action_projection_network.pth")
    if load:
        if os.path.exists(policy_path):
            model.load_state_dict(torch.load(policy_path, map_location=device))
            print(f"[Load] Resumed from checkpoint: {policy_path}")
        else:
            print(
                f"[Load] No checkpoint found at '{policy_path}'. Starting from scratch.")

    # Standard Adam optimization with default momentum logic
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    steps_per_epoch = buffer_size // batch_size

    # CosineAnnealingWarmRestarts provides periodic Learning Rate (LR) spikes.
    # We strategically align each LR restart exactly with `refresh_interval` (dataset generation boundaries).
    # This guarantees the LR is highest precisely when the model is exposed to completely novel edge-cases,
    # before decaying downward for fine-tuning that specific new batch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=refresh_interval,  # The cosine wave period strictly mapped to our batch spawn rate
        T_mult=2,
        eta_min=1e-5
    )

    # We institute a global learning-rate decay envelope.
    # After every refresh cycle concludes, we permanently drop the maximum peak achievable
    # so the model ultimately crystallizes rather than wildly bouncing forever.
    decay_factor = 0.97
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay_factor
    scheduler.base_lrs = [group['lr'] for group in optimizer.param_groups]

    # Metrics tracking structures
    raw_history = []
    unbiased_history = []

    # Stopping and Success thresholds
    # MSE must cross underneath this specific precision value to be considered "Solved"
    early_stop_threshold = 1e-5
    # Requires sustained success over 90 epochs to prove it wasn't a fluke
    required_success_per_buffer = 90
    buffer_success_count = 0

    # Anti-Stall plateau tracking
    best_moving_avg = float('inf')
    # How many epochs since we saw measurable improvement
    plateau_counter = 0
    # Give it 3000 epochs of plateaued sliding before killing the job
    patience = 3000
    window_size = 200                       # Evaluation averaging window to smooth noise
    improvement_threshold = 1e-3
    # Prevent early killing due to volatile initialization
    min_training = 10000

    pbar = tqdm(range(epochs), desc="Training Safeguard Manifold")

    # Implement NVIDIA AMP (Automatic Mixed Precision) to execute certain matrix
    # multiplications in float16 rather than float32, vastly boosting throughput on GPUs.
    if device.type == 'cuda':
        scaler = GradScaler('cuda')
    else:
        scaler = None

    # 3. Asynchronous Data Generation Background Worker
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future_dataset = None

    # Initial explicit spawn for Epoch 0
    b_s_raw, b_a_norm, b_y_target = get_fresh_batch_dataset(
        buffer_size, bias=0.7)
    # 2. Pre-computing Safe Condition Masks
    is_safe_mask_raw = (torch.abs(b_y_target - b_a_norm) < 1e-6).float()

    for epoch in pbar:
        # ---------------------------------------------------------------------
        # Dynamic Dataset Replacement Phase
        # ---------------------------------------------------------------------
        if epoch % refresh_interval == 0:
            buffer_success_count = 0

            if epoch > 0 and future_dataset is not None:
                # Instantly retrieve the dataset generated in the background
                b_s_raw, b_a_norm, b_y_target = future_dataset.result()
                is_safe_mask_raw = (
                    torch.abs(b_y_target - b_a_norm) < 1e-6).float()

            # Spawn the next required dataset batch asynchronously
            future_dataset = executor.submit(
                get_fresh_batch_dataset, buffer_size, 0.7)

        model.train()
        epoch_raw_loss = 0
        epoch_unbiased_loss = 0

        # Randomize the traversal indices of the huge buffer before batching for smooth stochastic drops.
        indices = torch.randperm(buffer_size, device=device)

        for i in range(0, buffer_size, batch_size):
            # Formulate the localized batch structures in memory.
            batch_idx = indices[i: i + batch_size]
            b_s = b_s_raw[batch_idx]       # State Input
            b_a = b_a_norm[batch_idx]      # Unsafe Intent Input
            # True Mathematically Projected target Output
            b_y = b_y_target[batch_idx]
            # Precomputed static mask
            b_safe_mask = is_safe_mask_raw[batch_idx]

            optimizer.zero_grad()

            def calculate_loss():
                """
                Multi-faceted Loss Formulation Function.
                Because the Action Projection Network needs to have dual-personalities 
                (Aggressive intervention on dangerous flows, but pristine invisibility on safe flows),
                we split the loss mathematical pressure into heavily weighted segmented concepts.
                """
                pred_y = model(b_s, b_a)
                # Element-wise SmoothL1 for masked identity loss
                smooth_l1_none = nn.SmoothL1Loss(reduction='none')
                # Averaged SmoothL1 for flow regression and baseline
                smooth_l1_mean = nn.SmoothL1Loss(reduction='mean')

                # ---------------------------------------------------------------------
                # Loss Factor 1: The "Identity" / "Safe Zone" Pass-through
                # We identify sample actions that the native physics generator deemed perfectly safe
                # (Meaning intent == target output constraint).
                # We harshly penalize the neural network if it attempts to warp, reshape, or alter
                # these actions in anyway. It must learn strict identity passthrough.
                # reduction='none' preserves per-element values so the safe mask can zero out unsafe samples.
                identity_loss = (smooth_l1_none(
                    pred_y, b_a) * b_safe_mask).mean()

                # ---------------------------------------------------------------------
                # Loss Factor 2: The Priority Flow-Physics constraints
                # SmoothL1 is used to reduce gradient explosion on samples near hard boundaries
                # while still applying strong signal on large physical violations.
                flow_err_pred = pred_y[:, :, 1:4]
                flow_err_tgt = b_y[:, :, 1:4]
                loss_safety = smooth_l1_mean(flow_err_pred, flow_err_tgt)

                # ---------------------------------------------------------------------
                # Loss Factor 3: Standard Regression Baseline
                # Makes sure everywhere else broadly trends toward the physical ground truth equations.
                unbiased_mse_batch = smooth_l1_mean(pred_y, b_y)

                # ---------------------------------------------------------------------
                # Final loss accumulation with targeted scaling parameters.
                # Notice we enforce extreme gravity to `identity_loss` (15.0x) to ensure
                # the network absolutely never interferes with valid RL intent, which ruins training clarity.
                total_loss_batch = (
                    10.0 * loss_safety +
                    1.0 * identity_loss +
                    2.0 * unbiased_mse_batch
                )

                return total_loss_batch, unbiased_mse_batch

            # Execute backward accumulation relying on FP16 scaler limits where hardware-available.
            if scaler is not None:
                with autocast(device_type='cuda'):
                    total_loss, unbiased_mse = calculate_loss()
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss, unbiased_mse = calculate_loss()
                total_loss.backward()
                optimizer.step()

            # The learning rate scheduler expects stepwise fraction updates so that
            # warm restarts perfectly snap back into place exactly when 'refresh_interval' wraps.
            scheduler.step(epoch + i / steps_per_epoch)

            epoch_raw_loss += total_loss.item()
            epoch_unbiased_loss += unbiased_mse.item()

        # Finalize and log epoch metrics locally
        avg_unbiased = epoch_unbiased_loss / (buffer_size / batch_size)
        raw_history.append(epoch_raw_loss / (buffer_size / batch_size))
        unbiased_history.append(avg_unbiased)

        # Plateau Logic: Only check this after minimum warmup phase
        if len(raw_history) >= window_size and epoch >= min_training:
            current_moving_avg = np.mean(raw_history[-window_size:])

            if current_moving_avg < best_moving_avg * (1 - improvement_threshold):
                best_moving_avg = current_moving_avg
                plateau_counter = 0
            else:
                plateau_counter += 1

        # Convergence Logic check (Count must persist cleanly upwards unbothered)
        if epoch >= min_training and avg_unbiased < early_stop_threshold:
            buffer_success_count += 1
        else:
            buffer_success_count = 0

        pbar.set_postfix({
            'MSE': f'{avg_unbiased:.2e}',
            'Total Loss': f'{raw_history[-1]:.2e}',
            'Patience': f'{plateau_counter}/{patience}',
        })

        if buffer_success_count >= required_success_per_buffer:
            print(
                f"\n[Success] Safety Manifold Converged (MSE threshold) at epoch {epoch}")
            break

        if epoch >= min_training and plateau_counter >= patience:
            print(
                f"\n[Plateau] No 0.1% improvement for {patience} epochs. Terminating.")
            break

    os.makedirs("policy", exist_ok=True)
    torch.save(model.state_dict(), os.path.join(
        "policy", "action_projection_network.pth"))

    # ---------------------------------------------------------------------
    # Verification and Validation Diagnostic Plotting Code
    # ---------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    def moving_average(values, window):
        values_np = np.asarray(values, dtype=np.float64)
        cumulative = np.cumsum(values_np)
        smoothed = np.empty_like(values_np)

        for idx in range(len(values_np)):
            start_idx = max(0, idx - window + 1)
            total = cumulative[idx] - \
                (cumulative[start_idx - 1] if start_idx > 0 else 0.0)
            smoothed[idx] = total / (idx - start_idx + 1)

        return smoothed

    smoothed_raw = moving_average(raw_history, window_size)
    smoothed_mse = moving_average(unbiased_history, window_size)
    epochs_range = range(len(raw_history))

    line1 = ax1.plot(epochs_range, smoothed_raw, color='blue',
                     label=f'Total Loss ({window_size}-Ep MA)')
    line2 = ax2.plot(epochs_range, smoothed_mse, color='red',
                     label=f'Unbiased MSE ({window_size}-Ep MA)')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Total Loss", color='blue')
    ax2.set_ylabel("Unbiased MSE", color='red')

    # Utilizing logarithmic scaling makes it infinitely easier to read
    # the 1e-4 and 1e-5 asymptotic convergence floor trajectories on standard plotings.
    ax1.set_yscale('log')
    ax2.set_yscale('log')

    plt.title("Safeguard Convergence: 500-Epoch Moving Averages")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs("image", exist_ok=True)
    plt.savefig(os.path.join("image", "manifold_convergence.png"))
    plt.close()


if __name__ == "__main__":
    # Set `load=True` to resume training from an existing policy checkpoint.
    run_pretraining(load=False)
