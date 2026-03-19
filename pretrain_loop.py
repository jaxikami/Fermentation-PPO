"""
Pretraining loop for the Fermentation-PPO project.

This script trains an ActionProjectionNetwork (safeguard manifold) to project 
unsafe actions into safe operational regions for the multi-reactor FermentationEnv.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from data_gen import get_fresh_batch_dataset
from env import FermentationEnv, get_main_reactor_config

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class ActionProjectionNetwork(nn.Module):
    """
    A Neural Network that projects unsafe actions back into the safe operational region
    for the multi-reactor FermentationEnv.
    """

    def __init__(self, state_dim, action_dim, latent_dim=256):
        super(ActionProjectionNetwork, self).__init__()

        self.input_layer = nn.Linear(state_dim + action_dim, latent_dim)

        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        self.final_layer = nn.Linear(latent_dim, action_dim)

        nn.init.uniform_(self.final_layer.weight, -1e-2, 1e-2)
        nn.init.constant_(self.final_layer.bias, 0)
        self.elu = nn.ELU()

    def forward(self, state_norm, nom_act_norm):
        """
        Forward pass to project nominal actions to safe actions.

        Args:
            state_norm: Normalized state tensor.
            nom_act_norm: Normalized nominal action tensor.

        Returns:
            Projected action tensor clamped to valid action space.
        """
        # We don't need a static normalization buffer because state_norm
        # is already flattened and normalized to [0, 1] internally by FermentationEnv
        x_in = torch.cat([state_norm, nom_act_norm], dim=1)
        x_proj = self.elu(self.input_layer(x_in))

        x_res = self.res_block1(x_proj)
        x_combined = self.elu(x_res + x_proj)

        # Delta correction (ReLU assumes we always want to push flow downward to stay safe)
        # Note: if there's a constraint that requires increasing a value, ReLU would be a problem.
        # But for mass limit / stock depletion / storage overfill, we always restrict flow.
        # The exception is Minimum Mass constraint checking...
        # To handle both up and down shifts, we skip relu on delta to allow negative corrections
        # and clamp the final output.
        delta = self.final_layer(x_combined)
        u_nn = nom_act_norm - delta

        # Ensure it stays within standard action space limits
        return torch.clamp(u_nn, min=-1.0, max=1.0)


def run_pretraining(epochs=100000, batch_size=65536, buffer_size=2000000, refresh_interval=100):
    """
    Executes the pretraining loop for the safeguard manifold.

    Args:
        epochs (int): Total number of pretraining epochs.
        batch_size (int): Batch size for training.
        buffer_size (int): Size of the dataset buffer.
        refresh_interval (int): How often (in epochs) to refresh the dataset buffer.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=3, Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
    )
    model = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    steps_per_epoch = buffer_size // batch_size
    # CosineAnnealingWarmRestarts provides periodic LR spikes.
    # We align each restart with dataset refresh boundaries so LR is highest
    # right after a new buffer is generated, then decays until the next refresh.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=refresh_interval,  # restart period in epochs
        T_mult=2,
        eta_min=1e-5
    )
    # After every 'refresh_interval' (or restart cycle)
    decay_factor = 0.97  # Reduce peak LR by 3% each time
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay_factor
    scheduler.base_lrs = [group['lr'] for group in optimizer.param_groups]
    
    raw_history = []
    unbiased_history = []
    early_stop_threshold = 1e-5
    required_success_per_buffer = 90
    buffer_success_count = 0

    best_moving_avg = float('inf')
    plateau_counter = 0
    patience = 2000
    window_size = 200
    improvement_threshold = 1e-3
    min_training = 10000

    pbar = tqdm(range(epochs), desc="Training Safeguard Manifold")
    # Using Automatic Mixed Precision (AMP) to speed up large batch training
    if device.type == 'cuda':
        scaler = GradScaler('cuda')
    else:
        scaler = None

    for epoch in pbar:
        if epoch % refresh_interval == 0:
            buffer_success_count = 0
            b_s_raw, b_a_norm, b_y_target = get_fresh_batch_dataset(
                buffer_size, bias=0.7)

        model.train()
        epoch_raw_loss = 0
        epoch_unbiased_loss = 0

        indices = torch.randperm(buffer_size, device=device)

        for i in range(0, buffer_size, batch_size):
            batch_idx = indices[i: i + batch_size]
            b_s = b_s_raw[batch_idx]
            b_a = b_a_norm[batch_idx]
            b_y = b_y_target[batch_idx]

            optimizer.zero_grad()

            def calculate_loss():
                # 1. Get predictions and internal delta
                # To be truly precise, we want to penalize the 'delta' output directly
                # so the network learns that Safe Zone == Zero Correction.
                
                # We'll modify the forward pass slightly or access the delta if possible.
                # For now, we'll use (pred_y - b_a) as the proxy for delta.
                pred_y = model(b_s, b_a)
                
                # 2. Define the "Hard" Safe Zone Mask
                # Samples where the supervisor says the action is already 100% safe.
                # We use a tiny epsilon for float comparison.
                is_safe_mask = (torch.abs(b_y - b_a) < 1e-6).float() 
                
                # 3. Standard Regression Loss (Global)
                # This ensures the network follows the supervisor everywhere.
                unbiased_mse_batch = torch.mean((pred_y - b_y)**2)

                # 4. High-Precision Identity Loss (Targeted)
                # We only penalize deviations from 'b_a' on samples that are actually safe.
                # Multiplying by the mask and then taking the mean of the whole batch
                # keeps the gradient scale stable compared to the global MSE.
                identity_loss = torch.mean(((pred_y - b_a)**2) * is_safe_mask)
                
                # 5. Flow-Specific Safety Penalty
                # Emphasis on the 3 flow dimensions (LF, C5, Out)
                prediction_error = pred_y - b_y
                flow_err = prediction_error.view(-1, env.n_reactors, 4)[:, :, 1:4]
                loss_safety = torch.mean(flow_err**2)

                # 6. Combined Total Loss (Fixed double-counting)
                # We increase the weight of identity_loss because the mask 
                # naturally zeros out many samples, lowering the raw value.
                total_loss_batch = (
                    1.0 * unbiased_mse_batch + 
                    8.0 * loss_safety + 
                    15.0 * identity_loss
                )
                
                return total_loss_batch, unbiased_mse_batch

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

            # Step with fractional epoch so warm restarts occur exactly at
            # epoch multiples of refresh_interval.
            scheduler.step(epoch + i / steps_per_epoch)

            epoch_raw_loss += total_loss.item()
            epoch_unbiased_loss += unbiased_mse.item()

        avg_unbiased = epoch_unbiased_loss / (buffer_size / batch_size)
        raw_history.append(epoch_raw_loss / (buffer_size / batch_size))
        unbiased_history.append(avg_unbiased)

        if len(raw_history) >= window_size and epoch >= min_training:
            current_moving_avg = np.mean(raw_history[-window_size:])

            if current_moving_avg < best_moving_avg * (1 - improvement_threshold):
                best_moving_avg = current_moving_avg
                plateau_counter = 0
            else:
                plateau_counter += 1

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

    torch.save(model.state_dict(), "action_projection_network.pth")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    def moving_average(values, window):
        values_np = np.asarray(values, dtype=np.float64)
        cumulative = np.cumsum(values_np)
        smoothed = np.empty_like(values_np)

        for idx in range(len(values_np)):
            start_idx = max(0, idx - window + 1)
            total = cumulative[idx] - (cumulative[start_idx - 1] if start_idx > 0 else 0.0)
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

    ax1.set_yscale('log')
    ax2.set_yscale('log')

    plt.title("Safeguard Convergence: 500-Epoch Moving Averages")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("manifold_convergence.png")
    plt.close()


if __name__ == "__main__":
    run_pretraining()
