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
from env import FermentationEnv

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


def run_pretraining(epochs=50000, batch_size=65536, buffer_size=2000000, refresh_interval=100):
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

    env = FermentationEnv()
    model = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=500, min_lr=1e-5
    )

    raw_history = []
    unbiased_history = []
    early_stop_threshold = 1e-4
    required_success_per_buffer = 90
    buffer_success_count = 0

    best_moving_avg = float('inf')
    plateau_counter = 0
    patience = 1000
    window_size = 200
    improvement_threshold = 0.001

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
                buffer_size, bias=0.5)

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
                """Calculates the loss for the current batch."""
                pred_y = model(b_s, b_a)

                # Check if nominal action was already safe (target didn't change it much)
                is_safe = torch.all(torch.abs(b_a - b_y) <
                                    1e-7, dim=1, keepdim=True)

                # Asymmetric Loss Function
                loss_identity = torch.mean(
                    (pred_y - b_a)**2, dim=1, keepdim=True)

                # We penalize more strongly if our projection overshoots the target safely allowed value
                # (since target_y is the maximum allowed operation before failure)
                # violation = predicted - mathematically allowable
                violation = torch.clamp(pred_y - b_y, min=1e-6)
                loss_safety = torch.mean(
                    100.0 * (violation**2), dim=1, keepdim=True)

                total_loss_batch = torch.where(
                    is_safe, loss_identity * 10.0, loss_safety).mean()
                unbiased_mse_batch = torch.mean((pred_y - b_y)**2)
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

            epoch_raw_loss += total_loss.item()
            epoch_unbiased_loss += unbiased_mse.item()

        avg_unbiased = epoch_unbiased_loss / (buffer_size / batch_size)
        raw_history.append(epoch_raw_loss / (buffer_size / batch_size))
        unbiased_history.append(avg_unbiased)
        scheduler.step(raw_history[-1])

        if len(raw_history) >= window_size and epoch >= 7000:
            current_moving_avg = np.mean(raw_history[-window_size:])

            if current_moving_avg < best_moving_avg * (1 - improvement_threshold):
                best_moving_avg = current_moving_avg
                plateau_counter = 0
            else:
                plateau_counter += 1

        if epoch >= 10000 and avg_unbiased < early_stop_threshold:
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

        if epoch >= 10000 and plateau_counter >= patience:
            print(
                f"\n[Plateau] No 0.1% improvement for {patience} epochs. Terminating.")
            break

    torch.save(model.state_dict(), "action_projection_network.pth")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    if len(raw_history) >= window_size:
        moving_avg_raw = np.convolve(raw_history, np.ones(
            window_size)/window_size, mode='valid')
        moving_avg_mse = np.convolve(unbiased_history, np.ones(
            window_size)/window_size, mode='valid')
        epochs_range = range(window_size - 1, len(raw_history))

        line1 = ax1.plot(epochs_range, moving_avg_raw, color='blue',
                         label=f'Total Loss ({window_size}-Ep MA)')
        line2 = ax2.plot(epochs_range, moving_avg_mse, color='red',
                         label=f'Unbiased MSE ({window_size}-Ep MA)')
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper right')
    else:
        line1 = ax1.plot(raw_history, color='blue',
                         label='Total Weighted Loss')
        line2 = ax2.plot(unbiased_history, color='red', label='Unbiased MSE')
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper right')

    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Total Loss", color='blue')
    ax2.set_ylabel("Unbiased MSE", color='red')

    ax1.set_yscale('log')
    ax2.set_yscale('log')

    plt.title("Safeguard Convergence: 200-Epoch Moving Averages")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("manifold_convergence.png")
    plt.close()


if __name__ == "__main__":
    run_pretraining()
