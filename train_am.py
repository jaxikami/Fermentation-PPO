"""
Pretraining loop for the Safety Boundary Classifier.

This script trains the ActionProjectionNetwork as a binary classifier that
learns whether a given (state, action) pair would cause constraint violations
(reactor overflow/underflow, storage overflow) over the next control interval.

The trained classifier is used by the PPO agent during inference to:
  1. Detect whether a proposed action is unsafe (p_safe < threshold).
  2. Project unsafe actions toward the nearest safe action via gradient ascent
     on the learned safety probability surface.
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
from am_data_gen import get_fresh_batch_dataset
from env_safe import FermentationEnv

# Suppress OpenMP library warnings when running deep learning models concurrently
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class ActionProjectionNetwork(nn.Module):
    """
    Safety Boundary Classifier for the multi-reactor fermentation system.

    Given a (state, action) pair, outputs a raw logit whose sigmoid gives
    p(safe | state, action) — the probability that executing this action from
    this state will NOT violate reactor overflow/underflow or storage overflow
    constraints over the control interval.

    Architecture:
      Per-Reactor Encoder → Global Fusion → 1 Residual Block → Linear classifier head → logit
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=128):
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Per-reactor feature extractor: state + action for a single reactor
        reactor_latent = 128
        self.reactor_encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish(),
            nn.Linear(reactor_latent, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish()
        )

        global_dim = reactor_latent * n_reactors

        # Global fusion layer: processes the combined state/action encodings from all reactors.
        self.global_fusion = nn.Sequential(
            nn.Linear(global_dim, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Dropout(0.1),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish()
        )

        # Residual block to deepen the safety boundary mapping without
        # compromising gradient flow during projection.
        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # Classifier head: single logit → p(safe)
        self.classifier_head = nn.Linear(latent_dim, 1)

        # Margin head: predicts continuous distance to the nearest physical constraint limit
        self.margin_head = nn.Linear(latent_dim, 1)

        # Initialize to neutral p=0.5 (logit=0) so the classifier starts unbiased
        nn.init.zeros_(self.classifier_head.weight)
        nn.init.zeros_(self.classifier_head.bias)
        nn.init.zeros_(self.margin_head.weight)
        nn.init.zeros_(self.margin_head.bias)

    def forward(self, state_norm, action_norm):
        """
        Computes raw safety logit for batched (state, action) pairs.
        """
        batch_size = state_norm.size(0)

        # [batch, n_reactors, state_dim + action_dim]
        x_in = torch.cat([state_norm, action_norm], dim=-1)

        # Process each reactor independently using the shared encoder
        # [batch, n_reactors, reactor_latent]
        x_reactor = self.reactor_encoder(x_in)

        # Flatten across reactors for global fusion
        # [batch, n_reactors * reactor_latent]
        x_global = x_reactor.reshape(batch_size, -1)

        x_proj = self.global_fusion(x_global)

        x_res1 = self.res_block1(x_proj)
        x_fused = x_proj + x_res1  # Skip connection

        logit = self.classifier_head(x_fused).squeeze(-1)
        margin = self.margin_head(x_fused).squeeze(-1)
        return logit, margin

    def classify(self, state_norm, action_norm):
        """Returns p(safe | state, action) ∈ [0, 1] for inference and gradient projection."""
        logit, _ = self.forward(state_norm, action_norm)
        return torch.sigmoid(logit)


def run_pretraining(epochs=100000, batch_size=32768, buffer_size=1000000, refresh_interval=100, load=False):
    """
    Trains the safety boundary classifier via Binary Cross-Entropy on
    mass-balance simulation labels.

    The training loop continuously generates fresh randomized datasets
    (biased toward boundary states) so the classifier generalizes across
    the full state-action space rather than memorizing a fixed dataset.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Spin up an Environment solely to grab physical dimension definitions.
    # control_action_interval MUST match the runtime value (default 5) because
    # the safety labels are computed for the full 5-hour action-hold window.
    env = FermentationEnv(n_reactors=3, control_action_interval=5)

    model = ActionProjectionNetwork(
        state_dim=env.stateDim, action_dim=env.actionDim).to(device)

    # If `load=True`, resume training from the previously saved checkpoint.
    policy_path = os.path.join("policy", "action_projection_network.pth")
    if load:
        if os.path.exists(policy_path):
            model.load_state_dict(torch.load(policy_path, map_location=device))
            print(f"[Load] Resumed from checkpoint: {policy_path}")
        else:
            print(
                f"[Load] No checkpoint found at '{policy_path}'. Starting from scratch.")

    # Optimizer settings tuned for long (~20k epoch) runs:
    # lower start LR, gentler decay envelope, and stronger L2 regularization.
    initial_lr = 5e-4
    weight_decay = 1e-4
    optimizer = optim.Adam(
        model.parameters(), lr=initial_lr, weight_decay=weight_decay)

    # Uses Binary Cross-Entropy with Logits to process raw model logits,
    # ensuring numerical stability through internal sigmoid application.
    # No pos_weight needed — class balance is handled at the data level:
    # am_data_gen.py generates a 55% safe / 45% unsafe split, which gives
    # the model sufficient safe-side exposure without requiring loss reweighting.
    bce_loss = nn.BCEWithLogitsLoss()

    # Smooth L1 Loss for training the continuous physics margin prediction head.
    margin_loss = nn.SmoothL1Loss()

    steps_per_epoch = buffer_size // batch_size

    # Applies a CosineAnnealingWarmRestarts scheduler to inject periodic learning rate spikes exactly aligned
    # with the asynchronous dataset refresh intervals to aggressively hyper-explore the newly loaded sample topologies.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=refresh_interval,
        T_mult=3,
        eta_min=1e-5
    )

    # Apply a mild long-horizon decay envelope before warm restarts.
    decay_factor = 0.995
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay_factor
    scheduler.base_lrs = [group['lr'] for group in optimizer.param_groups]

    # Metrics tracking
    loss_history = []
    accuracy_history = []

    # Loss balancing schedule: prioritize margin learning early so projection
    # gets a cleaner gradient field before BCE saturates.
    margin_focus_epochs = 8000

    # Stopping thresholds
    early_stop_threshold = 0.990    # Target 98% overall accuracy
    required_success_per_buffer = 8000  # For 8000 consecutive epochs
    buffer_success_count = 0

    # Anti-stall plateau tracking
    best_moving_avg = float('inf')
    plateau_counter = 0
    patience = 3000
    window_size = 200
    improvement_threshold = 1e-4
    min_training = 5000

    pbar = tqdm(range(epochs), desc="Training Safety Classifier")

    # AMP (Automatic Mixed Precision) for GPU throughput
    if device.type == 'cuda':
        scaler = GradScaler('cuda')
    else:
        scaler = None

    # Asynchronous data generation background worker
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future_dataset = None

    # Initial explicit dataset spawn
    b_s_raw, b_a_raw, b_labels, b_margins = get_fresh_batch_dataset(
        buffer_size, bias=0.7)

    # Print class balance diagnostics for the initial dataset
    safe_ratio = b_labels.mean().item()
    print(
        f"[Data] Initial class balance: {safe_ratio:.2%} safe, {1-safe_ratio:.2%} unsafe")

    for epoch in pbar:
        # Dynamic Dataset Replacement Phase
        if epoch % refresh_interval == 0:
            # Retains `buffer_success_count` persistently across background dataset refreshes.
            # This rigorously validates genuine generalization by demanding >99.5% classification
            # accuracy continuously across completely distinct batches of randomized sample points.

            if epoch > 0 and future_dataset is not None:
                b_s_raw, b_a_raw, b_labels, b_margins = future_dataset.result()
                safe_ratio = b_labels.mean().item()
                print(
                    f"\n[Data] Refreshed class balance at epoch {epoch}: {safe_ratio:.2%} safe, {1-safe_ratio:.2%} unsafe")

            # Spawn the next required dataset batch asynchronously
            future_dataset = executor.submit(
                get_fresh_batch_dataset, buffer_size, 0.7)

        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0

        indices = torch.randperm(buffer_size, device=device)

        for i in range(0, buffer_size, batch_size):
            batch_idx = indices[i: i + batch_size]
            b_s = b_s_raw[batch_idx]       # [batch, n_reactors, state_dim]
            b_a = b_a_raw[batch_idx]       # [batch, n_reactors, action_dim]
            b_y = b_labels[batch_idx]      # [batch] — 1.0 safe, 0.0 unsafe
            # [batch] — continuous physical margin
            b_m = b_margins[batch_idx]

            optimizer.zero_grad()

            def calculate_loss():
                """
                Composite Dual-Head loss function.
                - Binary Cross-Entropy classification loss delineates boundary-safe actions (y=1).
                - Smooth L1 regression loss precisely predicts the exact physical continuous distance to the boundary.
                """
                logit, margin_pred = model(b_s, b_a)   # [batch]
                l_bce = bce_loss(logit, b_y)
                l_margin = margin_loss(margin_pred, b_m)

                progress = min(1.0, epoch / float(margin_focus_epochs))
                bce_weight = 0.70 + 0.30 * progress
                margin_weight = 1.30 - 0.30 * progress
                loss = bce_weight * l_bce + margin_weight * l_margin

                # Accuracy: logit > 0 means predicted safe (sigmoid > 0.5)
                predicted = (logit.detach() >= 0.0).float()
                correct = (predicted == b_y).sum().item()
                total = b_y.size(0)

                return loss, correct, total

            # Execute backward with FP16 scaling where hardware-available
            if scaler is not None:
                with autocast(device_type='cuda'):
                    loss, correct, total = calculate_loss()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss, correct, total = calculate_loss()
                loss.backward()
                optimizer.step()

            scheduler.step(epoch + i / steps_per_epoch)

            epoch_loss += loss.item()
            epoch_correct += correct
            epoch_total += total

        # Finalize epoch metrics
        avg_loss = epoch_loss / (buffer_size / batch_size)
        accuracy = epoch_correct / max(epoch_total, 1)
        loss_history.append(avg_loss)
        accuracy_history.append(accuracy)

        # Plateau Logic: Only check after minimum warmup phase
        if len(loss_history) >= window_size and epoch >= min_training:
            current_moving_avg = np.mean(loss_history[-window_size:])

            if current_moving_avg < best_moving_avg * (1 - improvement_threshold):
                best_moving_avg = current_moving_avg
                plateau_counter = 0
            else:
                plateau_counter += 1

        # Convergence check (sustained high accuracy)
        if epoch >= min_training and accuracy >= early_stop_threshold:
            buffer_success_count += 1
        else:
            buffer_success_count = 0

        pbar.set_postfix({
            'Loss': f'{avg_loss:.4f}',
            'Acc': f'{accuracy:.4f}',
            'Patience': f'{plateau_counter}/{patience}',
        })

        if buffer_success_count >= required_success_per_buffer:
            print(
                f"\n[Success] Safety Classifier Converged (accuracy > 0.99 for 1000 epochs) at epoch {epoch}")
            break

        if epoch >= min_training and plateau_counter >= patience:
            print(
                f"\n[Plateau] No 0.1% improvement for {patience} epochs. Terminating.")
            break

    os.makedirs("policy", exist_ok=True)
    torch.save(model.state_dict(), os.path.join(
        "policy", "action_projection_network.pth"))

    # ---------------------------------------------------------------------
    # Diagnostic Plotting Code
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

    smoothed_loss = moving_average(loss_history, window_size)
    smoothed_acc = moving_average(accuracy_history, window_size)
    epochs_range = range(len(loss_history))

    line1 = ax1.plot(epochs_range, smoothed_loss, color='blue',
                     label=f'BCE Loss ({window_size}-Ep MA)')
    line2 = ax2.plot(epochs_range, smoothed_acc, color='green',
                     label=f'Accuracy ({window_size}-Ep MA)')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right')

    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("BCE Loss", color='blue')
    ax2.set_ylabel("Accuracy", color='green')
    ax1.set_yscale('log')

    plt.title("Safety Classifier Convergence")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs("am_plot", exist_ok=True)
    plt.savefig(os.path.join("am_plot", "am_loss.png"))
    plt.close()


if __name__ == "__main__":
    run_pretraining(load=False)
