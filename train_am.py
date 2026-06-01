"""Pretraining loop for the safety boundary classifier.

This script trains the ActionProjectionNetwork as a binary classifier that
learns whether a given (state, action) pair would cause constraint violations
(reactor overflow/underflow, storage overflow) over the next control interval.

The trained classifier is used by the PPO agent during inference to:
    1. Detect whether a proposed action is unsafe (p_safe < threshold).
    2. Project unsafe actions toward the nearest safe action via gradient
       ascent on the learned safety probability surface.
"""

import concurrent.futures
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from torch.amp import autocast, GradScaler

# ─── Local ────────────────────────────────────────────────────────────────────
from am_data_gen import get_fresh_batch_dataset
from env_safe import FermentationEnv

# Suppress OpenMP library warnings when running deep learning models concurrently
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class ActionProjectionNetwork(nn.Module):
    """Safety proximity regressor for the multi-reactor fermentation system.

    Safety Proximity Regressor for the multi-reactor fermentation system.

    Given a (state, action) pair, outputs a continuous signed margin score:
      margin > 0  →  action is safe (positive distance to the nearest constraint boundary)
      margin < 0  →  action is unsafe (magnitude = how badly the constraint is violated)
      margin = 0  →  action sits exactly on the safety boundary

    The margin is the smooth-min signed distance to the nearest physical constraint
    (reactor overflow/underflow, storage overflow) normalised to the physical limit.
    This replaces binary BCE classification with direct regression on the safety
    manifold geometry, giving the gradient projection loop a monotonic, non-saturating
    gradient field to ascend.

    Architecture::

        Per-Reactor Encoder -> Global Fusion -> 1 Residual Block -> Linear margin head

    Attributes:
        n_reactors: Number of reactors in the system.
        action_dim: Action dimensionality per reactor.
        reactor_encoder: Per-reactor state-action feature extractor.
        global_fusion: Cross-reactor latent fusion network.
        res_block: Residual refinement block.
        margin_head: Linear head producing signed safety margin.
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=64):
        """Initialise the safety proximity regressor.

        Args:
            state_dim: Observation width per reactor.
            action_dim: Number of physical action dimensions per reactor.
            n_reactors: Number of reactors in the system.
            latent_dim: Width of shared fusion latent space.
        """
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Per-reactor feature extractor: state + action for a single reactor.
        reactor_latent = 64
        self.reactor_encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish()
        )

        global_dim = reactor_latent * n_reactors

        # Global fusion: projects cross-reactor encodings into the shared latent.
        self.global_fusion = nn.Sequential(
            nn.Linear(global_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish()
        )

        # Residual block: adds depth without disrupting gradient flow, helping
        # the network resolve the remaining ~0.5% of hard boundary-adjacent cases.
        self.res_block = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        self.res_act = nn.Mish()

        # Single margin head: outputs the signed continuous proximity score.
        # No sigmoid — the raw output IS the margin value in normalised constraint units.
        self.margin_head = nn.Linear(latent_dim, 1)

        # Initialise to zero margin (exactly on the boundary) so training
        # starts from a neutral, unbiased point.
        nn.init.zeros_(self.margin_head.weight)
        nn.init.zeros_(self.margin_head.bias)

    def forward(self, state_norm, action_norm):
        """Predict the signed safety margin for batched (state, action) pairs.

        Args:
            state_norm: Normalized state tensor [batch, n_reactors, state_dim].
            action_norm: Normalized action tensor [batch, n_reactors, action_dim].

        Returns:
            Margin tensor [batch], where positive means safe, negative means
            unsafe, and magnitude reflects distance to nearest constraint boundary.
        """
        batch_size = state_norm.size(0)

        x_in = torch.cat([state_norm, action_norm], dim=-1)  # [batch, n_reactors, state+action]
        x_reactor = self.reactor_encoder(x_in)               # [batch, n_reactors, reactor_latent]
        x_global  = x_reactor.reshape(batch_size, -1)        # [batch, n_reactors * reactor_latent]
        x_fused   = self.global_fusion(x_global)             # [batch, latent_dim]
        x_fused   = self.res_act(x_fused + self.res_block(x_fused))  # residual

        margin = self.margin_head(x_fused).squeeze(-1)       # [batch]
        return margin

    def classify(self, state_norm, action_norm):
        """Map predicted margin to safety score in [0, 1] for projection.

        Maps the raw margin through a shifted sigmoid so that:
          margin = 0  → score = 0.5  (on the boundary)
          margin > 0  → score > 0.5  (safe, heading toward 1.0)
          margin < 0  → score < 0.5  (unsafe, heading toward 0.0)

        The projection threshold of 0.95 (in agent_safe.py) therefore corresponds
        to a margin of ~log(0.95/0.05) ≈ +2.94 normalised units above the boundary,
        which is a conservative safety headroom.

        Args:
            state_norm: Normalized state tensor [batch, n_reactors, state_dim].
            action_norm: Normalized action tensor [batch, n_reactors, action_dim].

        Returns:
            Safety score tensor [batch] in [0, 1].
        """
        margin = self.forward(state_norm, action_norm)
        return torch.sigmoid(margin)


def run_pretraining(epochs=100000, batch_size=32768, buffer_size=1000000, refresh_interval=100, load=False):
    """Train the safety boundary classifier on simulation-generated labels.

    Trains the safety boundary classifier via Binary Cross-Entropy on
    mass-balance simulation labels.

    The training loop continuously generates fresh randomized datasets
    (biased toward boundary states) so the classifier generalizes across
    the full state-action space rather than memorizing a fixed dataset.

    Args:
        epochs: Maximum training epochs.
        batch_size: Minibatch size per optimization step.
        buffer_size: Number of generated samples per refresh buffer.
        refresh_interval: Epochs between dataset refreshes.
        load: If True, resume from saved checkpoint when available.

    Returns:
        None. Saves trained weights and diagnostic plots.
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

    # ── Loss function design ────────────────────────────────────────────────
    # Physical margins from am_data_gen are tiny (typical safe margin ≈ 0.04–0.15)
    # because they are normalised by M_MAX (220,000 kg) and S_MAX.
    # Training on raw margins gives SmoothL1 residuals of ~0.04², producing
    # near-zero gradients that stall learning and prevent the model output from
    # reaching the 0.95 inference threshold used in _project_to_safe.
    #
    # Two complementary components solve this:
    #
    #   BCE component: uses margin_pred directly as a logit.
    #     sign(b_m) → 1.0 (safe) / 0.0 (unsafe) target.
    #     Scale-invariant: gradient is always O(1) regardless of margin magnitude.
    #     Explicitly maximises gradient at margin=0, the decision boundary.
    #     Forces outputs into sigmoid-useful range so classify() works correctly.
    #
    #   Scaled regression component: SmoothL1(margin_pred, b_m * MARGIN_SCALE).
    #     Multiplying targets by MARGIN_SCALE maps typical safe margins (0.04–0.15)
    #     to (0.4–1.5), giving meaningful SmoothL1 residuals and calibrating the
    #     output magnitude so sigmoid(margin_pred) ≥ 0.95 for comfortable safe actions.
    #
    #   Boundary-emphasis weights: 1 / (|b_m| * MARGIN_SCALE + 0.5)
    #     Upweights samples near margin=0 where the decision is uncertain and the
    #     gradient signal is most informative. Deep safe/unsafe samples are already
    #     easy and get lower weight.
    MARGIN_SCALE = 10.0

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

    # Stopping thresholds: accuracy here = fraction of samples where the predicted
    # margin sign matches the ground-truth margin sign (safe vs unsafe agreement).
    early_stop_threshold = 0.993    # Target 99% sign-accuracy
    required_success_per_buffer = 3000  # For 3000 consecutive epochs
    buffer_success_count = 0

    # Anti-stall plateau tracking
    best_moving_avg = float('inf')
    plateau_counter = 0
    patience = 3000
    window_size = 200
    improvement_threshold = 1e-4
    min_training = 10000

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
    b_s_raw   = b_s_raw.to(device)
    b_a_raw   = b_a_raw.to(device)
    b_labels  = b_labels.to(device)
    b_margins = b_margins.to(device)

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
                b_s_raw   = b_s_raw.to(device)
                b_a_raw   = b_a_raw.to(device)
                b_labels  = b_labels.to(device)
                b_margins = b_margins.to(device)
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
                """Compute composite boundary-learning loss and sign accuracy.

                Composite boundary-learning loss with two components:

                1. BCE (boundary signal, primary, 60% weight):
                   Uses margin_pred as a logit against the hard safe/unsafe class.
                   Gradient is always O(1) — no stalling from tiny margin values.
                   Boundary-emphasis weights concentrate learning at margin=0.

                2. Scaled regression (magnitude calibration, secondary, 40% weight):
                   SmoothL1(margin_pred, b_m * MARGIN_SCALE).
                   Calibrates the output range so sigmoid(margin_pred) maps to
                   the 0.95 inference threshold correctly for comfortable safe actions.

                Sign-accuracy: fraction where predicted sign matches ground truth.

                Returns:
                    A tuple of:
                        - loss: Scalar tensor composite loss.
                        - correct: Number of sign-correct predictions in batch.
                        - total: Batch size.
                """
                margin_pred = model(b_s, b_a)   # [batch]

                # Hard class target from physical margin sign
                sign_target = (b_m >= 0.0).float()

                # Boundary-emphasis: upweight samples near margin=0 (most uncertain).
                # Normalise so the mean weight is 1, preserving effective batch size.
                boundary_weight = 1.0 / (b_m.abs() * MARGIN_SCALE + 0.5)
                boundary_weight = boundary_weight / (boundary_weight.mean() + 1e-8)

                # 1. BCE component: trains the safe/unsafe boundary
                l_bce = F.binary_cross_entropy_with_logits(
                    margin_pred, sign_target, weight=boundary_weight)

                # 2. Scaled regression: calibrates margin magnitude
                l_reg = F.smooth_l1_loss(margin_pred, b_m * MARGIN_SCALE)

                loss = 0.6 * l_bce + 0.4 * l_reg
                pred_safe  = (margin_pred.detach() >= 0.0)
                truth_safe = (b_m >= 0.0)
                correct = (pred_safe == truth_safe).sum().item()
                total = b_m.size(0)
 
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
                f"\n[Success] Safety Classifier reached accuracy threshold. Running full validation suite...")
            model.eval()
            from validate_am import run_validation
            all_passed = run_validation(model)
            
            # validate_am.py freezes the model for action projection. We must unfreeze it to continue training.
            for p in model.parameters():
                p.requires_grad_(True)
                
            if all_passed:
                print(f"\n[Success] All validation tests passed at epoch {epoch}! Terminating training.")
                break
            else:
                print(f"\n[Validation] Tests failed. Continuing training...")
                # Reset buffer success count so it trains a bit more before checking again
                buffer_success_count = 0
                
        # Also periodically run validation to catch successes even if accuracy threshold isn't fully met
        elif epoch > min_training and epoch % 500 == 0:
            print(f"\n[Validation] Periodic validation check at epoch {epoch}...")
            model.eval()
            from validate_am import run_validation
            all_passed = run_validation(model)
            
            # validate_am.py freezes the model for action projection. We must unfreeze it to continue training.
            for p in model.parameters():
                p.requires_grad_(True)
                
            if all_passed:
                print(f"\n[Success] All validation tests passed at epoch {epoch}! Terminating training.")
                break
            else:
                print(f"\n[Validation] Tests failed. Continuing training...")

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
        """Compute causal moving average with adaptive warm-up window.

        Args:
            values: Sequence of numeric values.
            window: Window length for smoothing.

        Returns:
            NumPy array of smoothed values with same length as input.
        """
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
