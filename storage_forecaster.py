import torch
import torch.nn as nn
import numpy as np

# ─── Hyperparameters ──────────────────────────────────────────────────────────
WINDOW_SIZE = 30        # Sliding window length (control steps of history)
HORIZON = 10           # Prediction horizon (50 hours @ 5 hr/step)
FEATURE_DIM = 40        # 12 per reactor × 3 + 4 global
ACTION_DIM_TOTAL = 12   # 4 action dims × 3 reactors
GRU_HIDDEN = 256        # GRU hidden state width
N_REACTORS = 3

# Base stage credits [stage 0..4]
_BASE_CREDITS = [10.0, 60.0, 120.0, 70.0, 2.0]

# Actual environment constants (from env_config.py)
_S_MIN = 5000.0
_S_MAX = 400000.0

# Intervention thresholds (normalized storage, i.e. S_mass / S_max)
# Hard constraint floor: S_min / S_max
# 0.0125 — actual normalized underflow boundary
S_MIN_NORM = _S_MIN / _S_MAX
# Trigger point: only begin intervention when predicted storage < S_min × 1.05
# This is a narrow 5% safety band just above the hard floor, NOT a broad 5% of S_max.
BUFFER_ZONE = (_S_MIN * 1.05) / _S_MAX  # 0.013125 — intervention trigger
S_NORM_INDEX = 36                 # Position of norm_S in the 40-dim feature vector

# ─── Model ────────────────────────────────────────────────────────────────────


class StorageForecaster(nn.Module):
    """
    Deterministic CNN-GRU for storage forecasting.
    Takes sliding window of states + rate of change + single proposed action.
    Uses 1D Convolutions over time prior to a 2-layer GRU.
    """

    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM_TOTAL, gru_hidden=GRU_HIDDEN):
        super(StorageForecaster, self).__init__()

        self.gru = nn.GRU(
            # Restored to feature_dim (zero expansion)
            input_size=feature_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.0                  # Removed dropout for exact deterministic ODE forecasting
        )
        self.ln = nn.LayerNorm(gru_hidden)

        # Head predicts Δs (the CHANGE from current storage) rather than
        # absolute future storage.  The skip connection adds current_s back,
        # making the identity mapping (Δs ≈ 0) trivial to learn at init.
        self.head = nn.Sequential(
            nn.Linear(gru_hidden + action_dim + feature_dim,
                      128),  # Skip connection from raw state
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1)  # Predicts Δs (residual from current storage)
        )

        # Initialise final layer near zero so the model starts close to the
        # identity mapping and avoids divergent predictions at the start.
        nn.init.constant_(self.head[-1].weight, 0.0)
        nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, feature_window, action_flat):
        """
        Args:
            feature_window (Tensor): Shape [Batch, Window, Feature_Dim]
            action_flat (Tensor): Shape [Batch, Action_Dim_Total]
        Returns:
            predicted_s (Tensor): Shape [Batch, 1], normalized prediction
        """
        # Skip connection: anchor the prediction to the CURRENT storage level.
        # norm_S sits at a known fixed position (S_NORM_INDEX) in the feature vector.
        current_s = feature_window[:, -1,
                                   S_NORM_INDEX:S_NORM_INDEX+1]   # [B, 1]

        # Explicitly compute the rate of change over the window
        feature_rate = feature_window[:, 1:, :] - feature_window[:, :-1, :]
        first_step_pad = torch.zeros_like(feature_rate[:, 0:1, :])
        feature_rate = torch.cat([first_step_pad, feature_rate], dim=1)

        # Momentum-infused inputs (Zero dimension expansion)
        # Evaluates the literal forward-projected state linearly
        x_comb = feature_window + feature_rate

        _, h_n = self.gru(x_comb)
        # h_n: [num_layers, B, hidden] — take the LAST layer's hidden state
        h_t = self.ln(h_n[-1])                   # [B, GRU_Hidden]

        # Skip connection: append raw current state alongside GRU features and action
        x = torch.cat([h_t, action_flat, feature_window[:, -1, :]], dim=-1)
        delta_s = self.head(x)                   # [B, 1]  predicted change

        predicted_s = current_s + delta_s        # skip: absolute prediction
        return predicted_s

# ─── Feature Extraction ────────────────────────────────────────────────────────


# Key chemical species indices in the normalized concentration vector (0–14).
# These 4 species are the dominant drivers of storage mass dynamics.
_IDX_CELL = 0       # Yeast cell mass — controls reaction rate
_IDX_GLUCOSE = 1    # Primary sugar — consumed during Stage 2
_IDX_XYLOSE = 2     # Secondary sugar — consumed during Stage 2
_IDX_ETHANOL = 5    # Product — determines harvest yield


def extract_features(state):
    """
    Extracts 43 features from the full environment state for the forecaster.

    Per reactor (×3 = 36 dims):
        norm_M          (1)   — reactor mass
        stage_onehot    (5)   — current processing stage
        credit_rem      (1)   — normalized time credit remaining
        key_conc        (4)   — Cell, Glucose, Xylose, Ethanol
        steps_to_harvest(1)   — analytical estimate

    Global (7 dims):
        norm_S          (1)   — central storage mass
        norm_LF_stock   (1)   — remaining LF feedstock
        norm_C5_stock   (1)   — remaining C5 feedstock
        total_reactor_M (1)   — sum of all reactor masses (normalized)
        steps_to_harvest×3(3) — per-reactor (already counted above, but kept
                                 for backward compat; actually folded into
                                 per-reactor block)

    Total: 12 per reactor × 3 + 7 global = 36 + 7 = 43

    Args:
        state: [..., n_reactors, 28] Tensor or ndarray
    Returns:
        features: [..., 43]
    """
    if isinstance(state, np.ndarray):
        state = torch.from_numpy(state).float()

    if state.dim() == 2:
        state = state.unsqueeze(0)

    parts = []
    base_c = torch.tensor(
        _BASE_CREDITS, dtype=torch.float32, device=state.device)

    for i in range(N_REACTORS):
        # Core per-reactor features
        parts.append(state[:, i, 15:16])    # norm_M          (1)
        parts.append(state[:, i, 16:21])    # stage_onehot    (5)
        parts.append(state[:, i, 21:22])    # credit_rem      (1)

        # Key chemical concentrations (already normalized in state)
        parts.append(state[:, i, _IDX_CELL:_IDX_CELL+1])       # Cell      (1)
        parts.append(state[:, i, _IDX_GLUCOSE:_IDX_GLUCOSE+1])  # Glucose   (1)
        parts.append(state[:, i, _IDX_XYLOSE:_IDX_XYLOSE+1])    # Xylose    (1)
        parts.append(state[:, i, _IDX_ETHANOL:_IDX_ETHANOL+1])  # Ethanol   (1)

        # Analytical steps-to-harvest
        stage_vec = state[:, i, 16:21]
        credit_norm = state[:, i, 21:22]
        cur_stage_idx = torch.argmax(stage_vec, dim=-1, keepdim=True)
        cur_base = base_c[cur_stage_idx]
        credits_rem = credit_norm * cur_base

        steps = credits_rem.clone()
        for s in range(2):
            not_yet = (cur_stage_idx <= s).float()
            steps = steps + not_yet * base_c[s + 1]
        already = (cur_stage_idx >= 3).float()
        steps = steps * (1.0 - already)
        parts.append((steps / 200.0).clamp(0.0, 1.0))  # sth       (1)

    # Global features
    parts.append(state[:, 0, 25:26])    # norm_S           (1)
    parts.append(state[:, 0, 26:27])    # norm_LF_stock    (1)
    parts.append(state[:, 0, 27:28])    # norm_C5_stock    (1)

    # Total reactor mass (sum of all 3 reactors, normalized)
    total_M = sum(state[:, i, 15:16] for i in range(N_REACTORS)) / N_REACTORS
    parts.append(total_M)               # total_M_norm     (1)

    return torch.cat(parts, dim=-1)

# ─── Severity Processing ───────────────────────────────────────────────────────


def compute_severity(predicted_norm_s):
    """
    Maps a predicted normalized storage to an intervention severity in [0, 1].

    Intervention only fires when predicted_norm_s < BUFFER_ZONE (S_min × 1.05 / S_max).
    Severity scales linearly from 0.0 at the trigger point (BUFFER_ZONE) to 1.0 at the
    hard floor (S_MIN_NORM = S_min / S_max).  Any prediction above BUFFER_ZONE returns
    0.0, meaning no override is applied.
    """
    if BUFFER_ZONE <= S_MIN_NORM:
        # Degenerate case — no valid intervention band, never intervene.
        return 0.0

    severity = (BUFFER_ZONE - predicted_norm_s) / (BUFFER_ZONE - S_MIN_NORM)

    if isinstance(severity, (int, float)):
        return float(max(0.0, min(1.0, severity)))
    return severity.clamp(0.0, 1.0)
