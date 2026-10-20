"""Recurrent actor-critic of the Safe PPO agent and the backend it runs on.

    ActorCritic           GRU actor-critic (DRPO) with per-reactor hidden states.
    CrossReactorAttention Self-attention over the reactors' GRU features.
    device                Torch device every agent component uses.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
from torch.distributions import Normal

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.safe import FermentationEnv

# ─── Recurrent Policy Hyperparameters ─────────────────────────────────────────

# Width of the GRU hidden state.  256 units balance temporal capacity against
# the parameter budget of a single-layer GRU shared by actor and critic heads.
GRU_HIDDEN_DIM = 256

# Number of stacked GRU layers.  2 layers allow the network to build a
# hierarchy of temporal abstractions: layer 1 tracks step-level fluctuations
# while layer 2 integrates these into multi-step trends such as "storage has
# been declining for 10 consecutive control steps" — critical for anticipating
# CV4 (storage drying) before the underflow hard limit is reached.
GRU_NUM_LAYERS = 2

# Sequence length for Truncated Backpropagation Through Time (TBPTT) during
# the PPO update.  Gradients flow through exactly SEQ_LEN GRU steps per chunk;
# shorter windows reduce memory usage; longer windows improve long-range credit
# assignment. 32 control steps = 160 simulated hours of fermentation history.
SEQ_LEN = 32

# Width of the cross-reactor attention's Q/K/V space.  Attention runs over only
# n_reactors (3) tokens, so the 3x3 score matrix needs far less capacity than
# the 256-d GRU features it reads; projecting down to 64 keeps the layer at
# ~66k parameters (vs ~263k at full width) and limits overfitting of a module
# whose output is just a few mixing weights per step.
ATTN_DIM = 64

# Number of cross-reactor attention heads.  4 heads of 16 dims let separate
# heads specialise on distinct coupling channels (shared feedstock draw,
# central-storage harvesting, stage synchronisation) while each head keeps
# enough dimensions for a meaningful dot-product similarity.
ATTN_HEADS = 4

# ─── Backend Configuration ────────────────────────────────────────────────────

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Actor-Critic Architecture ────────────────────────────────────────────────

class CrossReactorAttention(nn.Module):
    """Cross-reactor scaled dot-product self-attention.

    Each reactor attends to all reactors' GRU features at every timestep,
    enabling the policy to capture coordination dynamics — for example, reactor 1
    unloading in Stage 3 raises central storage, so reactor 2 may safely increase
    feed.  Because the GRU features summarise each reactor's history, a reactor
    sees where its siblings are heading, not just their instantaneous readings.
    Without this, each reactor is an independent batch element that cannot
    observe its siblings.

    Per-timestep data flow::

        [n_reactors, feature_dim] -> Q/K/V projections (feature_dim -> attn_dim)
        -> multi-head attention -> output projection (attn_dim -> feature_dim)
        -> residual add -> LayerNorm -> [n_reactors, feature_dim]

    Attention weights are stored in ``last_attn_weights`` for interpretability.

    Attributes:
        n_heads: Number of attention heads.
        n_reactors: Number of reactors (sequence length for attention).
        head_dim: Dimensionality per attention head.
        scale: Scaling factor for dot-product attention.
        last_attn_weights: Most recent attention weights [T, n_heads, B, B].
    """

    def __init__(self, feature_dim, n_heads=2, n_reactors=3, attn_dim=None):
        """Initialise the cross-reactor attention layer.

        Args:
            feature_dim: Input/output feature dimensionality.
            n_heads: Number of attention heads.
            n_reactors: Number of reactors in the system.
            attn_dim: Width of the Q/K/V space (must be divisible by n_heads).
                Defaults to feature_dim.

        Raises:
            AssertionError: If attn_dim is not divisible by n_heads.
        """
        super().__init__()
        attn_dim = feature_dim if attn_dim is None else attn_dim
        assert attn_dim % n_heads == 0, (
            f"attn_dim ({attn_dim}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.n_reactors = n_reactors
        self.attn_dim = attn_dim
        self.head_dim = attn_dim // n_heads
        self.scale = self.head_dim ** 0.5

        self.q_proj = nn.Linear(feature_dim, attn_dim)
        self.k_proj = nn.Linear(feature_dim, attn_dim)
        self.v_proj = nn.Linear(feature_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

        # Zero-init output projection so residual starts as identity — the model
        # begins with pre-attention behaviour and learns to deviate.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.last_attn_weights = None  # [T, n_heads, B, B] — set each forward

    def forward(self, x):
        """Enrich each reactor's features with cross-reactor context.

        Args:
            x: Input tensor of shape [B=n_reactors, T, feature_dim].

        Returns:
            A tuple of:
                - enriched: Tensor of shape [B, T, feature_dim] (cross-reactor aware).
                - attn_weights: Tensor of shape [T, n_heads, B, B] (detached, for
                  inspection).
        """
        B, T, _ = x.shape
        H, d, A = self.n_heads, self.head_dim, self.attn_dim

        # [B, T, D] -> [T, B, D]: treat timesteps as batch, reactors as sequence
        xt = x.transpose(0, 1)

        # Project and reshape: [T, B, D] -> [T, H, B, d]
        Q = self.q_proj(xt).view(T, B, H, d).transpose(1, 2)
        K = self.k_proj(xt).view(T, B, H, d).transpose(1, 2)
        V = self.v_proj(xt).view(T, B, H, d).transpose(1, 2)

        # Scaled dot-product attention across reactor dimension
        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1)
        self.last_attn_weights = attn.detach()

        # Combine heads: [T, H, B, d] -> [T, B, A]
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(T, B, A)

        # Residual + LayerNorm, then transpose back to [B, T, D]
        return self.norm(xt + self.out_proj(out)).transpose(0, 1), attn.detach()


class ActorCritic(nn.Module):
    """Recurrent Actor-Critic with cross-reactor attention (DRPO).

    Augments the standard GRU-based policy with a cross-reactor self-attention
    layer over the per-reactor GRU outputs, so each reactor sees its siblings'
    history-aware features before the actor and critic heads.  This captures
    inter-reactor coordination dynamics that are invisible when reactors are
    processed as independent batch elements.

    Architecture::

        embed_gru           Linear(state_dim -> 256) -> LayerNorm -> ELU   [GRU path]
        embed_skip          Linear(state_dim -> 128) -> LayerNorm -> ELU   [skip path]
        gru                 GRU(256 -> 256, 2 layers, batch_first=True)
        gru_ln              LayerNorm(256)
        cross_reactor_attn  CrossReactorAttention(256, n_heads=4, attn_dim=64)
                            Scaled dot-product across reactor dim -> residual + LN
        actor_latent_mean   MLP: 384 -> 128 -> latent_dim
        log_std             nn.Parameter(latent_dim)
        critic              MLP: 384 -> 128 -> 1
        cost_critic         MLP: 384 -> 128 -> n_costs  (only when n_costs > 0)

    The cost critic predicts each delayed constraint's discounted future cost.
    It reads the same GRU features as the actor, so its loss trains the
    recurrent memory to carry what foretells a delayed violation.

    Cross-reactor information flows solely through the attention layer;
    the GRU maintains independent per-reactor hidden states, and sibling
    context is recomputed from those states at every step.

    Interpretability:
        ``self.cross_reactor_attn.last_attn_weights``  [T, n_heads, B, B]
        attn[t, h, i, j] = how much reactor i attends to reactor j at step t.

    Attributes:
        current_log_std_max: Upper bound for log_std clamping (annealed externally).
        LOG_STD_MIN: Lower bound for log_std clamping.
        latent_dim: Width of the actor's Gaussian latent intent space.
        use_safeguard: Whether to apply SERL stage mask in act/evaluate.
        env_state_dim: Raw environment state width (for mask extraction).
        gru_hidden: GRU hidden state width.
        n_costs: Outputs of the cost critic (0: none).
    """

    def __init__(self, state_dim, action_dim, latent_dim,
                 use_safeguard=True, env_state_dim=30, n_reactors=3, n_costs=0):
        """Initialise the recurrent actor-critic network.

        Args:
            state_dim: Observation dimensionality per reactor.
            action_dim: Number of physical action dimensions per reactor.
            latent_dim: Width of the actor's Gaussian latent intent space.
            use_safeguard: If True, applies SERL stage mask to mean/std.
            env_state_dim: Raw environment state width for mask extraction.
            n_reactors: Number of reactors in the system.
            n_costs: Delayed constraints the cost critic values (0: no cost
                critic).
        """
        super().__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard
        self.env_state_dim = env_state_dim
        self.gru_hidden = GRU_HIDDEN_DIM
        self.n_costs = n_costs

        # ── Per-step input encoders ────────────────────────────────────────────
        self.embed_gru = nn.Sequential(
            nn.Linear(state_dim, 256), nn.LayerNorm(256), nn.ELU())
        self.embed_skip = nn.Sequential(
            nn.Linear(state_dim, 128), nn.LayerNorm(128), nn.ELU())

        # ── Shared temporal memory ─────────────────────────────────────────────
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=GRU_HIDDEN_DIM,
            num_layers=GRU_NUM_LAYERS,
            batch_first=True
        )
        self.gru_ln = nn.LayerNorm(GRU_HIDDEN_DIM)

        # Orthogonal init on recurrent weights for stable gradient flow.
        for name, param in self.gru.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

        # ── Cross-reactor attention over GRU features ──────────────────────────
        self.cross_reactor_attn = CrossReactorAttention(
            feature_dim=GRU_HIDDEN_DIM, n_heads=ATTN_HEADS,
            n_reactors=n_reactors, attn_dim=ATTN_DIM)

        # ── Actor and critic heads ─────────────────────────────────────────────
        head_in = GRU_HIDDEN_DIM + 128  # 384
        head_hidden = 128
        self.actor_latent_mean = nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.LayerNorm(head_hidden), nn.ELU(),
            nn.Linear(head_hidden, latent_dim))
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        self.critic = nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.LayerNorm(head_hidden), nn.ELU(),
            nn.Linear(head_hidden, 1))
        self.cost_critic = (nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.LayerNorm(head_hidden), nn.ELU(),
            nn.Linear(head_hidden, n_costs)) if n_costs > 0 else None)

    def _encode_sequence(self, state_seq, h_init, done_seq=None):
        """Encode an observation sequence through GRU, attention, and skip paths.

        Args:
            state_seq: Observation tensor of shape [B, T, state_dim] (B = n_reactors).
            h_init: Initial hidden state of shape [num_layers, B, gru_hidden].
            done_seq: Optional float tensor of shape [T] with 1.0 at episode
                boundaries. When provided, the GRU hidden state is reset to
                zeros at each boundary.

        Returns:
            A tuple of:
                - feat: Concatenated features of shape [B, T, gru_hidden + 128].
                - h: Final GRU hidden state of shape [num_layers, B, gru_hidden].
        """
        B, T, _ = state_seq.shape

        # 1. Per-step embedding of raw state (GRU and skip paths)
        flat     = state_seq.reshape(B * T, -1)
        emb      = self.embed_gru(flat).reshape(B, T, -1)   # [B, T, 256]
        emb_skip = self.embed_skip(flat).reshape(B, T, -1)  # [B, T, 128]

        if done_seq is not None and T > 1:
            # Segment-based processing: find episode boundaries and run the GRU
            # on each contiguous segment in a single call rather than T individual
            # single-step calls.  With typical rollout sizes the number of
            # boundaries is O(1-3), so this reduces T GRU kernel launches to ~2.
            h = h_init
            outs = []
            # Indices where done_seq[b]==1 -> h must be zeroed before step b+1.
            boundary_steps = (
                (done_seq > 0.5).nonzero(as_tuple=True)[0] + 1
            ).tolist()
            # Filter out out-of-range values (done at last step has no next step).
            boundary_steps = [b for b in boundary_steps if b < T]
            boundary_steps.append(T)   # sentinel: always process to end
            seg_start = 0
            for seg_end in boundary_steps:
                seg_emb = emb[:, seg_start:seg_end, :]     # [B, seg_len, H]
                out_seg, h = self.gru(seg_emb, h)
                outs.append(out_seg)
                seg_start = seg_end
                if seg_start < T:
                    h = torch.zeros_like(h)   # reset at episode boundary
            gru_out = torch.cat(outs, dim=1)  # [B, T, gru_hidden]
        else:
            # Fast path when no episode boundaries need explicit handling.
            gru_out, h = self.gru(emb, h_init)

        feat = self.gru_ln(gru_out)

        # 2. Cross-reactor attention on per-reactor GRU features
        feat, _ = self.cross_reactor_attn(feat)  # [B, T, gru_hidden]

        # Concatenate skip embedding to GRU output
        feat_with_skip = torch.cat([feat, emb_skip], dim=-1)
        return feat_with_skip, h

    def act(self, state, h=None):
        """Sample a latent intent for the current control step and advance h.

        Args:
            state: Current observation tensor of shape [B, state_dim]
                (B = n_reactors).
            h: Recurrent hidden state of shape [num_layers, B, gru_hidden] or
                None. Initialised to zeros when None (new episode starts).

        Returns:
            A tuple of:
                - z: Sampled raw latent intent of shape [B, latent_dim] (un-squashed).
                - log_prob: Log-probability log pi(z | s, h) of shape [B].
                - h_new: Updated hidden state of shape [num_layers, B, gru_hidden].
        """
        B = state.size(0)
        if h is None:
            h = torch.zeros(GRU_NUM_LAYERS, B, self.gru_hidden, device=state.device)

        # Single-step fast path (no done_seq: episode restarts manage h externally).
        feat, h_new = self._encode_sequence(state.unsqueeze(1), h)
        feat = feat.squeeze(1)   # [B, gru_hidden]

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            mask = FermentationEnv.get_action_mask(
                state[..., :self.env_state_dim])
            default_intent = torch.zeros_like(mean)
            default_intent[..., 0] = -0.34657359
            default_intent[..., 1:] = -10.0
            masked_mean = mean * mask + default_intent * (1 - mask)
            masked_std = std * mask + 1e-8 * (1 - mask)
        else:
            mask = torch.ones_like(mean)
            masked_mean = mean
            masked_std = std

        dist = Normal(masked_mean, masked_std)
        z = dist.sample()
        log_prob = (dist.log_prob(z) * mask).sum(dim=-1)   # [B]

        return z.detach(), log_prob.detach(), h_new.detach()

    def evaluate(self, state_seq, z_seq, h_init, done_seq):
        """Evaluate a rollout chunk under the current (updated) policy.

        Gradients flow back through the GRU for the full SEQ_LEN-step window (TBPTT).

        Args:
            state_seq: Batch-first observation chunk of shape [B, T, state_dim].
            z_seq: Stored raw latent intents of shape [B, T, latent_dim].
            h_init: Chunk initial hidden state of shape [num_layers, B, gru_hidden].
            done_seq: Float tensor of shape [T] with 1.0 at episode boundaries.

        Returns:
            A tuple of:
                - log_probs: Log-probabilities of shape [B, T].
                - state_values: Value estimates of shape [B, T, 1].
                - dist_entropy: Entropy of shape [B, T].
                - mean: The (stage-masked) actor mean of shape [B, T, latent_dim],
                  differentiable, for the safety gradient.
                - cost_values: Cost critic estimates of shape [B, T, n_costs],
                  or None without a cost critic.
        """
        feat, _ = self._encode_sequence(state_seq, h_init, done_seq)

        mean = self.actor_latent_mean(feat)   # [B, T, latent_dim]
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            B, T, _ = state_seq.shape
            raw = state_seq[..., :self.env_state_dim].reshape(
                B * T, self.env_state_dim)
            mask = FermentationEnv.get_action_mask(raw).reshape(B, T, -1)
            default_intent = torch.zeros_like(mean)
            default_intent[..., 0] = -0.34657359
            default_intent[..., 1:] = -10.0
            masked_mean = mean * mask + default_intent * (1 - mask)
            masked_std = std * mask + 1e-8 * (1 - mask)
        else:
            mask = torch.ones_like(mean)
            masked_mean = mean
            masked_std = std

        dist = Normal(masked_mean, masked_std)
        log_probs = (dist.log_prob(z_seq) * mask).sum(dim=-1)   # [B, T]
        dist_entropy = (dist.entropy() * mask).sum(dim=-1)   # [B, T]
        state_values = self.critic(feat)                            # [B, T, 1]
        cost_values = self.cost_critic(feat) if self.cost_critic is not None else None

        return log_probs, state_values, dist_entropy, masked_mean, cost_values
