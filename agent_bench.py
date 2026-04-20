import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os

# ── Recurrent policy hyperparameters ─────────────────────────────────────────
# Must match agent_safe.py so checkpoints share the same GRU geometry.
GRU_HIDDEN_DIM = 256
SEQ_LEN = 32

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPOMemory:
    def __init__(self):
        self.states = []
        self.actions = []       # Latent 'z' from the actor (pre-tanh)
        self.safe_actions = []  # Tanh-squashed action actually sent to env
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.safe_actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    """
    Recurrent Actor-Critic for the benchmark (standard) PPO agent.

    Identical GRU architecture to the safe agent but with all SE-RL stage
    masking and safety projection logic removed.  The actor outputs a raw
    Gaussian intent which is tanh-squashed to [-1, 1] and sent directly to
    the environment with no further filtering.

    Architecture
    ────────────
      embed             Linear(state_dim → 256) → LayerNorm → ELU
      gru               GRU(256 → GRU_HIDDEN_DIM, batch_first=True)
      gru_ln            LayerNorm(GRU_HIDDEN_DIM)
      actor_latent_mean Linear(GRU_HIDDEN_DIM + 256 → latent_dim)
      log_std           nn.Parameter
      critic            Linear(GRU_HIDDEN_DIM + 256 → 1)
    """

    def __init__(self, state_dim, action_dim, latent_dim):
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim
        self.gru_hidden = GRU_HIDDEN_DIM

        self.embed = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ELU()
        )

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=GRU_HIDDEN_DIM,
            num_layers=1,
            batch_first=True
        )
        self.gru_ln = nn.LayerNorm(GRU_HIDDEN_DIM)

        self.actor_latent_mean = nn.Linear(GRU_HIDDEN_DIM + 256, latent_dim)
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        self.critic = nn.Linear(GRU_HIDDEN_DIM + 256, 1)

    def _encode_sequence(self, state_seq, h_init, done_seq=None):
        """
        Embeds a batch-first observation sequence and passes it through the GRU.

        Args:
            state_seq (Tensor): [B, T, state_dim]
            h_init    (Tensor): [1, B, gru_hidden]
            done_seq  (Tensor): [T] float, optional — 1.0 at episode boundaries.
        Returns:
            feat (Tensor): [B, T, gru_hidden + 256] — GRU output + skip connection.
            h    (Tensor): [1, B, gru_hidden]
        """
        B, T, _ = state_seq.shape
        emb = self.embed(state_seq.reshape(B * T, -1)).reshape(B, T, -1)

        if done_seq is not None and T > 1:
            h = h_init
            outs = []
            for t in range(T):
                if t > 0:
                    reset_mask = (1.0 - done_seq[t - 1]).view(1, 1, 1)
                    h = h * reset_mask
                out, h = self.gru(emb[:, t:t + 1, :], h)
                outs.append(out)
            gru_out = torch.cat(outs, dim=1)
        else:
            gru_out, h = self.gru(emb, h_init)

        feat = self.gru_ln(gru_out)
        feat_with_skip = torch.cat([feat, emb], dim=-1)
        return feat_with_skip, h

    def act(self, state, h=None):
        """
        Samples a latent intent for the current control step.

        Args:
            state (Tensor): [B, state_dim]
            h     (Tensor): [1, B, gru_hidden] or None
        Returns:
            z      (Tensor): [B, latent_dim] — raw latent intent (pre-tanh).
            log_p  (Tensor): [B]
            h_new  (Tensor): [1, B, gru_hidden]
        """
        B = state.size(0)
        if h is None:
            h = torch.zeros(1, B, self.gru_hidden, device=state.device)

        feat, h_new = self._encode_sequence(state.unsqueeze(1), h)
        feat = feat.squeeze(1)

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        dist = Normal(mean, std)
        z = dist.sample()
        log_prob = dist.log_prob(z).sum(dim=-1)

        return z.detach(), log_prob.detach(), h_new.detach()

    def evaluate(self, state_seq, z_seq, h_init, done_seq):
        """
        Evaluates a rollout chunk under the current policy (TBPTT).

        Args:
            state_seq (Tensor): [B, T, state_dim]
            z_seq     (Tensor): [B, T, latent_dim]
            h_init    (Tensor): [1, B, gru_hidden]
            done_seq  (Tensor): [T]
        Returns:
            log_probs    (Tensor): [B, T]
            state_values (Tensor): [B, T, 1]
            dist_entropy (Tensor): [B, T]
        """
        feat, _ = self._encode_sequence(state_seq, h_init, done_seq)

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        dist = Normal(mean, std)
        log_probs = dist.log_prob(z_seq).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(feat)

        return log_probs, state_values, dist_entropy


class PPO_Agent:
    """
    Standard Proximal Policy Optimization agent with recurrent (GRU) policy.

    No safety projection, no ActionProjectionNetwork, no SE-RL stage masking.
    Used as the benchmark baseline to compare against the safe PPO agent.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma,
                 K_epochs, eps_clip, entropy_coeff, latent_dim=12):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        self.policy = ActorCritic(state_dim, action_dim, latent_dim).to(device)

        self.optimizer = torch.optim.Adam([
            {'params': (list(self.policy.embed.parameters()) +
                        list(self.policy.gru.parameters()) +
                        list(self.policy.gru_ln.parameters())), 'lr': lr_actor},
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            # Critic at index 3 — matches main.py param_groups[3] LR floor logic.
            {'params': self.policy.critic.parameters(), 'lr': lr_critic,
             'weight_decay': 1e-5}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim, latent_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.valueLoss = nn.SmoothL1Loss()

        self.h = None
        self._h_buffer = []

    def reset(self):
        """Clears per-episode recurrent state. Call after env.reset()."""
        self.h = None

    def select_action(self, state):
        """
        Samples an action from the policy and returns it.

        Returns:
            action    (np.ndarray): [n_reactors, action_dim] — tanh-squashed action.
            latent_z  (np.ndarray): [n_reactors, latent_dim] — raw pre-tanh intent.
            log_prob  (np.ndarray): [n_reactors] — log π(z | s, h).
            state_np  (np.ndarray): [n_reactors, state_dim] — observed state.
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)

            _n_react = state_t.size(0)
            h_snap = (self.h.cpu().numpy() if self.h is not None
                      else np.zeros((1, _n_react, GRU_HIDDEN_DIM), dtype=np.float32))
            self._h_buffer.append(h_snap)

            z, log_prob, h_new = self.policy_old.act(state_t, self.h)
            self.h = h_new

            action = torch.tanh(z)

        return (action.cpu().numpy(),
                z.cpu().numpy(),
                log_prob.cpu().numpy(),
                state_t.cpu().numpy())

    def learn(self, memory, batch_size=None, lam=0.95):
        """
        Recurrent PPO update (TBPTT) identical to agent_safe, without the
        mapping penalty term (no safe-action projection to align against).
        """
        old_states = torch.tensor(
            np.array(memory.states),   dtype=torch.float32).to(device)
        old_latents = torch.tensor(
            np.array(memory.actions),  dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)
        rewards = memory.rewards
        is_terminals = memory.is_terminals

        T = old_states.shape[0]
        B = old_states.shape[1]

        done_t = torch.tensor(np.array(is_terminals),
                              dtype=torch.float32).to(device)

        # ── GAE with recurrent value estimates ──────────────────────────────
        with torch.no_grad():
            seq = old_states.permute(1, 0, 2)
            h_v = torch.zeros(1, B, GRU_HIDDEN_DIM, device=device)
            feat_v, _ = self.policy._encode_sequence(seq, h_v, done_seq=done_t)
            values_t = self.policy.critic(feat_v).squeeze(-1)
            values = values_t.permute(1, 0).cpu().numpy()

            values_padded = np.vstack([values, np.zeros((1, B))])
            rewards_arr = np.array(rewards, dtype=np.float32)
            advantages = np.zeros_like(rewards_arr)
            gae = np.zeros(B, dtype=np.float32)

            for t in reversed(range(T)):
                mask_val = 1.0 - is_terminals[t]
                delta = (rewards_arr[t]
                         + self.gamma * values_padded[t + 1] * mask_val
                         - values_padded[t])
                gae = delta + self.gamma * lam * mask_val * gae
                advantages[t] = gae

            returns = advantages + values
            b_advs = torch.tensor(advantages, dtype=torch.float32).to(device)
            b_returns = torch.tensor(returns,  dtype=torch.float32).to(device)
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # ── Build TBPTT chunks ───────────────────────────────────────────────
        h_stored = self._h_buffer[:T]
        n_chunks = T // SEQ_LEN
        if n_chunks == 0:
            n_chunks, effective_seq = 1, T
        else:
            effective_seq = SEQ_LEN

        chunks = []
        for ci in range(n_chunks):
            s = ci * effective_seq
            e = s + effective_seq

            c_states  = old_states[s:e].permute(1, 0, 2)
            c_latents = old_latents[s:e].permute(1, 0, 2)
            c_dones   = done_t[s:e]
            c_advs    = b_advs[s:e].permute(1, 0)
            c_rets    = b_returns[s:e].permute(1, 0)
            c_old_lp  = (old_logprobs[s:e].permute(1, 0)
                         if old_logprobs.dim() == 2
                         else old_logprobs[s:e].unsqueeze(0).expand(B, -1))

            if s < len(h_stored):
                h_init = torch.tensor(h_stored[s], dtype=torch.float32,
                                      device=device)
            else:
                h_init = torch.zeros(1, B, GRU_HIDDEN_DIM, device=device)

            chunks.append((c_states, c_latents, c_dones, c_advs,
                           c_rets, c_old_lp, h_init))

        # ── TBPTT-PPO gradient updates ───────────────────────────────────────
        chunk_indices = np.arange(len(chunks))
        for _ in range(self.K_epochs):
            np.random.shuffle(chunk_indices)
            for ci in chunk_indices:
                c_states, c_latents, c_dones, c_advs, c_rets, c_old_lp, h_init = chunks[ci]

                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    c_states, c_latents, h_init.detach(), c_dones)

                ratios = torch.exp(logprobs - c_old_lp.detach())
                surr1 = ratios * c_advs
                surr2 = torch.clamp(ratios,
                                    1 - self.eps_clip,
                                    1 + self.eps_clip) * c_advs

                loss = (
                    -torch.min(surr1, surr2).mean()
                    + 0.5 * self.valueLoss(state_values.squeeze(-1), c_rets)
                    - self.entropy_coeff * dist_entropy.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self._h_buffer = []
        self.h = None
