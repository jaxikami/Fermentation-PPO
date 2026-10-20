"""The ablated Safe PPO agent and the study's environment."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch
import torch.nn as nn

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.checkpoint import load_checkpoint
from agents.networks import device
from agents.safe import PPO_Agent as SafePPO_Agent
from envs.config import get_main_reactor_config
from envs.safe import COST_CONSTRAINTS, FermentationEnv
from experiments.ablation.config import (
    EPS_CLIP, GAMMA, INITIAL_ENTROPY, K_EPOCHS, LR_ACTOR_INIT, LR_CRITIC_INIT, N_REACTORS
)
from safety.constants import KINETIC_PATH

class MemorylessGRU(nn.Module):
    """nn.GRU wrapper that starts every timestep from a zero hidden state.

    Wraps the policy's own GRU, so parameters, initial weights and optimizer
    groups are unchanged; the only difference from the full model is that no
    information flows between timesteps.  The incoming hidden state is returned
    as-is (it stays at zero), so callers that thread h through are unaffected.

    Attributes:
        gru: The wrapped nn.GRU (batch_first).
    """

    def __init__(self, gru):
        """Wrap an existing GRU.

        Args:
            gru: batch_first nn.GRU to strip of its memory.
        """
        super().__init__()
        self.gru = gru

    def forward(self, x, h):
        """Run each timestep of x as an independent length-1 sequence.

        Args:
            x: Input of shape [B, T, input_size].
            h: Hidden state from the caller; ignored and returned unchanged.

        Returns:
            A tuple of (output of shape [B, T, hidden_size], h).
        """
        B, T, D = x.shape
        h0 = torch.zeros(self.gru.num_layers, B * T, self.gru.hidden_size,
                         device=x.device)
        out, _ = self.gru(x.reshape(B * T, 1, D), h0)
        return out.reshape(B, T, -1), h


class SelfOnlyAttention(nn.Module):
    """CrossReactorAttention wrapper in which each reactor attends only to itself.

    Equivalent to masking every off-diagonal attention score to -inf: the
    softmax then puts weight 1 on the reactor itself, so the layer reduces to
    LayerNorm(x + out_proj(v_proj(x))) per reactor.  The value/output path,
    residual and LayerNorm are kept, so the variant has the same per-reactor
    capacity, parameters and initial weights as the full model and differs
    only in that no information flows between reactors.  q_proj and k_proj are
    left unused (they only shape the cross-reactor weights).

    Attributes:
        attn: The wrapped CrossReactorAttention.
        last_attn_weights: Identity attention [T, n_heads, B, B], kept for the
            interpretability tools that read it.
    """

    def __init__(self, attn):
        """Wrap an existing cross-reactor attention layer.

        Args:
            attn: CrossReactorAttention to strip of its cross-reactor mixing.
        """
        super().__init__()
        self.attn = attn
        self.last_attn_weights = None

    def forward(self, x):
        """Apply the per-reactor value/output path with residual and LayerNorm.

        Args:
            x: Input tensor of shape [B=n_reactors, T, feature_dim].

        Returns:
            A tuple of (output of shape [B, T, feature_dim], identity attention
            weights of shape [T, n_heads, B, B]).
        """
        B, T, _ = x.shape
        out = self.attn.norm(x + self.attn.out_proj(self.attn.v_proj(x)))
        eye = torch.eye(B, device=x.device).expand(T, self.attn.n_heads, B, B)
        self.last_attn_weights = eye
        return out, eye


class AblationAgent(SafePPO_Agent):
    """Safe PPO agent whose GRU memory, cross-reactor attention, stage mask and
    APN stages can be switched off.

    The Lagrangian is the environment's multipliers (toggled by make_env())
    plus the agent's own cost duals on the delayed constraints.
    """

    def __init__(self, state_dim, action_dim, cfg):
        """Build the Safe PPO agent with the ablated components removed.

        Args:
            state_dim: Observation width per reactor.
            action_dim: Action width per reactor.
            cfg: AblationConfig selecting the active components.

        Raises:
            FileNotFoundError: If the learned heads are enabled but their
                checkpoint is missing (the parent would fall back to the exact
                heads alone).
        """
        if cfg.kin and (cfg.proj or cfg.grad) and not os.path.exists(KINETIC_PATH):
            raise FileNotFoundError(f"{KINETIC_PATH} not found; run python -m safety.data and "
                                    "python -m safety.train first.")
        super().__init__(state_dim, action_dim, LR_ACTOR_INIT, LR_CRITIC_INIT,
                         GAMMA, K_EPOCHS, EPS_CLIP, INITIAL_ENTROPY,
                         latent_dim=action_dim, use_safeguard=True,
                         use_projection=cfg.proj, use_kinetic=cfg.kin,
                         use_adaptation=cfg.adapt, use_safety_grad=cfg.grad,
                         refine_apn=cfg.kin, use_cost_duals=cfg.lagrangian)
        if not cfg.gru:
            self.policy.gru = MemorylessGRU(self.policy.gru)
            self.policy_old.gru = MemorylessGRU(self.policy_old.gru)
        if not cfg.attn:
            self.policy.cross_reactor_attn = SelfOnlyAttention(self.policy.cross_reactor_attn)
            self.policy_old.cross_reactor_attn = SelfOnlyAttention(
                self.policy_old.cross_reactor_attn)
        if not cfg.mask:
            # Only the policy distribution is unmasked: the agent's own
            # use_safeguard stays True, so select_action() keeps overwriting
            # locked dimensions (the interlock) before the APN and the plant.
            self.policy.use_safeguard = False
            self.policy_old.use_safeguard = False


def make_env(use_lagrangian):
    """Create the main heterogeneous 3-reactor FermentationEnv.

    Args:
        use_lagrangian: If False, dual ascent is disabled; the multipliers start
            at 0 and stay there, leaving only the static constraint shaping.
            If True, the delayed constraints are left to the agent's cost
            duals (agent_priced).

    Returns:
        FermentationEnv instance.
    """
    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=N_REACTORS,
        Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'],
        max_flow_C5=cfg['max_flow_C5']
    )
    env.lagrange_updates_enabled = use_lagrangian
    env.agent_priced = COST_CONSTRAINTS if use_lagrangian else ()
    return env


def load_agent(cfg, run_dir):
    """Rebuild a trained variant from its saved policy.pth (and refined KineticNet).

    Args:
        cfg: AblationConfig of the variant.
        run_dir: Run directory holding policy.pth.

    Returns:
        AblationAgent with the trained policy in both policy and policy_old,
        and the KineticNet refined in training if the run saved it.
    """
    env = make_env(cfg.lagrangian)
    agent = AblationAgent(env.stateDim, env.actionDim, cfg)
    load_checkpoint(agent, run_dir / "policy.pth")
    return agent
