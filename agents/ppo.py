"""PPO machinery both agents share: rollout tensors, GAE and the policy sync."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.networks import device


class PPOBase:
    """The parts of a PPO update that do not depend on the network.

    Subclasses set gamma and build policy / policy_old.
    """

    @staticmethod
    def _rollout_tensors(memory, sent_actions=True):
        """The rollout's states, latents, log-probs (and sent actions) as device tensors.

        Args:
            memory: A reserved PPOMemory (agents/memory.py).
            sent_actions: Also return the actions sent to the plant.

        Returns:
            A tuple of states [T, B, D], latents [T, B, A], log-probs [T, B]
            (squeezed) and, with ``sent_actions``, the actions sent [T, B, A].
        """
        n = memory._ptr
        out = (torch.from_numpy(memory._states_buf[:n]).to(device),
               torch.from_numpy(memory._actions_buf[:n]).to(device),
               torch.from_numpy(memory._logprobs_buf[:n]).squeeze().to(device))
        if sent_actions:
            out += (torch.from_numpy(memory._safe_acts_buf[:n]).to(device),)
        return out

    def _gae(self, values, rewards_arr, is_terminals, lam):
        """Generalised Advantage Estimation over a rollout of B parallel reactors.

        Args:
            values: Value estimates [T, B] (NumPy).
            rewards_arr: Rewards [T, B] (NumPy, already normalised if the agent does).
            is_terminals: Terminal flag of every step [T].
            lam: GAE lambda.

        Returns:
            A tuple of the advantages, normalised to zero mean and unit std,
            and the return targets, both device tensors [T, B].
        """
        T, B = values.shape
        values_padded = np.vstack([values, np.zeros((1, B))])
        advantages = np.zeros_like(rewards_arr)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            mask_val = 1.0 - is_terminals[t]
            delta = (rewards_arr[t] + self.gamma * values_padded[t + 1] * mask_val
                     - values_padded[t])
            gae = delta + self.gamma * lam * mask_val * gae
            advantages[t] = gae
        returns = advantages + values
        b_advs = torch.tensor(advantages, dtype=torch.float32).to(device)
        b_returns = torch.tensor(returns, dtype=torch.float32).to(device)
        b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)
        return b_advs, b_returns

    def _sync_old_policy(self):
        """Copy the updated policy into the rollout policy."""
        self.policy_old.load_state_dict(self.policy.state_dict())
