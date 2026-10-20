"""Rollout storage and reward normalisation for the recurrent PPO update."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np


# ─── Utility Classes ──────────────────────────────────────────────────────────


class RunningMeanStd:
    """Online reward-variance tracker using Welford's algorithm.

    Keeps a running mean and variance over all reward samples seen so far.
    Call ``update(x)`` each rollout, then ``normalize(x)`` to whiten rewards
    before GAE computation.  Whitened rewards reduce penalty-spike variance
    without destroying the reward signal direction.

    Attributes:
        mean: Running mean of observed samples.
        var: Running variance of observed samples.
        count: Total effective sample count (includes epsilon offset).
    """

    def __init__(self, epsilon=1e-4):
        """Initialise running statistics.

        Args:
            epsilon: Small constant added to initial count for numerical stability.
        """
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x):
        """Incorporate a new batch of reward samples into the running statistics.

        Uses Welford's online algorithm for numerically stable one-pass
        mean and variance estimation.

        Args:
            x: Reward array of any shape. Flattened internally before update.
        """
        x_flat = x.flatten().astype(np.float64)
        n = len(x_flat)
        batch_mean = x_flat.mean()
        batch_var = x_flat.var()
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean += delta * n / total
        m2 = self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x, clip=10.0):
        """Return a whitened copy of x using the running mean and variance.

        Output is clipped to [-clip, clip] to guard against outlier rewards
        from Lagrangian penalty spikes early in training.

        Args:
            x: Array to normalise. Must be broadcastable with self.mean.
            clip: Symmetric clipping bound applied after whitening.

        Returns:
            Normalised array of the same shape as x.
        """
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -clip, clip)


class PPOMemory:
    """Rollout buffer that accumulates one trajectory segment for the PPO update.

    When reserve() is called with known capacity and shapes, the four main
    tensors (states, actions, safe_actions, logprobs) are backed by contiguous
    pre-allocated NumPy arrays and filled via direct index assignment.  This
    eliminates per-step Python list growth and the expensive np.array(list)
    reconstruction at learn() time.

    rewards, costs and is_terminals are kept as plain lists because their
    shapes vary (per-reactor reward vectors, per-reactor cost rows, scalar
    bools) and they are processed differently in GAE computation.

    Call clear() after learn() consumes the buffer.

    Attributes:
        states: List or pre-allocated buffer of observation arrays.
        actions: List or pre-allocated buffer of latent 'z' from the actor (pre-tanh).
        safe_actions: List or pre-allocated buffer of projected safe actions sent to env.
        logprobs: List or pre-allocated buffer of log-probabilities.
        rewards: List of per-step reward arrays.
        costs: List of per-step delayed-constraint cost arrays
            [n_reactors, n_costs] (empty when the environment reports none).
        is_terminals: List of terminal flags per step.
    """

    def __init__(self):
        """Initialise empty rollout buffer."""
        self.states = []
        self.actions = []       # Latent 'z' from the actor (pre-tanh)
        self.safe_actions = []  # Projected safe action actually sent to env
        self.logprobs = []
        self.rewards = []
        self.costs = []
        self.is_terminals = []
        self._preallocated = False
        self._ptr = 0

    def reserve(self, capacity, n_reactors, state_dim, action_dim):
        """Switch to preallocated array-backed storage.

        Must be called once before the first rollout starts.  Subsequent
        clear() calls reset the pointer without re-allocating.

        Args:
            capacity: Maximum number of steps before learn() is called.
            n_reactors: Number of reactors (batch dimension B).
            state_dim: Observation width per reactor.
            action_dim: Action width per reactor.
        """
        self._cap = capacity
        self._n_reactors = n_reactors
        self._states_buf    = np.empty((capacity, n_reactors, state_dim),  dtype=np.float32)
        self._actions_buf   = np.empty((capacity, n_reactors, action_dim), dtype=np.float32)
        self._safe_acts_buf = np.empty((capacity, n_reactors, action_dim), dtype=np.float32)
        self._logprobs_buf  = np.empty((capacity, n_reactors),             dtype=np.float32)
        self._preallocated = True
        self._ptr = 0

    def append(self, state, action, logprob, safe_action, reward, is_terminal, cost=None):
        """Append one step; uses array indexing when preallocated.

        Args:
            state: Observation array for this step.
            action: Raw latent intent from the actor.
            logprob: Log-probability of the action under the old policy.
            safe_action: APN-projected safe action sent to the environment.
            reward: Reward array for this step.
            is_terminal: Whether this step terminates the episode.
            cost: Delayed-constraint costs of this step (info["cost"]), or
                None when the environment reports none.
        """
        if self._preallocated:
            self._states_buf[self._ptr]    = state
            self._actions_buf[self._ptr]   = action
            self._logprobs_buf[self._ptr]  = logprob
            self._safe_acts_buf[self._ptr] = safe_action
            self._ptr += 1
        else:
            self.states.append(state)
            self.actions.append(action)
            self.logprobs.append(logprob)
            self.safe_actions.append(safe_action)
        self.rewards.append(reward)
        if cost is not None:
            self.costs.append(cost)
        self.is_terminals.append(is_terminal)

    def clear(self):
        """Reset the buffer; pointer-reset only when preallocated."""
        if self._preallocated:
            self._ptr = 0
        else:
            del self.states[:]
            del self.actions[:]
            del self.safe_actions[:]
            del self.logprobs[:]
        del self.rewards[:]
        del self.costs[:]
        del self.is_terminals[:]
