import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np

# Detect hardware acceleration (CUDA/GPU) or default to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPOMemory:
    """
    Buffer to store trajectories (experience) collected during an episode.
    These are cleared after every PPO update (learning step).
    """
    def __init__(self):
        self.states = []      # Observations from the environment
        self.actions = []     # Actions taken by the policy
        self.logprobs = []    # Log probability of those actions (required for the ratio)
        self.rewards = []     # Scaled rewards received from the environment
        self.is_terminals = [] # Flags indicating if the episode ended

    def clear(self):
        """Resets the memory buffer for the next collection phase."""
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class ActorCritic(nn.Module):
    """
    Combined Neural Network class containing both the Policy (Actor) 
    and the Value Function (Critic).
    """
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        
        # current_log_std_max allows external control over exploration noise.
        # A value of 0.0 results in a standard deviation of 1.0.
        self.current_log_std_max = 0.0  
        self.LOG_STD_MIN = -4.0  # Prevents noise from becoming zero (numerical stability)

        # Actor: Shared layers to extract features from the state
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        # Actor: Output layer for action means. Tanh scales output to [-1, 1].
        self.actor_mean = nn.Sequential(
            nn.Linear(128, action_dim), nn.Tanh()
        )
        
        # Actor: Learnable parameter for the standard deviation (exploration noise).
        # It is initialized to 0 (which means std=1.0 after exp()).
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic: Estimates the 'Value' (expected return) of a given state.
        # This is used to calculate the 'Advantage' during training.
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def set_std_ceiling(self, new_max):
        """Dynamically lowers the exploration ceiling as training progresses."""
        self.current_log_std_max = new_max

    def act(self, state):
        """
        Samples an action from the policy distribution for interaction with the env.
        """
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        # Calculate standard deviation while respecting the dynamic ceiling
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.current_log_std_max)
        action_std = torch.exp(action_log_std)

        # Create a Normal (Gaussian) distribution
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        
        # Calculate log probability for the PPO objective (summed across action dims)
        action_logprob = torch.sum(dist.log_prob(action), dim=-1)

        return action.detach(), action_logprob.detach()

    def evaluate(self, state, action):
        """
        Used during the learning phase to evaluate stored actions against the current policy.
        """
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.current_log_std_max)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        
        # Calculate log_probs of the actions that WERE taken
        action_logprobs = torch.sum(dist.log_prob(action), dim=-1)
        
        # Entropy encourages exploration by penalizing overly 'certain' distributions
        dist_entropy = torch.sum(dist.entropy(), dim=-1)
        
        # Critic's current estimate of the state values
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy

class PPO_Agent:
    """
    The PPO Agent manages the training loop, reward scaling, and optimization.
    """
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff):
        self.gamma = gamma               # Discount factor for future rewards
        self.eps_clip = eps_clip         # PPO clipping range (e.g., 0.1 or 0.2)
        self.K_epochs = K_epochs         # How many times to reuse the memory for updates
        self.entropy_coeff = entropy_coeff # Weight of the entropy bonus in the loss

        # Initialize primary policy and the 'old' policy used for the probability ratio
        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # SmoothL1Loss is more robust to outliers than MSE
        self.valueLoss = nn.SmoothL1Loss() 

        # Online tracking of rewards to stabilize training (Normalization)
        self.return_rms = RunningMeanStd(shape=())
        self.returns = 0

    def select_action(self, state):
        """Selects an action using the older (stable) policy."""
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        return action.cpu().numpy().flatten(), action_logprob.cpu().numpy()

    def learn(self, memory):
        """
        Main PPO optimization loop.
        Processes collected experience and updates the network weights.
        """
        # 1. Calculate and Normalize Returns (Monte Carlo estimate)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal: 
                discounted_reward = 0
            
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Convert list to PyTorch tensor
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(device)
        
        # Reward Scaling: Scale returns by their standard deviation 
        # to keep updates stable regardless of reward magnitude.
        self.return_rms.update(rewards_tensor.cpu().numpy())
        scaled_rewards = rewards_tensor / (np.sqrt(self.return_rms.var) + 1e-8)

        # Prepare tensors for optimization
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(device)

        # Calculate Advantages: A(s,a) = Return - Value(s)
        with torch.no_grad():
            state_values_old = self.policy.critic(old_states).squeeze()
            advantages = scaled_rewards - state_values_old
            # Standardizing advantages helps stabilize the gradients
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 2. Optimization loop for K epochs
        for _ in range(self.K_epochs):
            # Evaluate the stored actions using the CURRENT policy
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            
            # PPO Core: Calculate probability ratio r_t(theta)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            
            # PPO Surrogate Objective: Clipped vs Unclipped advantage
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Total Loss: Policy Loss + Value Loss - Entropy Bonus
            # We minimize negative loss to maximize reward
            loss = -torch.min(surr1, surr2) + \
                   0.5 * self.valueLoss(torch.squeeze(state_values), scaled_rewards) - \
                   self.entropy_coeff * dist_entropy

            # Perform Backpropagation
            self.optimizer.zero_grad()
            loss.mean().backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5) 
            self.optimizer.step()

        # Update the 'old' policy with the weights from the newly optimized policy
        self.policy_old.load_state_dict(self.policy.state_dict())

class RunningMeanStd:
    """
    Tracks the mean and variance of a data stream online.
    Used here to normalize rewards without having to store all historical data.
    """
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, 'float64')
        self.var = np.ones(shape, 'float64')
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count
        
