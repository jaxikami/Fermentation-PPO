import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
# Detect hardware acceleration (CUDA/GPU) or default to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPOMemory:
    def __init__(self):
        self.states = []      
        self.actions = []     
        self.logprobs = []    
        self.rewards = []     
        self.is_terminals = [] 

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # Initial exploration ceiling: 0.0 results in std of 1.0
        self.current_log_std_max = 0.0  
        self.LOG_STD_MIN = -4.0  # Min standard deviation ~ 0.018

        # Shared Feature Extractor - Reverted to 256 for performance
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        # Mean head
        self.actor_mean = nn.Sequential(
            nn.Linear(128, action_dim), nn.Tanh()
        )
        
        # Learnable exploration noise
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Separate Critic Network for value estimation - Reverted to 256
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def set_std_ceiling(self, new_max):
        """Allows main.py to lower exploration noise as the policy matures."""
        self.current_log_std_max = new_max

    def act(self, state):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        # Clamp learned noise between floor and dynamic ceiling
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.current_log_std_max)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        action = dist.sample()
        # Sum logprobs across all reactor action dimensions
        action_logprob = torch.sum(dist.log_prob(action), dim=-1)

        return action.detach(), action_logprob.detach()

    def evaluate(self, state, action):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.current_log_std_max)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        action_logprobs = torch.sum(dist.log_prob(action), dim=-1)
        dist_entropy = torch.sum(dist.entropy(), dim=-1)
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy

class PPO_Agent:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff):
        self.gamma = gamma               
        self.eps_clip = eps_clip         
        self.K_epochs = K_epochs         
        self.entropy_coeff = entropy_coeff 

        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.valueLoss = nn.SmoothL1Loss() 

        # --- REWARD NORMALIZATION PARAMETERS ---
        self.return_rms = RunningMeanStd(shape=())
        self.returns = 0
        # ----------------------------------------

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        return action.cpu().numpy().flatten(), action_logprob.cpu().numpy()

    def learn(self, memory):
        # 1. Calculate and Normalize Returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal: 
                discounted_reward = 0
            
            # Internal return tracking for normalization
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Convert to tensors
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(device)
        
        # --- APPLY REWARD SCALING ---
        # Update running stats and scale the returns
        self.return_rms.update(rewards_tensor.cpu().numpy())
        # Scale by standard deviation to keep values near [-1, 1] range
        scaled_rewards = rewards_tensor / (np.sqrt(self.return_rms.var) + 1e-8)
        # ----------------------------

        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(device)

        with torch.no_grad():
            state_values_old = self.policy.critic(old_states).squeeze()
            # Advantage uses scaled rewards for numerical stability
            advantages = scaled_rewards - state_values_old
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 2. Optimization loop
        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Total loss combines scaled policy and value signals
            loss = -torch.min(surr1, surr2) + \
                   0.5 * self.valueLoss(torch.squeeze(state_values), scaled_rewards) - \
                   self.entropy_coeff * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5) 
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

# Helper class for online tracking of reward statistics
class RunningMeanStd:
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