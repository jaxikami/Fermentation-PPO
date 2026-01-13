import torch
import torch.nn as nn
from torch.distributions import Normal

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
        # STABILITY FIX: Lowering MAX_LOG_STD prevents the policy from 
        # becoming purely random (entropy collapse).
        self.LOG_STD_MAX = -0.5   # Max standard deviation = 1.0
        self.LOG_STD_MIN = -3.0  # Min standard deviation ~ 0.006

        # Shared Feature Extractor
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )
        
        # Mean head: Output mean of Gaussian distribution
        self.actor_mean = nn.Sequential(
            nn.Linear(256, action_dim), nn.Tanh()
        )
        
        # State-independent learnable parameter for exploration noise
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic Network: Estimates state value V(s)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def act(self, state):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        action = dist.sample()
        action_logprob = torch.sum(dist.log_prob(action), dim=-1)

        return action.detach(), action_logprob.detach()

    def evaluate(self, state, action):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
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
        self.valueLoss = nn.SmoothL1Loss() # Robust to outliers

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        return action.cpu().numpy().flatten(), action_logprob.cpu().numpy()

    def learn(self, memory):
        # 1. Calculate Monte Carlo returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal: 
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Convert to tensors
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(device)

        # --- ADVANTAGE NORMALIZATION FIX ---
        # We calculate the baseline values once to keep the Advantage steady 
        # during the update.
        with torch.no_grad():
            state_values_old = self.policy.critic(old_states).squeeze()
            advantages = rewards - state_values_old
            # Normalize to reduce variance in the gradient estimate
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 2. Optimization loop
        for _ in range(self.K_epochs):
            # Evaluate updated policy
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            
            # PPO Ratio calculation
            ratios = torch.exp(logprobs - old_logprobs.detach())
            
            # PPO Clipped Objective
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Combine losses
            # - Policy loss: clipped surrogate
            # - Value loss: Critic learns to predict future returns
            # - Entropy bonus: Encourages exploration
            loss = -torch.min(surr1, surr2) + \
                   0.5 * self.valueLoss(torch.squeeze(state_values), rewards) - \
                   self.entropy_coeff * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            
            # STABILITY FIX: Tighter gradient clipping
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5) 
            self.optimizer.step()

        # Update the old policy for the next batch
        self.policy_old.load_state_dict(self.policy.state_dict())