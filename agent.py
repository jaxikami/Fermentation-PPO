import torch
import torch.nn as nn
from torch.distributions import Normal

# Setup Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPOMemory:
    """
    Stores transitions for PPO training batches.
    """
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
    """
    Actor-Critic network architecture for continuous action spaces.
    """
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20

        # Shared/Actor Base
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )
        
        # Mean of the action distribution
        self.actor_mean = nn.Sequential(
            nn.Linear(256, action_dim), nn.Tanh()
        )
        
        # Log standard deviation (learnable parameter)
        self.actor_log_std = nn.Linear(256, action_dim)

        # Critic network (Value function)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def act(self, state):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = self.actor_log_std(base_output)
        action_log_std = torch.clamp(action_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        action = dist.sample()
        action_logprob = torch.sum(dist.log_prob(action), dim=-1)

        return action.detach(), action_logprob.detach()

    def evaluate(self, state, action):
        base_output = self.actor_base(state)
        action_mean = self.actor_mean(base_output)
        
        action_log_std = self.actor_log_std(base_output)
        action_log_std = torch.clamp(action_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        action_std = torch.exp(action_log_std)

        dist = Normal(action_mean, action_std)
        action_logprobs = torch.sum(dist.log_prob(action), dim=-1)
        dist_entropy = torch.sum(dist.entropy(), dim=-1)
        
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy

class PPO_Agent:
    """
    PPO Agent handling the policy update and action selection.
    """
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff # Controlled by main loop decay

        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_log_std.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.valueLoss = nn.SmoothL1Loss()

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        return action.cpu().numpy().flatten(), action_logprob.cpu().numpy()

    def learn(self, memory):
        # 1. Calculate discounted rewards (Monte Carlo estimate)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Normalizing rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # Convert list to tensors
        old_states = torch.squeeze(torch.stack(memory.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(memory.logprobs, dim=0)).detach().to(device)

        # 2. Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            advantages = rewards - torch.squeeze(state_values).detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Total loss: Policy Clipping + Value Loss + Entropy Bonus
            loss = -torch.min(surr1, surr2) + \
                   0.5 * self.valueLoss(torch.squeeze(state_values), rewards) - \
                   self.entropy_coeff * dist_entropy

            # Take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()

        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())