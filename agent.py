import torch
import torch.nn as nn
from torch.distributions import Normal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPOMemory:
    def __init__(self):
        self.states, self.actions, self.logprobs, self.rewards, self.is_terminals = [], [], [], [], []
    def clear(self):
        self.states.clear(); self.actions.clear(); self.logprobs.clear(); self.rewards.clear(); self.is_terminals.clear()

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor_base = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.actor_mean = nn.Sequential(nn.Linear(256, action_dim), nn.Tanh())
        self.actor_log_std = nn.Linear(256, action_dim)
        self.critic = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def act(self, state):
        base = self.actor_base(state)
        std = torch.exp(torch.clamp(self.actor_log_std(base), -20, 2))
        dist = Normal(self.actor_mean(base), std)
        action = dist.sample()
        return action.detach(), torch.sum(dist.log_prob(action), dim=-1).detach()

    def evaluate(self, state, action):
        base = self.actor_base(state)
        std = torch.exp(torch.clamp(self.actor_log_std(base), -20, 2))
        dist = Normal(self.actor_mean(base), std)
        return torch.sum(dist.log_prob(action), dim=-1), self.critic(state), torch.sum(dist.entropy(), dim=-1)

class PPO_Agent:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coef):
        self.gamma, self.eps_clip, self.K_epochs, self.entropy_coef = gamma, eps_clip, K_epochs, entropy_coef
        self.policy = ActorCritic(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_log_std.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])
        self.policy_old = ActorCritic(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.SmoothL1Loss()

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            return self.policy_old.act(state)

    def learn(self, memory):
        rewards = []
        discounted_reward = 0
        for r, is_t in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_t: discounted_reward = 0
            discounted_reward = r + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        states = torch.stack(memory.states).to(device).detach()
        actions = torch.stack(memory.actions).to(device).detach()
        old_logprobs = torch.stack(memory.logprobs).to(device).detach()

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(states, actions)
            ratios = torch.exp(logprobs - old_logprobs)
            adv = rewards - state_values.squeeze().detach()
            surr1 = ratios * adv
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * adv
            loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(state_values.squeeze(), rewards) - self.entropy_coef*dist_entropy
            self.optimizer.zero_grad(); loss.mean().backward(); self.optimizer.step()
        self.policy_old.load_state_dict(self.policy.state_dict())