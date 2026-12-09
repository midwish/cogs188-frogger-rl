"""
DQN and Double DQN agents.

DQN (lecture 21-22): Q-learning (lecture 17-18) with a neural network in place of the
Q-table, plus experience replay and a target network that is copied every few thousand steps.

Double DQN: the Double Q-learning fix for maximization bias (lecture 17-18). The online
network picks the best next action and the target network says how good it is, so the
same noisy estimate is not used both to choose and to evaluate the action.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.networks import make_q_network


class DQNAgent:
    def __init__(self, obs_type, n_actions, double=False, lr=1e-4, gamma=0.99, max_grad_norm=10.0, device="cpu"):
        """
        Args:
            obs_type: "pixels" or "ram".
            n_actions: number of actions (5 for Frogger).
            double: True for Double DQN, False for regular DQN.
            lr: Adam learning rate.
            gamma: discount factor.
            max_grad_norm: gradient clipping to keep updates stable.
            device: "cpu" (used for the report), "cuda" for an NVIDIA GPU, or "mps" for an Apple GPU.
        """
        self.n_actions = n_actions
        self.double = double
        self.gamma = gamma
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)
        self.q_net = make_q_network(obs_type, n_actions).to(self.device)
        self.target_net = make_q_network(obs_type, n_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def q_values(self, obs):
        """Q-values for every action in one observation (no learning)."""
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs)).unsqueeze(0).to(self.device)
            q = self.q_net(x)[0]
        return q.cpu().numpy()

    def act(self, obs, epsilon):
        """Epsilon-greedy action selection (lecture 8)."""
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        q = self.q_values(obs)
        return int(np.argmax(q))

    def learn(self, batch):
        """
        One gradient step on a minibatch from the replay buffer.

        Target for DQN:        r + gamma * max_a' Q_target(s', a')
        Target for Double DQN: r + gamma * Q_target(s', argmax_a' Q_online(s', a'))
        When done = 1 (game over or a life lost) there is no next state, so target = r.
        """
        obs, actions, rewards, next_obs, dones = batch
        obs = torch.as_tensor(obs).to(self.device)
        actions = torch.as_tensor(actions).to(self.device)
        rewards = torch.as_tensor(rewards).to(self.device)
        next_obs = torch.as_tensor(next_obs).to(self.device)
        dones = torch.as_tensor(dones).to(self.device)

        with torch.no_grad():
            if self.double:
                best_next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, best_next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(dim=1).values
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        q_all = self.q_net(obs)
        q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_taken, targets)  # Huber loss, as in Mnih et al. 2015

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return loss.item(), q_taken.mean().item()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def save(self, path):
        torch.save(self.q_net.state_dict(), path)

    def load(self, path):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.q_net.state_dict())
