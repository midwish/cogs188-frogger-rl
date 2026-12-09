"""
Q-networks: replace the Q-table with a function that outputs Q(s, a) for every action at once.
"""
import torch
import torch.nn as nn


class PixelQNetwork(nn.Module):
    """
    The Atari Q-network shown in lecture 21-22 (Mnih et al. 2013):
    16 8x8 conv filters (stride 4) -> 32 4x4 conv filters (stride 2) -> 256 hidden units -> one Q-value per action.
    Input: 4 stacked 84x84 grayscale frames.
    """
    def __init__(self, n_actions):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 9 * 9, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = x.float() / 255.0
        return self.layers(x)


class RamQNetwork(nn.Module):
    """
    Multilayer perceptron on the 128 RAM bytes: 128 -> 256 -> 256 -> one Q-value per action.
    """
    def __init__(self, n_actions):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = x.float() / 255.0
        return self.layers(x)


def make_q_network(obs_type, n_actions):
    if obs_type == "pixels":
        return PixelQNetwork(n_actions)
    return RamQNetwork(n_actions)


def count_parameters(network):
    total = 0
    for p in network.parameters():
        total = total + p.numel()
    return total
