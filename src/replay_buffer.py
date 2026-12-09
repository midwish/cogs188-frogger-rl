"""
Experience replay (lecture 21-22, Mnih et al. 2015).

Memory-saving trick: each observation is stored once. The "next observation" of
the transition stored at index i is simply the observation stored at index i + 1.
That is only wrong when a game ended at step i (the next stored observation then
belongs to a new game), but in that case done = 1, so the next observation is
multiplied by zero in the target and never used.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, obs_shape):
        """
        Args:
            capacity: how many transitions to keep (oldest ones get overwritten).
            obs_shape: shape of one observation, e.g. (4, 84, 84) or (128,).
        """
        self.capacity = capacity
        self.observations = np.zeros((capacity,) + obs_shape, dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0  # where the next transition will be written
        self.size = 0      # how many slots are filled

    def add(self, obs, action, reward, done):
        """Store the observation where the action was taken, plus what happened."""
        self.observations[self.position] = obs
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.dones[self.position] = done
        self.position = (self.position + 1) % self.capacity
        if self.size < self.capacity:
            self.size = self.size + 1

    def sample(self, batch_size):
        """
        Pick random transitions. The newest one is skipped because its next
        observation has not been stored yet.
        """
        newest = (self.position - 1) % self.capacity
        indices = []
        while len(indices) < batch_size:
            i = np.random.randint(0, self.size)
            if i != newest:
                indices.append(i)
        indices = np.array(indices)
        next_indices = (indices + 1) % self.capacity

        obs = self.observations[indices]
        actions = self.actions[indices]
        rewards = self.rewards[indices]
        next_obs = self.observations[next_indices]
        dones = self.dones[indices]
        return obs, actions, rewards, next_obs, dones
