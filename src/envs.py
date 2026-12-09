"""
Environment helpers for Atari Frogger.

Both observation types use exactly the same game settings, so the only thing
that changes between them is what the agent gets to see:
- sticky actions: 25% chance each frame that the previous action repeats (Gymnasium v5 default)
- frame skip: every action is held for 4 frames
- no-op starts: 1 to 30 no-op frames at the start of every game
"""
import ale_py
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)

GAME_ID = "ALE/Frogger-v5"
FRAME_SKIP = 4
NOOP_MAX = 30
N_ACTIONS = 5  # NOOP, UP, RIGHT, LEFT, DOWN


class RamFrameSkip(gym.Wrapper):
    """
    Gives the RAM observation the same frame skip and no-op starts that
    AtariPreprocessing gives the pixel observation.
    """
    def __init__(self, env, frame_skip=FRAME_SKIP, noop_max=NOOP_MAX):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.noop_max = noop_max

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = int(self.env.unwrapped.np_random.integers(1, self.noop_max + 1))
        for i in range(noops):
            obs, reward, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        for i in range(self.frame_skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward = total_reward + reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


def make_env(obs_type):
    """
    Build the Frogger environment.

    Args:
        obs_type: "pixels" -> 4 stacked 84x84 grayscale frames, shape (4, 84, 84)
                  "ram"    -> the console's 128 bytes of memory, shape (128,)

    Returns:
        A Gymnasium environment whose observations are uint8 numpy arrays.
    """
    if obs_type == "pixels":
        env = gym.make(GAME_ID, frameskip=1)
        env = AtariPreprocessing(env, frame_skip=FRAME_SKIP, screen_size=84,
                                 grayscale_obs=True, noop_max=NOOP_MAX)
        env = FrameStackObservation(env, stack_size=4)
    elif obs_type == "ram":
        env = gym.make(GAME_ID, frameskip=1, obs_type="ram")
        env = RamFrameSkip(env)
    else:
        raise ValueError("obs_type must be 'pixels' or 'ram'")
    return env


def obs_shape(obs_type):
    if obs_type == "pixels":
        return (4, 84, 84)
    return (128,)


def frog_row(env):
    """
    Which row the frog is on, read from console RAM address 44 (mapping from OCAtari).
    0 = starting sidewalk, 1-5 = road lanes, 6 = middle sidewalk, 7-11 = river lanes, 12 = home bay.
    Reading RAM here is only for measuring progress; it does not change what the agent sees.
    """
    ram = env.unwrapped.ale.getRAM()
    value = int(ram[44])
    if value == 255:
        return 0
    return value + 1
