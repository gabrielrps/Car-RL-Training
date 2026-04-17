"""
utils.py — Environment construction and observation wrappers for CarRacing-v3.

CarRacing-v3 is pure Gymnasium — sem necessidade de bridge com legacy gym.

Wrapper stack (outermost → innermost):
    FrameStackWrapper
    ResizeWrapper        (→ 84×84)
    GrayScaleWrapper     (RGB → grayscale, shape: 1×H×W)
    SkipFrame            (action repeat)
    CarRacing-v3         (discrete=True → 5 actions)
"""

from __future__ import annotations
from collections import deque

import cv2
import gymnasium
from gymnasium import spaces
import numpy as np


# ─── Wrappers ─────────────────────────────────────────────────────────────────
class SkipFrame(gymnasium.Wrapper):
    """
    Repeat the chosen action for `skip` consecutive raw frames and
    accumulate the reward. Returns the last frame as observation.
    """

    def __init__(self, env: gymnasium.Env, skip: int = 4):
        super().__init__(env)
        self._skip = skip

    def step(self, action: int):
        total_reward = 0.0
        terminated = truncated = False
        info = {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayScaleWrapper(gymnasium.ObservationWrapper):
    """Convert RGB (H, W, 3) observation to grayscale (1, H, W) uint8."""

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        h, w = env.observation_space.shape[:2]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(1, h, w), dtype=np.uint8
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return gray[np.newaxis, ...]  # (1, H, W)


class ResizeWrapper(gymnasium.ObservationWrapper):
    """Resize (1, H, W) → (1, size, size)."""

    def __init__(self, env: gymnasium.Env, size: int = 84):
        super().__init__(env)
        self._size = size
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(1, size, size), dtype=np.uint8
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        frame   = obs[0]
        resized = cv2.resize(
            frame, (self._size, self._size), interpolation=cv2.INTER_AREA
        )
        return resized[np.newaxis, ...]  # (1, size, size)


class FrameStackWrapper(gymnasium.Wrapper):
    """
    Stack the last `n` observations along the channel axis.
    Output shape: (n, H, W) — one grayscale channel per frame.
    Uses a deque so each step is O(1).
    """

    def __init__(self, env: gymnasium.Env, n: int = 4):
        super().__init__(env)
        self._n      = n
        self._frames: deque = deque(maxlen=n)
        c, h, w = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(n * c, h, w), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self._n):
            self._frames.append(obs)
        return self._get_obs(), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)  # (n, H, W)


# ─── Factory ──────────────────────────────────────────────────────────────────
def make_env(
    env_name:    str = "CarRacing-v3",
    frame_size:  int = 84,
    frame_stack: int = 4,
    skip:        int = 4,
    render_mode: str | None = None,
    **_,            # absorb unused kwargs (e.g. movement_type from old config)
) -> gymnasium.Env:
    """
    Build the fully-wrapped CarRacing-v3 Gymnasium environment.

    discrete=True gives 5 actions:
        0 = do nothing
        1 = steer left
        2 = steer right
        3 = accelerate
        4 = brake
    """
    env = gymnasium.make(env_name, continuous=False, render_mode=render_mode)
    env = SkipFrame(env, skip=skip)
    env = GrayScaleWrapper(env)
    env = ResizeWrapper(env, size=frame_size)
    env = FrameStackWrapper(env, n=frame_stack)
    return env
