"""
memory.py — Fixed-size circular replay buffer.

Uses pre-allocated numpy arrays (uint8) instead of a list of tuples to keep
memory overhead low (~4× less than float32) and sampling O(1).
"""

from __future__ import annotations
import numpy as np
import torch
from typing import Tuple


class ReplayBuffer:
    """
    Circular replay buffer backed by contiguous numpy arrays.

    Args:
        capacity  : maximum number of transitions to store
        obs_shape : shape of one observation, e.g. (4, 84, 84)
        device    : torch device used when returning sampled tensors
    """

    def __init__(self, capacity: int, obs_shape: tuple, device: torch.device):
        self.capacity  = capacity
        self.obs_shape = obs_shape
        self.device    = device
        self._ptr      = 0   # next write index (wraps)
        self._size     = 0   # current fill level

        # Pre-allocate storage; uint8 keeps each buffer at ~28 MB for 100 K × (4,84,84)
        self._states      = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self._next_states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self._actions     = np.zeros((capacity,),            dtype=np.int64)
        self._rewards     = np.zeros((capacity,),            dtype=np.float32)
        self._dones       = np.zeros((capacity,),            dtype=np.float32)

    # ── Write ──────────────────────────────────────────────────────────────────
    def push(
        self,
        state:      np.ndarray,
        action:     int,
        reward:     float,
        next_state: np.ndarray,
        done:       bool,
    ) -> None:
        i = self._ptr
        self._states[i]      = state
        self._next_states[i] = next_state
        self._actions[i]     = action
        self._rewards[i]     = reward
        self._dones[i]       = float(done)
        self._ptr  = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    # ── Sample ─────────────────────────────────────────────────────────────────
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx         = np.random.randint(0, self._size, size=batch_size)
        states      = torch.from_numpy(self._states[idx]).to(self.device)
        next_states = torch.from_numpy(self._next_states[idx]).to(self.device)
        actions     = torch.from_numpy(self._actions[idx]).to(self.device)
        rewards     = torch.from_numpy(self._rewards[idx]).to(self.device)
        dones       = torch.from_numpy(self._dones[idx]).to(self.device)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return self._size

    # ── Serialisation (for checkpointing) ──────────────────────────────────────
    def state_dict(self) -> dict:
        n = self._size
        return {
            "states":      self._states[:n].copy(),
            "next_states": self._next_states[:n].copy(),
            "actions":     self._actions[:n].copy(),
            "rewards":     self._rewards[:n].copy(),
            "dones":       self._dones[:n].copy(),
            "ptr":         self._ptr,
            "size":        self._size,
        }

    def load_state_dict(self, d: dict) -> None:
        n = d["size"]
        self._states[:n]      = d["states"]
        self._next_states[:n] = d["next_states"]
        self._actions[:n]     = d["actions"]
        self._rewards[:n]     = d["rewards"]
        self._dones[:n]       = d["dones"]
        self._ptr  = d["ptr"]
        self._size = d["size"]
