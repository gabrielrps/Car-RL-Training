"""
checkpoint.py — Save / load logic for training state.

Checkpoint hierarchy
────────────────────
checkpoints/
    checkpoint_latest.pth            ← always up-to-date; used for fast resume
    checkpoint_episode_000100.pth    ← versioned (zero-padded); keep last N
    checkpoint_episode_000200.pth
    ...
    best_model.pth                   ← online-net weights only; best avg reward
"""

from __future__ import annotations
import glob
import os
from typing import Optional

import torch


# ─── Core save / load ─────────────────────────────────────────────────────────
def save_checkpoint(
    path:            str,
    episode:         int,
    agent_state:     dict,
    episode_rewards: list,
    best_reward:     float,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "episode":         episode,
            "agent":           agent_state,
            "episode_rewards": episode_rewards,
            "best_reward":     best_reward,
        },
        path,
    )


def load_checkpoint(path: str, device: torch.device) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    return torch.load(path, map_location=device, weights_only=False)


# ─── Versioned checkpoint (prunes old files automatically) ────────────────────
def save_versioned_checkpoint(
    checkpoint_dir:  str,
    episode:         int,
    agent_state:     dict,
    episode_rewards: list,
    best_reward:     float,
    keep_last_n:     int = 5,
) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_episode_{episode:07d}.pth")
    save_checkpoint(path, episode, agent_state, episode_rewards, best_reward)
    _prune(checkpoint_dir, keep_last_n)


def _prune(checkpoint_dir: str, keep_last_n: int) -> None:
    pattern = os.path.join(checkpoint_dir, "checkpoint_episode_*.pth")
    files   = sorted(glob.glob(pattern))
    for f in files[:-keep_last_n]:
        os.remove(f)


# ─── Best-model saver (online net weights only) ───────────────────────────────
def save_best_model(
    path:             str,
    online_net_state: dict,
    episode:          int,
    avg_reward:       float,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "online_net": online_net_state,
            "episode":    episode,
            "avg_reward": avg_reward,
        },
        path,
    )


# ─── Discovery ────────────────────────────────────────────────────────────────
def find_latest_versioned(checkpoint_dir: str) -> Optional[str]:
    """Return path to the most recent versioned checkpoint, or None."""
    pattern = os.path.join(checkpoint_dir, "checkpoint_episode_*.pth")
    files   = sorted(glob.glob(pattern))
    return files[-1] if files else None


LATEST_PATH = os.path.join("checkpoints", "checkpoint_latest.pth")
