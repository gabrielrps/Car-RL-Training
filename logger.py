"""
logger.py — TensorBoard logging + matplotlib reward plots.

TensorBoard logs accumulate in runs/mario_rl/ and persist across restarts
because we always append (never truncate) to the same log directory.
Resume correctly by passing the restored global step to each log call.

Launch TensorBoard with:
    tensorboard --logdir runs/mario_rl
"""

from __future__ import annotations
import os

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe in training loops)
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        # SummaryWriter appends to existing event files — logs survive restarts
        self.writer  = SummaryWriter(log_dir=log_dir)
        self.log_dir = log_dir

    # ── Scalar helpers ────────────────────────────────────────────────────────
    def log_step(self, loss: float, epsilon: float, step: int) -> None:
        self.writer.add_scalar("Train/Loss",    loss,    step)
        self.writer.add_scalar("Train/Epsilon", epsilon, step)

    def log_episode(
        self,
        episode:    int,
        reward:     float,
        steps:      int,
        avg_reward: float,
    ) -> None:
        self.writer.add_scalar("Episode/Reward",       reward,     episode)
        self.writer.add_scalar("Episode/Steps",        steps,      episode)
        self.writer.add_scalar("Episode/AvgReward100", avg_reward, episode)

    def log_best(self, avg_reward: float, episode: int) -> None:
        self.writer.add_scalar("Episode/BestAvgReward", avg_reward, episode)

    # ── Reward plot ───────────────────────────────────────────────────────────
    def plot_rewards(
        self,
        rewards:   list[float],
        save_path: str = "reward_plot.png",
        window:    int = 100,
    ) -> None:
        if not rewards:
            return
        fig, ax = plt.subplots(figsize=(12, 5))

        episodes = np.arange(len(rewards))
        ax.plot(episodes, rewards, alpha=0.35, color="steelblue", linewidth=0.8, label="Raw reward")

        if len(rewards) >= window:
            kernel  = np.ones(window) / window
            rolling = np.convolve(rewards, kernel, mode="valid")
            ax.plot(
                np.arange(window - 1, len(rewards)),
                rolling,
                color="darkorange",
                linewidth=1.8,
                label=f"{window}-ep moving avg",
            )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Total reward")
        ax.set_title("Super Mario Bros — DQN Training")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_path, dpi=120)
        plt.close(fig)

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()
