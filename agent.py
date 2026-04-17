"""
agent.py — Double Dueling DQN agent.

Key features
────────────
• Epsilon-greedy action selection with linear decay over env steps
• Double DQN: online net selects the greedy action, target net scores it
  (van Hasselt et al., 2016) — reduces overestimation bias
• Dueling network streams (optional, controlled via config.USE_DUELING)
• Huber (SmoothL1) loss for robustness to reward outliers
• Hard target-network copy every TARGET_UPDATE_FREQ env steps
• AMP (float16) + torch.compile for RTX GPU acceleration
"""

from __future__ import annotations
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config
from memory import ReplayBuffer
from model import build_model


class DQNAgent:
    def __init__(
        self,
        input_shape: tuple,
        n_actions:   int,
        device:      torch.device = config.DEVICE,
    ):
        self.n_actions  = n_actions
        self.device     = device
        self.use_double = config.USE_DOUBLE_DQN
        self.use_amp    = config.USE_AMP and device.type == "cuda"

        # ── Networks ──────────────────────────────────────────────────────────
        self.online_net = build_model(input_shape, n_actions, config.USE_DUELING).to(device)
        self.target_net = copy.deepcopy(self.online_net)
        self.target_net.eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        # torch.compile fuses ops into optimised CUDA kernels (~10-30% faster)
        if config.USE_TORCH_COMPILE and device.type == "cuda":
            self.online_net = torch.compile(self.online_net)
            self.target_net = torch.compile(self.target_net)

        # ── Optimiser & loss ──────────────────────────────────────────────────
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.LEARNING_RATE)
        self.scaler    = torch.amp.GradScaler(enabled=self.use_amp)
        self.loss_fn   = nn.SmoothL1Loss()

        # ── Replay buffer ─────────────────────────────────────────────────────
        self.memory = ReplayBuffer(config.REPLAY_BUFFER_SIZE, input_shape, device)

        # ── Exploration schedule ──────────────────────────────────────────────
        self.epsilon       = config.EPSILON_START
        self.epsilon_end   = config.EPSILON_END
        self.epsilon_steps = config.EPSILON_DECAY_STEPS

        # ── Counters (persist across checkpoints) ─────────────────────────────
        self.steps_done   = 0
        self.updates_done = 0

    # ── Action selection ───────────────────────────────────────────────────────
    def select_action(self, state: np.ndarray) -> int:
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        with torch.no_grad():
            t = torch.from_numpy(state).unsqueeze(0).to(self.device)
            return int(self.online_net(t).argmax(dim=1).item())

    def decay_epsilon(self) -> None:
        progress     = min(self.steps_done / self.epsilon_steps, 1.0)
        self.epsilon = config.EPSILON_START + progress * (config.EPSILON_END - config.EPSILON_START)

    # ── Transition storage ─────────────────────────────────────────────────────
    def store(
        self,
        state:      np.ndarray,
        action:     int,
        reward:     float,
        next_state: np.ndarray,
        done:       bool,
    ) -> None:
        self.memory.push(state, action, reward, next_state, done)

    # ── Training step ──────────────────────────────────────────────────────────
    def train_step(self) -> Optional[float]:
        if len(self.memory) < config.MIN_REPLAY_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(config.BATCH_SIZE)

        # Compute Bellman targets in float32 (no gradients needed)
        with torch.no_grad():
            if self.use_double:
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                next_q       = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(dim=1).values
            targets = rewards + config.GAMMA * next_q * (1.0 - dones)

        # Forward pass with AMP (float16 matmuls on the 4070)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            loss      = self.loss_fn(current_q, targets.to(current_q.dtype))

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.online_net.parameters(), config.GRADIENT_CLIP)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.updates_done += 1
        return float(loss.item())

    # ── Hard target-network update ─────────────────────────────────────────────
    def update_target(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    # ── Serialisation ──────────────────────────────────────────────────────────
    def state_dict(self, save_memory: bool = config.SAVE_REPLAY_BUFFER) -> dict:
        # Strip torch.compile wrapper to get plain state dict
        online_sd = (
            self.online_net._orig_mod.state_dict()
            if hasattr(self.online_net, "_orig_mod")
            else self.online_net.state_dict()
        )
        target_sd = (
            self.target_net._orig_mod.state_dict()
            if hasattr(self.target_net, "_orig_mod")
            else self.target_net.state_dict()
        )
        d = {
            "online_net":   online_sd,
            "target_net":   target_sd,
            "optimizer":    self.optimizer.state_dict(),
            "scaler":       self.scaler.state_dict(),
            "epsilon":      self.epsilon,
            "steps_done":   self.steps_done,
            "updates_done": self.updates_done,
        }
        if save_memory:
            d["memory"] = self.memory.state_dict()
        return d

    def load_state_dict(self, d: dict) -> None:
        net = self.online_net._orig_mod if hasattr(self.online_net, "_orig_mod") else self.online_net
        net.load_state_dict(d["online_net"])
        tgt = self.target_net._orig_mod if hasattr(self.target_net, "_orig_mod") else self.target_net
        tgt.load_state_dict(d["target_net"])
        self.optimizer.load_state_dict(d["optimizer"])
        if "scaler" in d:
            self.scaler.load_state_dict(d["scaler"])
        self.epsilon      = d["epsilon"]
        self.steps_done   = d["steps_done"]
        self.updates_done = d["updates_done"]
        if "memory" in d:
            self.memory.load_state_dict(d["memory"])
