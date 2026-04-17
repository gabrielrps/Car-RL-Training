"""
model.py — Neural network architectures.

Implements both a standard DQN and a Dueling DQN. The Dueling variant
decomposes Q(s,a) = V(s) + A(s,a) − mean_a A(s,a), which stabilises
learning when many actions yield similar value (common in Mario).
"""

import numpy as np
import torch
import torch.nn as nn


# ─── Shared CNN backbone ───────────────────────────────────────────────────────
def _make_cnn(in_channels: int) -> nn.Sequential:
    """Standard Atari-style convolutional stack (Mnih et al., 2015)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(),
    )


def _flat_size(cnn: nn.Sequential, input_shape: tuple) -> int:
    with torch.no_grad():
        dummy = torch.zeros(1, *input_shape)
        return int(np.prod(cnn(dummy).shape))


# ─── Dueling DQN ──────────────────────────────────────────────────────────────
class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network (Wang et al., 2016).
    input_shape: (C, H, W)  — C = FRAME_STACK grayscale channels
    n_actions  : number of discrete actions
    """

    def __init__(self, input_shape: tuple, n_actions: int):
        super().__init__()
        self.conv = _make_cnn(input_shape[0])
        flat = _flat_size(self.conv, input_shape)

        # State-value stream V(s) → scalar
        self.value_stream = nn.Sequential(
            nn.Linear(flat, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

        # Advantage stream A(s, a) → n_actions values
        self.advantage_stream = nn.Sequential(
            nn.Linear(flat, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: uint8 (B, C, H, W) → normalise to [0, 1]
        x = x.float() / 255.0
        features  = self.conv(x).view(x.size(0), -1)
        value     = self.value_stream(features)      # (B, 1)
        advantage = self.advantage_stream(features)  # (B, n_actions)
        # Combine: Q = V + A − mean(A)  [mean subtracted for identifiability]
        return value + advantage - advantage.mean(dim=1, keepdim=True)


# ─── Standard DQN ─────────────────────────────────────────────────────────────
class DQN(nn.Module):
    """Vanilla Deep Q-Network — kept for ablation / comparison."""

    def __init__(self, input_shape: tuple, n_actions: int):
        super().__init__()
        self.conv = _make_cnn(input_shape[0])
        flat = _flat_size(self.conv, input_shape)
        self.fc = nn.Sequential(
            nn.Linear(flat, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        return self.fc(self.conv(x).view(x.size(0), -1))


# ─── Factory ───────────────────────────────────────────────────────────────────
def build_model(input_shape: tuple, n_actions: int, dueling: bool = True) -> nn.Module:
    cls = DuelingDQN if dueling else DQN
    return cls(input_shape, n_actions)
