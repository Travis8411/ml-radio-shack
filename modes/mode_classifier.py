import torch
import torch.nn as nn


class ModeClassifierNet(nn.Module):
    """Tiny 2D spectrogram CNN for real-time mode detection (12 kHz audio)."""
    def __init__(self, n_classes: int = 15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(128, n_classes),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)  # [B, n_classes] logits
