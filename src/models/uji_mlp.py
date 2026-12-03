import torch
import torch.nn as nn


class CompactFingerprintMLP(nn.Module):
    """Lightweight 2-hidden-layer MLP for static Wi-Fi fingerprinting (LayerNorm + ReLU + Dropout + optional Soft LogitClip)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden1: int = 256,
        hidden2: int = 128,
        dropout: float = 0.25,
        logit_clip_M: float = 0.0,
    ):
        super().__init__()
        self.logit_clip_M = logit_clip_M
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        if self.logit_clip_M is not None and self.logit_clip_M > 0:
            z = self.logit_clip_M * torch.tanh(z / self.logit_clip_M)
        return z

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
