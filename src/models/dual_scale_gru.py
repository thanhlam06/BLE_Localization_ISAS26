import torch
import torch.nn as nn
from src.models.rcl_net import DriftAwareChannelDropout


class DualScaleCausalLocNet(nn.Module):
    """
    RCL-Net v2 Dual-Scale Causal GRU (181K params on 46-ch, 14% fewer than v1):
      - Short-term branch (last 3s [t-2..t]): 2-layer Causal GRU, hidden=64
      - Long-term branch  (full 10s [t-9..t]): 2-layer Causal GRU, hidden=96
      - Fusion: Concat(64 + 96 = 160) -> Classifier Head -> Soft LogitClip
    """

    def __init__(
        self,
        input_dim: int = 46,
        short_hidden: int = 64,
        long_hidden: int = 96,
        num_layers: int = 2,
        num_classes: int = 21,
        dropout: float = 0.25,
        logit_clip_M: float = 10.0,
        use_drift_dropout: bool = False,
        n_beacons: int = 23,
    ):
        super().__init__()
        self.logit_clip_M = logit_clip_M
        self.drift_drop = DriftAwareChannelDropout(input_dim, n_beacons=n_beacons) if use_drift_dropout else None

        self.short_proj = nn.Sequential(
            nn.Linear(input_dim, short_hidden),
            nn.LayerNorm(short_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.short_gru = nn.GRU(
            input_size=short_hidden,
            hidden_size=short_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        self.long_proj = nn.Sequential(
            nn.Linear(input_dim, long_hidden),
            nn.LayerNorm(long_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.long_gru = nn.GRU(
            input_size=long_hidden,
            hidden_size=long_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        self.classifier = nn.Sequential(
            nn.Linear(short_hidden + long_hidden, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drift_drop is not None:
            x = self.drift_drop(x)
        hs, _ = self.short_gru(self.short_proj(x[:, -3:, :]))
        hl, _ = self.long_gru(self.long_proj(x))
        fused = torch.cat([hs[:, -1, :], hl[:, -1, :]], dim=-1)
        logits = self.classifier(fused)
        if self.logit_clip_M is not None and self.logit_clip_M > 0:
            logits = self.logit_clip_M * torch.tanh(logits / self.logit_clip_M)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class OfflineBiGRUCommittee(nn.Module):
    """
    Offline 2-layer Bi-GRU used strictly on training folds to estimate per-sample
    OOF consensus probabilities (never executed at inference time).
    """

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.bigru(self.proj(x))
        return self.head(out[:, -1, :])
