import numpy as np
import torch
import torch.nn as nn

BEACON_COLS = [f"B{i+1:02d}" for i in range(23)]
HIGH_DRIFT_BEACONS = {"B08", "B21", "B04", "B18"}
ANCHOR_BEACONS = {"B14", "B23", "B15", "B16"}


class DriftAwareChannelDropout(nn.Module):
    """
    Beacon-level structured channel dropout across time steps during training.
    Applies p=0.30 to high-drift beacons, p=0.05 to low-drift anchors, p=0.15 to others.
    """

    def __init__(self, input_dim: int, n_beacons: int = 23):
        super().__init__()
        self.input_dim = input_dim
        self.n_beacons = n_beacons
        p_vec = np.full(n_beacons, 0.15, dtype=np.float32)
        if n_beacons == 23:
            for i, b in enumerate(BEACON_COLS):
                if b in HIGH_DRIFT_BEACONS:
                    p_vec[i] = 0.30
                elif b in ANCHOR_BEACONS:
                    p_vec[i] = 0.05
        self.register_buffer("keep_probs", torch.tensor(1.0 - p_vec, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        B = x.size(0)
        keep_p = self.keep_probs.view(1, 1, self.n_beacons).expand(B, 1, self.n_beacons)
        mask = torch.bernoulli(keep_p) / keep_p
        if self.input_dim == self.n_beacons:
            return x * mask
        return x * torch.cat([mask, mask], dim=-1)


class RobustCausalLocNet(nn.Module):
    """
    RCL-Net v1 Baseline: Strictly Causal 2-layer GRU (~211K params on 23-ch) with Soft LogitClip.
    Input shape: (B, seq_len, input_dim).
    """

    def __init__(
        self,
        input_dim: int = 23,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 21,
        dropout: float = 0.25,
        logit_clip_M: float = 10.0,
        use_drift_dropout: bool = False,
    ):
        super().__init__()
        self.logit_clip_M = logit_clip_M
        self.drift_drop = DriftAwareChannelDropout(input_dim) if use_drift_dropout else None

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drift_drop is not None:
            x = self.drift_drop(x)
        h = self.input_layer(x)
        out, _ = self.gru(h)
        logits = self.classifier(out[:, -1, :])
        if self.logit_clip_M is not None and self.logit_clip_M > 0:
            logits = self.logit_clip_M * torch.tanh(logits / self.logit_clip_M)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
