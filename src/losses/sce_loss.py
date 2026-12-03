import torch
import torch.nn as nn
import torch.nn.functional as F


class FlexibleLocLoss(nn.Module):
    """
    Unified loss supporting exact additive ablation:
      - CE:  use_class_weights=False, use_rce=False
      - WCE: use_class_weights=True,  use_rce=False
      - SCE: use_class_weights=True,  use_rce=True  (alpha * WCE + beta * RCE)
      - Consensus-Weighted SCE: sample_weights * SCE
    """

    def __init__(
        self,
        num_classes: int,
        use_class_weights: bool = True,
        use_rce: bool = True,
        alpha: float = 0.1,
        beta: float = 1.0,
        class_weights: torch.Tensor = None,
        eps: float = 1e-7,
        label_eps: float = 1e-4,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_class_weights = use_class_weights
        self.use_rce = use_rce
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.label_eps = label_eps
        self.class_weights = class_weights if use_class_weights else None

    def forward(
        self,
        pred_logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        ce_raw = F.cross_entropy(pred_logits, targets, weight=self.class_weights, reduction="none")
        if self.use_rce:
            p = F.softmax(pred_logits, dim=1).clamp(min=self.eps, max=1.0)
            q = F.one_hot(targets, self.num_classes).float().clamp(min=self.label_eps, max=1.0)
            rce_raw = -(p * torch.log(q)).sum(dim=1)
            sample_loss = self.alpha * ce_raw + self.beta * rce_raw
        else:
            sample_loss = ce_raw

        if sample_weights is not None:
            sample_loss = sample_loss * sample_weights
        return sample_loss.mean()
