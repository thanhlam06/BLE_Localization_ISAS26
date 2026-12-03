import numpy as np
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score, roc_curve


def compute_openset_metrics(logits: np.ndarray, is_ood: np.ndarray, temperature: float = 1.0) -> dict:
    """
    Evaluate Open-Set Rejection on clipped logits Z_clip:
      1. Softmax Entropy: H(p) = -sum_k p_k log(p_k)
      2. Energy Score:    E(z) = -T * logsumexp(z / T)
    Returns AUROC and FPR@95TPR for both scores.
    """
    if np.sum(is_ood) == 0 or np.sum(~is_ood) == 0:
        return {
            "entropy_auroc": float("nan"), "entropy_fpr95": float("nan"),
            "energy_auroc": float("nan"), "energy_fpr95": float("nan"),
        }

    probs = np.clip(softmax(logits, axis=1), 1e-12, 1.0)
    entropy_score = -np.sum(probs * np.log(probs), axis=1)
    energy_score = -temperature * logsumexp(logits / temperature, axis=1)

    def _auroc_fpr95(scores: np.ndarray) -> tuple:
        auroc = float(roc_auc_score(is_ood.astype(int), scores))
        fpr, tpr, _ = roc_curve(is_ood.astype(int), scores)
        idx = np.searchsorted(tpr, 0.95)
        return auroc, float(fpr[min(idx, len(fpr) - 1)])

    ent_auc, ent_fpr = _auroc_fpr95(entropy_score)
    eng_auc, eng_fpr = _auroc_fpr95(energy_score)
    return {
        "entropy_auroc": round(ent_auc, 4),
        "entropy_fpr95": round(ent_fpr, 4),
        "energy_auroc": round(eng_auc, 4),
        "energy_fpr95": round(eng_fpr, 4),
    }
