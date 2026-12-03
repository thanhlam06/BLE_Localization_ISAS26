import numpy as np
from scipy.special import softmax


def estimate_transition_matrix(
    y_tr: np.ndarray,
    group_tr: np.ndarray,
    ts_sec_tr: np.ndarray,
    num_classes: int,
    smoothing: float = 0.5,
    max_gap_sec: int = 5,
) -> np.ndarray:
    """
    Estimate smoothed 1st-order Markov transition matrix T (K x K) strictly on training folds.
    Transitions across day/session boundaries or gaps > max_gap_sec are excluded.
    """
    counts = np.full((num_classes, num_classes), smoothing, dtype=np.float64)
    for i in range(1, len(y_tr)):
        if group_tr[i] == group_tr[i - 1] and 0 < (ts_sec_tr[i] - ts_sec_tr[i - 1]) <= max_gap_sec:
            counts[y_tr[i - 1], y_tr[i]] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def apply_causal_forward_filter(
    logits: np.ndarray,
    ts_sec: np.ndarray,
    T: np.ndarray,
    gamma: float = 0.5,
    temperature: float = 1.0,
    max_gap_sec: int = 5,
) -> np.ndarray:
    r"""
    Strictly online Causal-Forward HMM Filtering (0.0s algorithmic latency):
      P_hat(t) \propto softmax(logits_t / temperature) * (T^T P_hat(t-1))^gamma
    Resets filter state whenever time gap exceeds max_gap_sec.
    """
    probs_raw = softmax(logits / temperature, axis=1)
    if gamma <= 0.0:
        return probs_raw

    N, _ = probs_raw.shape
    filtered = np.empty_like(probs_raw)
    T_trans = T.T
    prev_p = None

    for t in range(N):
        p_m = np.clip(probs_raw[t], 1e-12, 1.0)
        if prev_p is None or (ts_sec[t] - ts_sec[t - 1]) > max_gap_sec or (ts_sec[t] <= ts_sec[t - 1]):
            cur_p = p_m
        else:
            prior = np.clip(T_trans @ prev_p, 1e-12, 1.0)
            unnorm = p_m * (prior ** gamma)
            s = unnorm.sum()
            cur_p = unnorm / s if s > 1e-15 else p_m
        filtered[t] = cur_p
        prev_p = cur_p

    return filtered
