import numpy as np
from scipy.optimize import brentq


def entropy_discrete_bits(x: np.ndarray, miller_madow: bool = True) -> float:
    """Discrete Shannon entropy H(X) in bits with optional Miller-Madow bias correction."""
    n = len(x)
    if n == 0:
        return 0.0
    _, counts = np.unique(x, return_counts=True)
    p = counts / n
    h = float(-np.sum(p * np.log2(p + 1e-15)))
    if miller_madow and n > 1:
        h += (len(counts) - 1) / (2.0 * n * np.log(2.0))
    return max(0.0, h)


def mi_discrete_bits(x: np.ndarray, y: np.ndarray, miller_madow: bool = True) -> float:
    """Discrete mutual information I(X; Y) = H(X) + H(Y) - H(X, Y) in bits."""
    if len(x) <= 1:
        return 0.0
    hx = entropy_discrete_bits(x, miller_madow=miller_madow)
    hy = entropy_discrete_bits(y, miller_madow=miller_madow)
    joint = np.core.defchararray.add(np.core.defchararray.add(x.astype(str), "|"), y.astype(str))
    hxy = entropy_discrete_bits(joint, miller_madow=miller_madow)
    return max(0.0, hx + hy - hxy)


def cmi_discrete_bits(x: np.ndarray, d: np.ndarray, y: np.ndarray, miller_madow: bool = True) -> float:
    """Conditional Mutual Information I(X; D | Y) = sum_y P(Y=y) I(X; D | Y=y) in bits."""
    n = len(y)
    cmi = 0.0
    for cls in np.unique(y):
        mask = y == cls
        if np.sum(mask) >= 5 and len(np.unique(d[mask])) >= 2:
            cmi += (np.sum(mask) / n) * mi_discrete_bits(x[mask], d[mask], miller_madow=miller_madow)
    return float(cmi)


def cover_hart_lower_bound(r_1nn: float, num_classes: int) -> float:
    """Cover & Hart (1967) lower bound on Bayes error R* from 1-NN error rate."""
    if num_classes <= 1:
        return 0.0
    term = 1.0 - (num_classes / (num_classes - 1.0)) * r_1nn
    if term <= 0.0:
        return (num_classes - 1.0) / num_classes
    return ((num_classes - 1.0) / num_classes) * (1.0 - np.sqrt(term))


def solve_fano_lower_bound(h_y_given_x_bits: float, num_classes: int) -> float:
    """Solve Fano's Inequality H2(Pe*) + Pe* log2(|Y|-1) = H(Y|X) numerically via Brent's method."""
    if h_y_given_x_bits <= 0.0:
        return 0.0
    if h_y_given_x_bits >= np.log2(num_classes):
        return 1.0 - 1.0 / num_classes

    def f(p):
        h2 = -(p * np.log2(p + 1e-15) + (1.0 - p) * np.log2(1.0 - p + 1e-15))
        return h2 + p * np.log2(num_classes - 1.0) - h_y_given_x_bits

    return float(brentq(f, 1e-12, (num_classes - 1.0) / num_classes))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)
