import numpy as np
from scipy import stats
from scipy.special import softmax


def fit_hsmm_parameters(
    y_tr: np.ndarray,
    group_tr: np.ndarray,
    ts_sec_tr: np.ndarray,
    num_classes: int,
    d_max: int = 120,
    max_gap_sec: int = 5,
    trans_smooth: float = 0.5,
) -> dict:
    """
    Fit Online Explicit-Duration Causal HSMM parameters strictly on training folds:
      - Off-diagonal transition matrix A_{jk} = P(Y_next=k | Y_curr=j, k != j)
      - Per-room sojourn pmf p_k(d), survival S_k(d), hazard h_k(d) for d in [1..d_max]
        via 70/30 Negative Binomial + empirical blend with geometric tail pooling at d_max.
      - Empirical class prior pi_k.
    """
    sojourns = {k: [] for k in range(num_classes)}
    off_counts = np.full((num_classes, num_classes), trans_smooth, dtype=np.float64)
    np.fill_diagonal(off_counts, 0.0)

    cur_room, cur_len = int(y_tr[0]), 1
    for i in range(1, len(y_tr)):
        same_grp = group_tr[i] == group_tr[i - 1]
        dt = int(ts_sec_tr[i] - ts_sec_tr[i - 1])
        nxt = int(y_tr[i])
        if same_grp and 0 < dt <= max_gap_sec:
            if nxt == cur_room:
                cur_len += 1
            else:
                sojourns[cur_room].append(cur_len)
                off_counts[cur_room, nxt] += 1.0
                cur_room, cur_len = nxt, 1
        else:
            sojourns[cur_room].append(cur_len)
            cur_room, cur_len = nxt, 1
    sojourns[cur_room].append(cur_len)

    A = off_counts / np.maximum(off_counts.sum(axis=1, keepdims=True), 1e-12)

    d_grid = np.arange(1, d_max + 1, dtype=np.float64)
    p_mat = np.zeros((num_classes, d_max), dtype=np.float64)
    S_mat = np.zeros((num_classes, d_max), dtype=np.float64)
    hazard = np.zeros((num_classes, d_max), dtype=np.float64)
    stay_ratio = np.zeros((num_classes, d_max), dtype=np.float64)

    all_soj = [v for vals in sojourns.values() for v in vals]
    global_mean = float(np.mean(all_soj)) if all_soj else 15.0

    for k in range(num_classes):
        vals = np.array(sojourns[k], dtype=np.float64)
        if len(vals) == 0:
            mu, var = global_mean, global_mean ** 2
        elif len(vals) == 1:
            mu = max(1.5, float(vals[0]))
            var = mu * (mu + 1.0)
        else:
            mu = max(1.5, float(np.mean(vals)))
            var = float(np.var(vals, ddof=1))

        mu0 = max(0.5, mu - 1.0)
        if var > mu0 + 1e-3:
            p_nb = np.clip(mu0 / var, 1e-4, 0.999)
            r_nb = np.clip(mu0 * p_nb / max(1.0 - p_nb, 1e-4), 0.25, 50.0)
            pmf_nb = stats.nbinom.pmf(d_grid - 1.0, r_nb, p_nb)
        else:
            pmf_nb = stats.geom.pmf(d_grid, np.clip(1.0 / mu, 1e-3, 0.95))

        tail_mass = max(1e-6, 1.0 - float(np.sum(pmf_nb)))
        if len(vals) > 0:
            emp = np.zeros(d_max, dtype=np.float64)
            for v in vals:
                emp[min(int(v), d_max) - 1] += 1.0
            emp /= len(vals)
            pmf = 0.70 * pmf_nb + 0.30 * emp
        else:
            pmf = pmf_nb.copy()

        pmf = np.maximum(pmf, 1e-8)
        total = float(np.sum(pmf)) + tail_mass
        pmf /= total
        tail_prob = tail_mass / total

        S = np.cumsum(pmf[::-1])[::-1] + tail_prob
        h = np.clip(pmf / np.maximum(S, 1e-12), 1e-6, 0.999)
        sr = 1.0 - h
        tail_h = np.clip(1.0 / max(mu, 10.0), 1e-3, 0.20)
        h[-1], sr[-1] = tail_h, 1.0 - tail_h

        p_mat[k], S_mat[k], hazard[k], stay_ratio[k] = pmf, S, h, sr

    cnt = np.maximum(np.bincount(y_tr, minlength=num_classes).astype(np.float64), 1.0)
    return {
        "A": A, "p_mat": p_mat, "S_mat": S_mat,
        "hazard": hazard, "stay_ratio": stay_ratio,
        "pi": cnt / cnt.sum(), "d_max": d_max,
    }


def run_online_causal_hsmm(
    logits: np.ndarray,
    ts_sec: np.ndarray,
    hsmm: dict,
    T_cal: float = 2.0,
    eta: float = 0.5,
    trans_power: float = 1.0,
    max_gap_sec: int = 5,
) -> np.ndarray:
    r"""
    Strictly Online Explicit-Duration Causal HSMM Forward Recursion (0.0s latency, ~0.11 ms/frame):
      Stay  (d > 1): alpha_t(k, d) \propto P_emit(k|x_t) * alpha_{t-1}(k, d-1) * (S_k(d)/S_k(d-1))^trans_power
      Enter (d = 1): alpha_t(k, 1) \propto P_emit(k|x_t) * sum_{j!=k} A_{jk}^trans_power * sum_{d'} alpha_{t-1}(j, d') * h_j(d')^trans_power
    """
    probs_emit = np.clip(softmax(logits / T_cal, axis=1), 1e-12, 1.0)
    if eta != 0.0:
        probs_emit = probs_emit * (hsmm["pi"] ** (-eta))[None, :]
        probs_emit /= np.maximum(probs_emit.sum(axis=1, keepdims=True), 1e-15)

    N, K = probs_emit.shape
    D = hsmm["d_max"]
    A_T = hsmm["A"].T
    stay_r, haz = hsmm["stay_ratio"], hsmm["hazard"]

    if trans_power != 1.0:
        stay_eff = stay_r ** trans_power
        haz_eff = haz ** trans_power
        A_T_eff = np.where(A_T > 0, A_T ** trans_power, 0.0)
        A_T_eff /= np.maximum(A_T_eff.sum(axis=0, keepdims=True), 1e-12)
    else:
        stay_eff, haz_eff, A_T_eff = stay_r, haz, A_T

    out_probs = np.empty((N, K), dtype=np.float64)
    alpha = np.zeros((K, D), dtype=np.float64)
    initialized = False

    for t in range(N):
        em = probs_emit[t]
        if (not initialized) or (ts_sec[t] - ts_sec[t - 1]) > max_gap_sec or (ts_sec[t] <= ts_sec[t - 1]):
            alpha.fill(0.0)
            alpha[:, 0] = em
            s = alpha.sum()
            if s > 1e-15:
                alpha /= s
            initialized = True
        else:
            exit_mass = np.sum(alpha * haz_eff, axis=1)
            enter_prior = A_T_eff @ exit_mass
            stay_mass = alpha * stay_eff

            new_alpha = np.empty_like(alpha)
            new_alpha[:, 0] = enter_prior
            new_alpha[:, 1 : D - 1] = stay_mass[:, 0 : D - 2]
            new_alpha[:, D - 1] = stay_mass[:, D - 2] + stay_mass[:, D - 1]
            new_alpha *= em[:, None]

            s = new_alpha.sum()
            if s > 1e-15:
                new_alpha /= s
            else:
                new_alpha.fill(0.0)
                new_alpha[:, 0] = em / max(em.sum(), 1e-15)
            alpha = new_alpha

        out_probs[t] = alpha.sum(axis=1)
    return out_probs
