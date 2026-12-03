import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

SHORT_STAY_ROOMS = {"515", "508", "511", "523", "520", "502", "501"}


def compute_trajectory_jump_rate(preds: np.ndarray, ts_sec: np.ndarray, max_gap_sec: int = 5) -> float:
    """Fraction of consecutive frames (within max_gap_sec) where predicted room switches."""
    jumps, total = 0, 0
    for i in range(1, len(preds)):
        if 0 < (ts_sec[i] - ts_sec[i - 1]) <= max_gap_sec:
            total += 1
            if preds[i] != preds[i - 1]:
                jumps += 1
    return float(jumps / max(total, 1))


def compute_rare_room_recall(
    y_true_seen: np.ndarray, y_pred_seen: np.ndarray, y_tr: np.ndarray, aligned_ids: list, rare_thresh: int = 200
) -> float:
    recalls = []
    for cid in aligned_ids:
        if int(np.sum(y_tr == cid)) < rare_thresh:
            m = y_true_seen == cid
            if np.any(m):
                recalls.append(float(np.mean(y_pred_seen[m] == cid)))
    return float(np.mean(recalls)) if recalls else float("nan")


def evaluate_lodo_predictions(probs: np.ndarray, fold_data: dict) -> dict:
    """Compute Strict 21-Class & Matched-Class Macro-F1, Bal-Acc, Acc, Boundary Acc, Short-Stay F1, and Jump Rate."""
    preds_all = np.argmax(probs, axis=1)
    seen = fold_data["seen_mask_te"]
    yt_seen = fold_data["y_te_full"][seen]
    yp_seen = preds_all[seen]
    aids = fold_data["aligned_class_ids"]

    strict_f1 = float(f1_score(yt_seen, yp_seen, labels=aids, average="macro", zero_division=0))
    yp_match = np.array(aids)[np.argmax(probs[:, aids], axis=1)[seen]]
    matched_f1 = float(f1_score(yt_seen, yp_match, labels=aids, average="macro", zero_division=0))

    b_seen = fold_data["is_bound_te"][seen]
    stable_acc = float(accuracy_score(yt_seen[~b_seen], yp_seen[~b_seen])) if np.any(~b_seen) else float("nan")
    bound_acc = float(accuracy_score(yt_seen[b_seen], yp_seen[b_seen])) if np.any(b_seen) else float("nan")

    le = fold_data["le"]
    short_ids = [cid for cid in aids if le.classes_[cid] in SHORT_STAY_ROOMS]
    short_f1 = float(f1_score(yt_seen, yp_seen, labels=short_ids, average="macro", zero_division=0)) if short_ids else float("nan")

    return {
        "closed_macro_f1": round(strict_f1, 4),
        "matched_macro_f1": round(matched_f1, 4),
        "closed_bal_acc": round(float(balanced_accuracy_score(yt_seen, yp_seen)), 4),
        "overall_acc": round(float(np.mean(preds_all == fold_data["y_te_full"])), 4),
        "stable_acc": round(stable_acc, 4),
        "boundary_3s_acc": round(bound_acc, 4),
        "short_stay_f1": round(short_f1, 4) if not np.isnan(short_f1) else np.nan,
        "rare_room_recall": round(compute_rare_room_recall(yt_seen, yp_seen, fold_data["y_tr"], aids), 4),
        "jump_rate": round(compute_trajectory_jump_rate(preds_all, fold_data["ts_sec_te"]), 4),
    }


def run_paired_significance(v_new: np.ndarray, v_base: np.ndarray) -> dict:
    """Paired t-test and Wilcoxon Signed-Rank Test across matched (fold, seed) pairs."""
    diff = v_new - v_base
    t_stat, t_p = stats.ttest_rel(v_new, v_base)
    try:
        w_stat, w_p = stats.wilcoxon(v_new, v_base)
    except ValueError:
        w_stat, w_p = 0.0, 1.0
    return {
        "mean_diff": round(float(np.mean(diff)), 4),
        "std_diff": round(float(np.std(diff, ddof=1)), 4),
        "paired_t": round(float(t_stat), 3),
        "paired_t_p": float(t_p),
        "wilcoxon_W": round(float(w_stat), 1),
        "wilcoxon_p": float(w_p),
        "wins": int(np.sum(diff > 0)),
        "n_pairs": int(len(diff)),
    }
