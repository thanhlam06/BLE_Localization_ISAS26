import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from src.models.dual_scale_gru import OfflineBiGRUCommittee


def probs_to_weights_global(oof_probs: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Global OOF thresholds (0.55 / 0.20) -> {1.00, 0.85, 0.50}."""
    p_true = oof_probs[np.arange(len(y_train)), y_train]
    return np.where(p_true >= 0.55, 1.00, np.where(p_true >= 0.20, 0.85, 0.50)).astype(np.float32)


def probs_to_weights_class_conditional(oof_probs: np.ndarray, y_train: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Class-Conditional Thresholding: compares P_oof(y_i) against each class c's own mean
    OOF probability P_bar_c on training folds so rare/short-stay rooms are not over-penalized.
    """
    p_true = oof_probs[np.arange(len(y_train)), y_train]
    weights = np.ones(len(y_train), dtype=np.float32)
    for c in range(num_classes):
        m = y_train == c
        if not np.any(m):
            continue
        p_bar = float(np.mean(p_true[m]))
        weights[m] = np.where(p_true[m] >= 0.90 * p_bar, 1.00, np.where(p_true[m] >= 0.40 * p_bar, 0.85, 0.50))
    return weights.astype(np.float32)


def compute_xgb_oof_probs(X_anchor: np.ndarray, y_train: np.ndarray, num_classes: int, seed: int = 42) -> np.ndarray:
    n_samples = len(y_train)
    oof_probs = np.zeros((n_samples, num_classes), dtype=np.float32)
    uniq, counts = np.unique(y_train, return_counts=True)
    valid_mask = ~np.isin(y_train, uniq[counts < 2])
    n_splits = max(2, min(5, int(np.min(counts[counts >= 2]))))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    valid_idx = np.where(valid_mask)[0]
    for tr_i, va_i in skf.split(X_anchor[valid_idx], y_train[valid_idx]):
        g_tr, g_va = valid_idx[tr_i], valid_idx[va_i]
        loc_le = LabelEncoder()
        y_loc = loc_le.fit_transform(y_train[g_tr])
        clf = XGBClassifier(
            max_depth=3, n_estimators=100, learning_rate=0.05,
            tree_method="hist", eval_metric="mlogloss", n_jobs=1, random_state=seed, verbosity=0,
        )
        clf.fit(X_anchor[g_tr], y_loc)
        probs = clf.predict_proba(X_anchor[g_va])
        for lc, gc in enumerate(loc_le.classes_):
            oof_probs[g_va, gc] = probs[:, lc]

    row_s = oof_probs.sum(axis=1, keepdims=True)
    zero_r = row_s[:, 0] <= 1e-7
    if np.any(zero_r):
        for idx in np.where(zero_r)[0]:
            oof_probs[idx, y_train[idx]] = 1.0
        row_s = oof_probs.sum(axis=1, keepdims=True)
    return oof_probs / np.maximum(row_s, 1e-7)


def compute_bigru_oof_probs(
    X_tr: np.ndarray, y_train: np.ndarray, num_classes: int, seed: int = 42, epochs: int = 18
) -> np.ndarray:
    """Offline 2-layer Bi-GRU 3-fold stratified OOF committee (strictly training folds only)."""
    torch.set_num_threads(2)
    n_samples = len(y_train)
    oof_probs = np.zeros((n_samples, num_classes), dtype=np.float32)
    uniq, counts = np.unique(y_train, return_counts=True)
    valid_mask = ~np.isin(y_train, uniq[counts < 3])
    valid_idx = np.where(valid_mask)[0]

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for fi, (tr_i, va_i) in enumerate(skf.split(X_tr[valid_idx], y_train[valid_idx])):
        g_tr, g_va = valid_idx[tr_i], valid_idx[va_i]
        torch.manual_seed(seed + fi)
        np.random.seed(seed + fi)

        cw_present = np.unique(y_train[g_tr])
        cw_vals = np.ones(num_classes, dtype=np.float32)
        cw_vals[cw_present] = np.sqrt(compute_class_weight("balanced", classes=cw_present, y=y_train[g_tr])).astype(np.float32)

        model = OfflineBiGRUCommittee(input_dim=X_tr.shape[-1], num_classes=num_classes, hidden_dim=64, dropout=0.25)
        opt = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw_vals, dtype=torch.float32))

        g_dl = torch.Generator().manual_seed(seed + fi)
        tr_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr[g_tr]), torch.from_numpy(y_train[g_tr])),
            batch_size=256, shuffle=True, generator=g_dl, pin_memory=False,
        )
        va_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr[g_va])), batch_size=512, shuffle=False)

        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            oof_probs[g_va] = np.concatenate([F.softmax(model(bx), dim=1).numpy() for (bx,) in va_loader], axis=0)

    row_s = oof_probs.sum(axis=1, keepdims=True)
    zero_r = row_s[:, 0] <= 1e-7
    if np.any(zero_r):
        for idx in np.where(zero_r)[0]:
            oof_probs[idx, y_train[idx]] = 1.0
        row_s = oof_probs.sum(axis=1, keepdims=True)
    return oof_probs / np.maximum(row_s, 1e-7)


def get_oof_sample_weights(
    fold_data: dict, oof_mode: str, input_mode: str, cache_dir: Path, seed: int = 42
) -> np.ndarray:
    """Compute or load cached OOF sample weights strictly on training folds."""
    y_tr = fold_data["y_tr"]
    K = fold_data["num_classes"]
    if oof_mode == "none":
        return np.ones(len(y_tr), dtype=np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = fold_data["test_day"]

    if oof_mode in ("xgb_global", "xgb_classcond"):
        cpath = cache_dir / f"oof_probs_xgb_{input_mode}_{tag}.npy"
        oof = np.load(cpath) if cpath.exists() else compute_xgb_oof_probs(fold_data["X_tr"][:, -1, :], y_tr, K, seed=seed)
        if not cpath.exists():
            np.save(cpath, oof)
        return probs_to_weights_global(oof, y_tr) if oof_mode == "xgb_global" else probs_to_weights_class_conditional(oof, y_tr, K)

    if oof_mode == "bigru_classcond":
        cpath = cache_dir / f"oof_probs_bigru_{input_mode}_{tag}.npy"
        oof = np.load(cpath) if cpath.exists() else compute_bigru_oof_probs(fold_data["X_tr"], y_tr, K, seed=seed)
        if not cpath.exists():
            np.save(cpath, oof)
        return probs_to_weights_class_conditional(oof, y_tr, K)

    raise ValueError(f"Unknown oof_mode: {oof_mode}")
