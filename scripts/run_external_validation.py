"""CLI runner for external cross-domain validation on SPHERE BLE & UJIIndoorLoc 520-WAP Wi-Fi."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.sphere_loader import aggregate_sphere_raw_to_1s, load_sphere_causal_windows
from src.data.uji_loader import load_uji_split
from src.models.dual_scale_gru import DualScaleCausalLocNet
from src.models.uji_mlp import CompactFingerprintMLP
from src.losses.sce_loss import FlexibleLocLoss
from src.postproc.causal_hmm import estimate_transition_matrix, apply_causal_forward_filter
from src.utils.metrics import compute_trajectory_jump_rate


def run_sphere_demo(sphere_repo: Path, seeds: list, epochs: int):
    torch.set_num_threads(2)
    cal_1s, test_1s = aggregate_sphere_raw_to_1s(sphere_repo)
    d = load_sphere_causal_windows(cal_1s, test_1s, input_mode="concat")
    T_cal = estimate_transition_matrix(d["y_tr"], d["sid_tr"], d["ts_tr"], d["num_classes"])

    for s in seeds:
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        model = DualScaleCausalLocNet(input_dim=d["X_tr"].shape[-1], short_hidden=64, long_hidden=96, num_layers=2, num_classes=d["num_classes"], logit_clip_M=10.0)
        cw = torch.tensor(compute_class_weight("balanced", classes=np.arange(d["num_classes"]), y=d["y_tr"]), dtype=torch.float32)
        crit = FlexibleLocLoss(num_classes=d["num_classes"], use_class_weights=True, use_rce=True, class_weights=cw)
        opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        dl = DataLoader(TensorDataset(torch.from_numpy(d["X_tr"]), torch.from_numpy(d["y_tr"])), batch_size=128, shuffle=True)
        for _ in range(epochs):
            model.train()
            for bx, by in dl:
                opt.zero_grad(); crit(model(bx), by).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            lg = model(torch.from_numpy(d["X_te"])).numpy()
        p_raw = np.argmax(lg, axis=1)
        p_flt = np.argmax(apply_causal_forward_filter(lg, d["ts_te"], T_cal, gamma=1.0), axis=1)
        print(
            f"[SPHERE s={s}] Raw F1={f1_score(d['y_te'], p_raw, average='macro'):.4f} Jump={compute_trajectory_jump_rate(p_raw, d['ts_te']):.4f} | "
            f"Filtered F1={f1_score(d['y_te'], p_flt, average='macro'):.4f} Jump={compute_trajectory_jump_rate(p_flt, d['ts_te']):.4f}"
        )


def run_uji_demo(uji_dir: Path, task_name: str, seeds: list, epochs: int):
    torch.set_num_threads(2)
    d = load_uji_split(uji_dir, task_name=task_name, input_mode="concat1040")
    K = d["num_classes"]
    for s in seeds:
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        model = CompactFingerprintMLP(input_dim=d["X_tr"].shape[1], num_classes=K, logit_clip_M=10.0)
        cw = torch.tensor(compute_class_weight("balanced", classes=np.arange(K), y=d["y_tr"]), dtype=torch.float32)
        crit = FlexibleLocLoss(num_classes=K, use_class_weights=True, use_rce=True, class_weights=cw)
        opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        dl = DataLoader(TensorDataset(torch.from_numpy(d["X_tr"]), torch.from_numpy(d["y_tr"])), batch_size=256, shuffle=True)
        for _ in range(epochs):
            model.train()
            for bx, by in dl:
                opt.zero_grad(); crit(model(bx), by).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            lg = model(torch.from_numpy(d["X_te"])).numpy()
        seen = d["seen_te"]
        yt, yp = d["y_te_full"][seen], np.argmax(lg, axis=1)[seen]
        print(
            f"[UJI {task_name} s={s}] MacroF1={f1_score(yt, yp, labels=d['aligned_ids'], average='macro', zero_division=0):.4f}, "
            f"BalAcc={balanced_accuracy_score(yt, yp):.4f}, Acc={accuracy_score(yt, yp):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Run external validation on SPHERE BLE and UJIIndoorLoc Wi-Fi.")
    parser.add_argument("--benchmark", choices=["sphere", "uji_a", "uji_b", "all"], default="all")
    parser.add_argument("--sphere-repo", type=Path, default=REPO_ROOT / "data" / "sphere" / "repo")
    parser.add_argument("--uji-dir", type=Path, default=REPO_ROOT / "data" / "uji" / "UJIndoorLoc")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--epochs-sphere", type=int, default=40)
    parser.add_argument("--epochs-uji", type=int, default=35)
    args = parser.parse_args()

    if args.benchmark in ("sphere", "all"):
        run_sphere_demo(args.sphere_repo, args.seeds, args.epochs_sphere)
    if args.benchmark in ("uji_a", "all"):
        run_uji_demo(args.uji_dir, "task_a", args.seeds, args.epochs_uji)
    if args.benchmark in ("uji_b", "all"):
        run_uji_demo(args.uji_dir, "task_b", args.seeds, args.epochs_uji)


if __name__ == "__main__":
    main()
