"""End-to-end CLI runner for ISAS 2026 Phase 1-4 LODO Ablation & CPU Edge Benchmark."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import json
import random
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.special import softmax
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.isas_loader import ALL_DAYS, load_isas_1s_dataframe, build_isas_daily_sequences, prepare_isas_lodo_fold
from src.models.rcl_net import RobustCausalLocNet
from src.models.dual_scale_gru import DualScaleCausalLocNet
from src.losses.sce_loss import FlexibleLocLoss
from src.losses.oof_committee import get_oof_sample_weights
from src.utils.metrics import evaluate_lodo_predictions, run_paired_significance
from src.utils.edge_benchmark import benchmark_model_cpu_edge


ABLATION_SPECS = [
    {"experiment_id": "Abl_0_Raw23_CE", "arch": "rcl", "input_mode": "raw23", "oof_mode": "none", "wce": False, "rce": False, "clip": False},
    {"experiment_id": "Abl_1_Plus_WCE", "arch": "rcl", "input_mode": "raw23", "oof_mode": "none", "wce": True, "rce": False, "clip": False},
    {"experiment_id": "Abl_2_Plus_SCE", "arch": "rcl", "input_mode": "raw23", "oof_mode": "none", "wce": True, "rce": True, "clip": False},
    {"experiment_id": "Abl_3_Plus_LogitClip", "arch": "rcl", "input_mode": "raw23", "oof_mode": "none", "wce": True, "rce": True, "clip": True},
    {"experiment_id": "P1_A_Raw23", "arch": "rcl", "input_mode": "raw23", "oof_mode": "xgb_global", "wce": True, "rce": True, "clip": True},
    {"experiment_id": "P1_C_Concat46", "arch": "rcl", "input_mode": "concat46", "oof_mode": "xgb_global", "wce": True, "rce": True, "clip": True},
    {"experiment_id": "P2_C_OOF_BiGRU", "arch": "dual_scale", "input_mode": "concat46", "oof_mode": "bigru_classcond", "wce": True, "rce": True, "clip": True},
]


def _build_model(spec: dict, input_dim: int, num_classes: int) -> nn.Module:
    clip_m = 10.0 if spec["clip"] else 0.0
    if spec["arch"] == "rcl":
        return RobustCausalLocNet(input_dim=input_dim, hidden_dim=128, num_layers=2, num_classes=num_classes, dropout=0.25, logit_clip_M=clip_m)
    return DualScaleCausalLocNet(input_dim=input_dim, short_hidden=64, long_hidden=96, num_layers=2, num_classes=num_classes, dropout=0.25, logit_clip_M=clip_m)


def _worker_train(task: dict) -> dict:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    torch.set_num_threads(2)
    spec, td, seed, epochs = task["spec"], task["test_day"], task["seed"], task["epochs"]
    cap8_csv, pred_dir, cache_dir = Path(task["cap8_csv"]), Path(task["pred_dir"]), Path(task["cache_dir"])

    t0 = time.time()
    df_1s = load_isas_1s_dataframe(cap8_csv)
    daily = build_isas_daily_sequences(df_1s, input_mode=spec["input_mode"])
    fd = prepare_isas_lodo_fold(daily, test_day=td, input_mode=spec["input_mode"])

    X_tr, y_tr, X_te, K = fd["X_tr"], fd["y_tr"], fd["X_te"], fd["num_classes"]
    sw = get_oof_sample_weights(fd, spec["oof_mode"], spec["input_mode"], cache_dir=cache_dir, seed=42)
    cw = torch.tensor(compute_class_weight("balanced", classes=np.arange(K), y=y_tr), dtype=torch.float32) if spec["wce"] else None

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = _build_model(spec, input_dim=X_tr.shape[-1], num_classes=K)
    crit = FlexibleLocLoss(num_classes=K, use_class_weights=spec["wce"], use_rce=spec["rce"], alpha=0.1, beta=1.0, class_weights=cw)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    g_dl = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(sw)),
                           batch_size=128, shuffle=True, generator=g_dl, pin_memory=False)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te)), batch_size=512, shuffle=False)

    for _ in range(epochs):
        model.train()
        for bx, by, bw in tr_loader:
            opt.zero_grad()
            loss = crit(model(bx), by, sample_weights=bw if spec["oof_mode"] != "none" else None)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits = np.concatenate([model(bx).numpy() for (bx,) in te_loader], axis=0).astype(np.float32)
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{spec['experiment_id']}_{td}_s{seed}_logits.npy", logits)

    m = evaluate_lodo_predictions(softmax(logits, axis=1), fd)
    m.update({"experiment_id": spec["experiment_id"], "fold": td, "seed": seed, "n_params": model.count_parameters(), "elapsed_sec": round(time.time() - t0, 1)})
    return m


def main():
    parser = argparse.ArgumentParser(description="Run ISAS 2026 Phase 1-4 LODO Ablation & Edge Benchmark.")
    parser.add_argument("--cap8-csv", type=Path, default=REPO_ROOT / "data" / "isas2026" / "tuple_cap8_labeled_ble.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "isas")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--edge-only", action="store_true", help="Only run CPU single-thread FP32/INT8 edge benchmark.")
    args = parser.parse_args()

    if args.edge_only:
        b4 = benchmark_model_cpu_edge(RobustCausalLocNet(input_dim=23, num_classes=21), (1, 10, 23))
        b7 = benchmark_model_cpu_edge(DualScaleCausalLocNet(input_dim=46, num_classes=21), (1, 10, 46))
        print(json.dumps({"Abl_4_Baseline_RCLNet": b4, "Abl_7_DualScale_RCLv2": b7}, indent=2))
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = args.out_dir / "all_runs.csv"
    pred_dir = REPO_ROOT / "results" / "predictions"
    cache_dir = REPO_ROOT / "results" / "oof_cache"

    # Pre-build OOF caches sequentially
    df_1s = load_isas_1s_dataframe(args.cap8_csv)
    for imode, omode in [("raw23", "xgb_global"), ("concat46", "xgb_global"), ("concat46", "bigru_classcond")]:
        daily = build_isas_daily_sequences(df_1s, input_mode=imode)
        for td in ALL_DAYS:
            fd = prepare_isas_lodo_fold(daily, td, input_mode=imode)
            get_oof_sample_weights(fd, omode, imode, cache_dir=cache_dir, seed=42)

    done = set()
    if runs_csv.exists():
        df_old = pd.read_csv(runs_csv)
        done = set(zip(df_old["experiment_id"].astype(str), df_old["fold"].astype(str), df_old["seed"].astype(int)))

    tasks = [
        {"spec": sp, "test_day": td, "seed": s, "epochs": args.epochs, "cap8_csv": str(args.cap8_csv), "pred_dir": str(pred_dir), "cache_dir": str(cache_dir)}
        for sp in ABLATION_SPECS for s in args.seeds for td in ALL_DAYS
        if (sp["experiment_id"], td, int(s)) not in done
    ]
    print(f"Launching {len(tasks)} runs across {args.workers} CPU workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_train, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            pd.DataFrame([row]).to_csv(runs_csv, mode="a" if runs_csv.exists() else "w", header=not runs_csv.exists(), index=False)
            print(f"[{idx}/{len(tasks)}] {row['experiment_id']} {row['fold']} s={row['seed']} -> StrictF1={row['closed_macro_f1']:.4f}", flush=True)

    df = pd.read_csv(runs_csv)
    print("\nSummary (Strict Macro-F1):")
    print(df.groupby("experiment_id")[["closed_macro_f1", "closed_bal_acc", "overall_acc"]].mean().round(4))


if __name__ == "__main__":
    main()
