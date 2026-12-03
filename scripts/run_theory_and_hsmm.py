"""CLI runner for Phase 3 Online Causal HSMM, Temp-Scaled HMM & Energy Open-Set evaluation."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, balanced_accuracy_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.isas_loader import ALL_DAYS, load_isas_1s_dataframe, build_isas_daily_sequences, prepare_isas_lodo_fold
from src.postproc.causal_hmm import estimate_transition_matrix, apply_causal_forward_filter
from src.postproc.causal_hsmm import fit_hsmm_parameters, run_online_causal_hsmm
from src.postproc.openset import compute_openset_metrics


def main():
    parser = argparse.ArgumentParser(description="Run Online Causal HSMM / HMM & Open-Set evaluation on saved logits.")
    parser.add_argument("--cap8-csv", type=Path, default=REPO_ROOT / "data" / "isas2026" / "tuple_cap8_labeled_ble.csv")
    parser.add_argument("--pred-dir", type=Path, default=REPO_ROOT / "results" / "predictions")
    parser.add_argument("--model-id", type=str, default="P2_C_OOF_BiGRU")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202, 302, 402])
    parser.add_argument("--t-cal", type=float, default=2.0)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--d-max", type=int, default=120)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "theory_hsmm")
    args = parser.parse_args()

    df_1s = load_isas_1s_dataframe(args.cap8_csv)
    daily = build_isas_daily_sequences(df_1s, input_mode="concat46")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    ood_rows = []
    for td in ALL_DAYS:
        fd = prepare_isas_lodo_fold(daily, td, input_mode="concat46")
        T_hmm = estimate_transition_matrix(fd["y_tr"], fd["day_tr"], fd["ts_sec_tr"], fd["num_classes"])
        hsmm = fit_hsmm_parameters(fd["y_tr"], fd["day_tr"], fd["ts_sec_tr"], fd["num_classes"], d_max=args.d_max)
        seen, yt, aids = fd["seen_mask_te"], fd["y_te_full"][fd["seen_mask_te"]], fd["aligned_class_ids"]

        for s in args.seeds:
            lpath = args.pred_dir / f"{args.model_id}_{td}_s{s}_logits.npy"
            if not lpath.exists():
                raise FileNotFoundError(f"Missing saved logits: {lpath}. Run run_phase1_to_4_isas.py first.")
            lg = np.load(lpath)

            for name, pr in [
                ("Raw_Argmax", softmax(lg, axis=1)),
                ("Causal_HMM", apply_causal_forward_filter(lg, fd["ts_sec_te"], T_hmm, gamma=0.5)),
                ("Causal_HSMM", run_online_causal_hsmm(lg, fd["ts_sec_te"], hsmm, T_cal=args.t_cal, eta=args.eta)),
            ]:
                yp_strict = np.argmax(pr, axis=1)[seen]
                yp_match = np.array(aids)[np.argmax(pr[:, aids], axis=1)[seen]]
                rows.append({
                    "method": name, "fold": td, "seed": s,
                    "strict_f1": round(float(f1_score(yt, yp_strict, labels=aids, average="macro", zero_division=0)), 4),
                    "matched_f1": round(float(f1_score(yt, yp_match, labels=aids, average="macro", zero_division=0)), 4),
                    "bal_acc": round(float(balanced_accuracy_score(yt, yp_strict)), 4),
                })

            if td in ("2023-04-12", "2023-04-13"):
                om = compute_openset_metrics(lg, ~seen)
                om.update({"fold": td, "seed": s})
                ood_rows.append(om)

    df_res = pd.DataFrame(rows)
    print(df_res.groupby("method")[["strict_f1", "matched_f1", "bal_acc"]].mean().round(4))
    if ood_rows:
        print("\nOpen-Set AUROC / FPR@95:")
        print(pd.DataFrame(ood_rows).groupby("fold")[["entropy_auroc", "energy_auroc", "energy_fpr95"]].mean().round(4))


if __name__ == "__main__":
    main()
