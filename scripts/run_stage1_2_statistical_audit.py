"""CLI runner for Stage 1-2 XSTK statistical audit, Cover-Hart/Fano ceiling & CMI verification."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.xstk_audit import run_xstk_audit
from src.analysis.info_theory import (
    entropy_discrete_bits,
    mi_discrete_bits,
    cmi_discrete_bits,
    solve_fano_lower_bound,
)


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1-2 XSTK audit and CMI/DPI verification.")
    parser.add_argument("--full-csv", type=Path, default=REPO_ROOT / "data" / "isas2026" / "full_timestamp_labeled_ble.csv")
    parser.add_argument("--cap8-csv", type=Path, default=REPO_ROOT / "data" / "isas2026" / "tuple_cap8_labeled_ble.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "isas")
    args = parser.parse_args()

    print("=== Running Stage 1 XSTK Statistical Audit ===")
    s1 = run_xstk_audit(args.full_csv, args.cap8_csv, args.out_dir)
    print(json.dumps(s1, indent=2))

    print("\n=== Running Proposition 1 CMI / DPI Verification ===")
    raw = pd.read_csv(args.cap8_csv)
    raw["date"] = raw["timestamp_second"].astype(str).str[:10]
    beacons = sorted(raw["mac_address"].unique())
    bmap = {m: f"B{i+1:02d}" for i, m in enumerate(beacons)}
    raw["beacon_id"] = raw["mac_address"].map(bmap)
    bcols = [f"B{i+1:02d}" for i in range(len(beacons))]

    piv = (
        raw.groupby(["timestamp_second", "room", "date", "beacon_id"])["RSSI"]
        .mean()
        .unstack("beacon_id")
        .reindex(columns=bcols, fill_value=-110.0)
        .fillna(-110.0)
        .reset_index()
    )
    X_raw = np.round(piv[bcols].values).astype(np.int32)
    X_mask = (piv[bcols].values > -109.5).astype(np.int32)
    y = LabelEncoder().fit_transform(piv["room"].values)
    d = LabelEncoder().fit_transform(piv["date"].values)

    rows = []
    for i, b in enumerate(bcols):
        iy_r = mi_discrete_bits(X_raw[:, i], y)
        iy_m = mi_discrete_bits(X_mask[:, i], y)
        cmi_r = cmi_discrete_bits(X_raw[:, i], d, y)
        cmi_m = cmi_discrete_bits(X_mask[:, i], d, y)
        rows.append({
            "beacon": b,
            "I_raw_Y_bits": round(iy_r, 5),
            "I_mask_Y_bits": round(iy_m, 5),
            "DPI_retention_ratio": round(iy_m / max(iy_r, 1e-12), 4),
            "CMI_raw_D_given_Y_bits": round(cmi_r, 5),
            "CMI_mask_D_given_Y_bits": round(cmi_m, 5),
            "drift_reduction_pct": round(100.0 * (1.0 - cmi_m / max(cmi_r, 1e-12)), 2),
        })
    df_p1 = pd.DataFrame(rows)
    df_p1.to_csv(args.out_dir / "prop1_beacon_cmi_dpi.csv", index=False)

    hy = entropy_discrete_bits(y, miller_madow=False)
    mask_pat = np.array(["".join(map(str, r)) for r in X_mask])
    h_cond_mask = max(0.0, hy - mi_discrete_bits(mask_pat, y, miller_madow=False))
    pe_lb = solve_fano_lower_bound(h_cond_mask, len(np.unique(y)))
    print(f"H(Y)={hy:.4f} bits | Mask-1s Fano Pe* >= {pe_lb:.4f} (Ceiling <= {1-pe_lb:.4f})")
    print(f"Global DPI Retention = {df_p1['I_mask_Y_bits'].sum()/df_p1['I_raw_Y_bits'].sum():.4f}")
    print(f"Global CMI Drift Reduction = {100*(1 - df_p1['CMI_mask_D_given_Y_bits'].sum()/df_p1['CMI_raw_D_given_Y_bits'].sum()):.2f}%")


if __name__ == "__main__":
    main()
