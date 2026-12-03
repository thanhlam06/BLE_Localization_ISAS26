from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def ci_95_mean(arr: np.ndarray) -> tuple:
    n = len(arr)
    if n < 2:
        m = float(np.mean(arr)) if n == 1 else np.nan
        return m, np.nan, np.nan
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1))
    margin = stats.t.ppf(0.975, df=n - 1) * s / np.sqrt(n)
    return m, m - margin, m + margin


def cramers_v(contingency: np.ndarray) -> tuple:
    chi2, p, dof, _ = stats.chi2_contingency(contingency)
    n = contingency.sum()
    min_dim = min(contingency.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if (n > 0 and min_dim > 0) else 0.0
    return float(chi2), int(dof), float(p), float(v)


def compute_visits(df_1s: pd.DataFrame, max_gap_sec: float = 5.0) -> pd.DataFrame:
    df_s = df_1s.sort_values("ts_dt").reset_index(drop=True)
    dt_diff = df_s["ts_dt"].diff().dt.total_seconds().fillna(1.0)
    new_visit = (
        (df_s["room"] != df_s["room"].shift(1))
        | (df_s["date"] != df_s["date"].shift(1))
        | (dt_diff > max_gap_sec)
    )
    df_s["visit_id"] = new_visit.cumsum()
    return (
        df_s.groupby(["visit_id", "date", "room"])
        .agg(
            n_seconds=("timestamp_second", "count"),
            start_ts=("timestamp_second", "first"),
            end_ts=("timestamp_second", "last"),
        )
        .reset_index()
    )


def run_xstk_audit(full_csv: Path, cap8_csv: Path, out_dir: Path, rssi_fill: float = -110.0) -> dict:
    """Run descriptive & inferential XSTK audit (Shapiro-Wilk, Levene, Kruskal-Wallis, Chi2, VIF, PCA)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_full = pd.read_csv(full_csv)
    raw_cap8 = pd.read_csv(cap8_csv)

    raw_full["date"] = raw_full["timestamp_second"].astype(str).str[:10]
    raw_cap8["date"] = raw_cap8["timestamp_second"].astype(str).str[:10]

    beacons_sorted = sorted(raw_full["mac_address"].unique())
    beacon_map = {mac: f"B{i+1:02d}" for i, mac in enumerate(beacons_sorted)}
    raw_full["beacon_id"] = raw_full["mac_address"].map(beacon_map)
    raw_cap8["beacon_id"] = raw_cap8["mac_address"].map(beacon_map)
    beacon_cols = [f"B{i+1:02d}" for i in range(len(beacons_sorted))]

    pivot_cap8 = (
        raw_cap8.groupby(["timestamp_second", "room", "date", "beacon_id"])["RSSI"]
        .mean()
        .unstack("beacon_id")
        .reindex(columns=beacon_cols)
        .reset_index()
    )
    pivot_cap8.columns.name = None

    pkt_full = (
        raw_full.groupby(["timestamp_second", "room", "date"])
        .agg(n_packets_full=("RSSI", "count"), n_active_beacons=("beacon_id", "nunique"))
        .reset_index()
    )
    pkt_cap8 = (
        raw_cap8.groupby(["timestamp_second", "room", "date"])
        .agg(n_packets_cap8=("RSSI", "count"), rssi_obs_mean_cap8=("RSSI", "mean"))
        .reset_index()
    )
    df_1s = pivot_cap8.merge(pkt_full, on=["timestamp_second", "room", "date"], how="left")
    df_1s = df_1s.merge(pkt_cap8, on=["timestamp_second", "room", "date"], how="left")
    df_1s["ts_dt"] = pd.to_datetime(df_1s["timestamp_second"])
    df_1s = df_1s.sort_values("ts_dt").reset_index(drop=True)

    visits = compute_visits(df_1s)
    visits.to_csv(out_dir / "01_visit_level_support.csv", index=False)

    day_groups = [g["rssi_obs_mean_cap8"].dropna().values for _, g in df_1s.groupby("date")]
    lev_stat, lev_p = stats.levene(*day_groups)
    kw_stat, kw_p = stats.kruskal(*day_groups)
    chi2_rd, dof_rd, p_rd, v_rd = cramers_v(pd.crosstab(df_1s["room"], df_1s["date"]).values)

    X_imp = df_1s[beacon_cols].fillna(rssi_fill).values
    X_std = StandardScaler().fit_transform(X_imp)
    corr_mat = np.corrcoef(X_std, rowvar=False)
    vifs = np.diag(np.linalg.pinv(corr_mat))
    pca = PCA().fit(X_std)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    summary = {
        "full_packets": int(len(raw_full)),
        "cap8_packets": int(len(raw_cap8)),
        "n_beacons": len(beacons_sorted),
        "n_rooms": int(df_1s["room"].nunique()),
        "n_1s_frames": int(len(df_1s)),
        "total_visits": int(len(visits)),
        "visit_median_sec": float(visits["n_seconds"].median()),
        "levene_stat": float(lev_stat),
        "levene_p": float(lev_p),
        "kruskal_day_stat": float(kw_stat),
        "kruskal_day_p": float(kw_p),
        "chisq_room_day": chi2_rd,
        "cramers_v_room_day": v_rd,
        "max_vif": float(np.max(vifs)),
        "mean_vif": float(np.mean(vifs)),
        "pca_n_comp_90pct": int(np.searchsorted(cum_var, 0.90) + 1),
        "pca_n_comp_95pct": int(np.searchsorted(cum_var, 0.95) + 1),
    }
    with open(out_dir / "stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
