from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

ALL_DAYS = ["2023-04-10", "2023-04-11", "2023-04-12", "2023-04-13"]
N_BEACONS = 23
BEACON_COLS = [f"B{i+1:02d}" for i in range(N_BEACONS)]
RSSI_FILL = -110.0
SEQ_LEN = 10
SHORT_STAY_ROOMS = {"515", "508", "511", "523", "520", "502", "501"}


def load_isas_1s_dataframe(csv_path: Path) -> pd.DataFrame:
    """
    Load tuple_cap8_labeled_ble.csv, map all 23 active beacons (B01..B23) deterministically,
    and aggregate to 1-second frames (mean RSSI, missing imputed at -110.0 dBm).
    """
    raw = pd.read_csv(csv_path)
    raw["date"] = raw["timestamp_second"].astype(str).str[:10]

    beacons_sorted = sorted(raw["mac_address"].unique())
    assert len(beacons_sorted) == N_BEACONS, f"Expected {N_BEACONS} beacons, got {len(beacons_sorted)}"
    beacon_map = {mac: f"B{i+1:02d}" for i, mac in enumerate(beacons_sorted)}
    raw["beacon_id"] = raw["mac_address"].map(beacon_map)

    pivot = (
        raw.groupby(["timestamp_second", "room", "date", "beacon_id"])["RSSI"]
        .mean()
        .unstack("beacon_id")
        .reindex(columns=BEACON_COLS, fill_value=RSSI_FILL)
        .fillna(RSSI_FILL)
        .reset_index()
    )
    pivot.columns.name = None
    pivot["ts_dt"] = pd.to_datetime(pivot["timestamp_second"])
    return pivot.sort_values("ts_dt").reset_index(drop=True)


def build_isas_daily_sequences(df_1s: pd.DataFrame, input_mode: str = "concat46", seq_len: int = SEQ_LEN) -> dict:
    """
    Build strictly day-isolated causal sliding windows (N, seq_len, F).
    input_mode in {'raw23', 'mask23', 'concat46'}.
    Uses exact datetime64[s] epoch seconds (compatible with pandas 2.x and 3.x).
    """
    daily = {}
    for date, grp in df_1s.groupby("date"):
        grp = grp.sort_values("ts_dt").reset_index(drop=True)
        rssi_1s = grp[BEACON_COLS].values.astype(np.float32)
        mask_1s = (rssi_1s > RSSI_FILL + 0.5).astype(np.float32)

        if input_mode == "raw23":
            X_1s = rssi_1s
        elif input_mode == "mask23":
            X_1s = mask_1s
        elif input_mode == "concat46":
            X_1s = np.hstack([rssi_1s, mask_1s])
        else:
            raise ValueError(f"Unknown input_mode: {input_mode}")

        y_1s = grp["room"].values
        ts_sec = grp["ts_dt"].astype("datetime64[s]").astype("int64").values

        is_bound = np.zeros(len(grp), dtype=bool)
        for k in range(-3, 4):
            is_bound |= (grp["room"] != grp["room"].shift(k)).fillna(False).values

        N, F = X_1s.shape
        X_seq = np.empty((N, seq_len, F), dtype=np.float32)
        for i in range(N):
            start = max(0, i - seq_len + 1)
            w = X_1s[start : i + 1]
            if len(w) < seq_len:
                w = np.vstack([np.tile(w[0], (seq_len - len(w), 1)), w])
            X_seq[i] = w

        daily[date] = {
            "X": X_seq,
            "y": y_1s,
            "ts_sec": ts_sec,
            "is_bound": is_bound,
            "is_short": np.isin(y_1s, list(SHORT_STAY_ROOMS)),
        }
    return daily


def prepare_isas_lodo_fold(daily_seqs: dict, test_day: str, input_mode: str = "concat46") -> dict:
    """
    Strictly leak-free 4-Fold LODO builder:
    - Fits LabelEncoder on ALL classes present in the 3 training days ONLY (zero peeking at test_day).
    - Fits StandardScaler strictly on training continuous RSSI channels ONLY (keeps binary mask {0, 1}).
    """
    train_days = [d for d in ALL_DAYS if d != test_day]

    X_tr = np.concatenate([daily_seqs[d]["X"] for d in train_days], axis=0)
    y_tr_str = np.concatenate([daily_seqs[d]["y"] for d in train_days], axis=0)
    day_tr = np.concatenate([np.full(len(daily_seqs[d]["y"]), d) for d in train_days], axis=0)
    ts_sec_tr = np.concatenate([daily_seqs[d]["ts_sec"] for d in train_days], axis=0)

    X_te = daily_seqs[test_day]["X"].copy()
    y_te_str = daily_seqs[test_day]["y"].copy()
    ts_sec_te = daily_seqs[test_day]["ts_sec"].copy()
    is_bound_te = daily_seqs[test_day]["is_bound"].copy()
    is_short_te = daily_seqs[test_day]["is_short"].copy()

    le = LabelEncoder().fit(sorted(set(y_tr_str)))
    y_tr_enc = le.transform(y_tr_str).astype(np.int64)
    K = len(le.classes_)

    N_tr, S, F = X_tr.shape
    N_te = len(X_te)
    X_tr_s, X_te_s = X_tr.copy(), X_te.copy()

    if input_mode == "raw23":
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr.reshape(-1, F)).reshape(N_tr, S, F)
        X_te_s = scaler.transform(X_te.reshape(-1, F)).reshape(N_te, S, F)
    elif input_mode == "concat46":
        scaler = StandardScaler()
        X_tr_s[:, :, :N_BEACONS] = scaler.fit_transform(
            X_tr[:, :, :N_BEACONS].reshape(-1, N_BEACONS)
        ).reshape(N_tr, S, N_BEACONS)
        X_te_s[:, :, :N_BEACONS] = scaler.transform(
            X_te[:, :, :N_BEACONS].reshape(-1, N_BEACONS)
        ).reshape(N_te, S, N_BEACONS)
    elif input_mode == "mask23":
        scaler = None
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    seen_mask_te = np.isin(y_te_str, le.classes_)
    y_te_enc_full = np.full(N_te, -1, dtype=np.int64)
    y_te_enc_full[seen_mask_te] = le.transform(y_te_str[seen_mask_te])
    aligned_class_ids = sorted(set(y_te_enc_full[seen_mask_te].tolist()))

    return {
        "test_day": test_day,
        "train_days": train_days,
        "X_tr": X_tr_s.astype(np.float32),
        "y_tr": y_tr_enc,
        "y_tr_str": y_tr_str,
        "day_tr": day_tr,
        "ts_sec_tr": ts_sec_tr,
        "X_te": X_te_s.astype(np.float32),
        "y_te_full": y_te_enc_full,
        "y_te_str": y_te_str,
        "seen_mask_te": seen_mask_te,
        "aligned_class_ids": aligned_class_ids,
        "ts_sec_te": ts_sec_te,
        "is_bound_te": is_bound_te,
        "is_short_te": is_short_te,
        "le": le,
        "num_classes": K,
        "scaler": scaler,
    }
