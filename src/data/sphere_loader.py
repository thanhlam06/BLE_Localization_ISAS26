from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

GATEWAYS = ["bedroom", "kitchen", "living", "stairs"]
N_GW = len(GATEWAYS)
RSSI_FILL = -110.0
SEQ_LEN = 10


def aggregate_sphere_raw_to_1s(repo_dir: Path) -> tuple:
    """Aggregate raw SPHERE BLE-only packets (dropping accelerometer columns) to 1s frames."""
    cal_files = sorted((repo_dir / "data" / "calibration").glob("*.csv"))
    test_file = repo_dir / "data" / "test" / "freeliving.csv"

    cal_dfs = []
    for f in cal_files:
        d = pd.read_csv(f, usecols=["timestamp", "rssi", "gateway", "true_room"])
        d["session_id"] = f.stem
        cal_dfs.append(d)
    raw_cal = pd.concat(cal_dfs, ignore_index=True).dropna(subset=["timestamp", "rssi", "gateway", "true_room"])
    raw_test = pd.read_csv(test_file, usecols=["timestamp", "rssi", "gateway", "true_room"]).dropna(
        subset=["timestamp", "rssi", "gateway", "true_room"]
    )
    raw_test["session_id"] = "freeliving"

    def _agg(df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        work["gateway"] = work["gateway"].astype(str).str.strip().str.lower()
        work["true_room"] = work["true_room"].astype(str).str.strip().str.lower()
        work["ts_dt"] = pd.to_datetime(work["timestamp"], errors="coerce")
        work.dropna(subset=["ts_dt"], inplace=True)
        work["ts_sec"] = work["ts_dt"].dt.floor("s")
        rm = work.groupby(["session_id", "ts_sec"])["true_room"].agg(lambda s: s.value_counts().index[0]).reset_index()
        piv = work.groupby(["session_id", "ts_sec", "gateway"])["rssi"].mean().unstack("gateway").reindex(columns=GATEWAYS).reset_index()
        piv.columns.name = None
        return piv.merge(rm, on=["session_id", "ts_sec"], how="inner").sort_values(["session_id", "ts_sec"]).reset_index(drop=True)

    return _agg(raw_cal), _agg(raw_test)


def load_sphere_causal_windows(cal_1s: pd.DataFrame, test_1s: pd.DataFrame, input_mode: str = "concat") -> dict:
    """Build strictly session-isolated causal 10s windows with train-only RSSI scaling."""
    def _build(df: pd.DataFrame):
        work = df.copy()
        work["ts_dt"] = pd.to_datetime(work["ts_sec"])
        work["ts_int"] = work["ts_dt"].astype("datetime64[s]").astype("int64")
        X_l, y_l, s_l, t_l, b_l = [], [], [], [], []
        for sid, grp in work.groupby("session_id", sort=True):
            grp = grp.sort_values("ts_dt").reset_index(drop=True)
            rssi = grp[GATEWAYS].fillna(RSSI_FILL).values.astype(np.float32)
            mask = (rssi > RSSI_FILL + 0.5).astype(np.float32)
            X_1s = rssi if input_mode == "raw" else (mask if input_mode == "mask" else np.hstack([rssi, mask]))

            is_b = np.zeros(len(grp), dtype=bool)
            for k in range(-3, 4):
                is_b |= (grp["true_room"] != grp["true_room"].shift(k)).fillna(False).values

            N, F = X_1s.shape
            X_seq = np.empty((N, SEQ_LEN, F), dtype=np.float32)
            for i in range(N):
                st = max(0, i - SEQ_LEN + 1)
                w = X_1s[st : i + 1]
                if len(w) < SEQ_LEN:
                    w = np.vstack([np.tile(w[0], (SEQ_LEN - len(w), 1)), w])
                X_seq[i] = w

            X_l.append(X_seq); y_l.append(grp["true_room"].values)
            s_l.append(np.full(N, sid)); t_l.append(grp["ts_int"].values); b_l.append(is_b)
        return np.concatenate(X_l), np.concatenate(y_l), np.concatenate(s_l), np.concatenate(t_l), np.concatenate(b_l)

    X_tr, y_tr_s, sid_tr, ts_tr, _ = _build(cal_1s)
    X_te, y_te_s, _, ts_te, bound_te = _build(test_1s)
    le = LabelEncoder().fit(sorted(set(y_tr_s)))
    y_tr, y_te = le.transform(y_tr_s).astype(np.int64), le.transform(y_te_s).astype(np.int64)

    X_tr_s, X_te_s = X_tr.copy(), X_te.copy()
    if input_mode == "raw":
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr.reshape(-1, N_GW)).reshape(X_tr.shape)
        X_te_s = sc.transform(X_te.reshape(-1, N_GW)).reshape(X_te.shape)
    elif input_mode == "concat":
        sc = StandardScaler()
        X_tr_s[:, :, :N_GW] = sc.fit_transform(X_tr[:, :, :N_GW].reshape(-1, N_GW)).reshape(len(X_tr), SEQ_LEN, N_GW)
        X_te_s[:, :, :N_GW] = sc.transform(X_te[:, :, :N_GW].reshape(-1, N_GW)).reshape(len(X_te), SEQ_LEN, N_GW)

    return {
        "X_tr": X_tr_s.astype(np.float32), "y_tr": y_tr, "sid_tr": sid_tr, "ts_tr": ts_tr,
        "X_te": X_te_s.astype(np.float32), "y_te": y_te, "ts_te": ts_te, "bound_te": bound_te,
        "le": le, "num_classes": len(le.classes_),
    }
