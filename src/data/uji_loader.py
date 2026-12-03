from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

WAP_COLS = [f"WAP{i:03d}" for i in range(1, 521)]
RSSI_FILL = -110.0


def load_uji_split(uji_dir: Path, task_name: str = "task_a", input_mode: str = "concat1040") -> dict:
    """
    Load UJIIndoorLoc with zero leakage:
      - task_a: Official IPIN 2015 split (BuildingID*5 + Floor, 13 classes).
      - task_b: Global Chronological 80/20 split by TIMESTAMP inside trainingData.csv
                (203 aligned rooms; official validationData.csv has SPACEID=0 on 100% of rows).
    """
    tr_df = pd.read_csv(uji_dir / "trainingData.csv")
    va_df = pd.read_csv(uji_dir / "validationData.csv")

    if task_name == "task_a":
        df_train, df_test = tr_df, va_df
        y_tr_s = (df_train["BUILDINGID"].astype(int) * 5 + df_train["FLOOR"].astype(int)).astype(str).values
        y_te_s = (df_test["BUILDINGID"].astype(int) * 5 + df_test["FLOOR"].astype(int)).astype(str).values
    elif task_name == "task_b":
        tr_s = tr_df.sort_values("TIMESTAMP").reset_index(drop=True)
        cut = int(0.8 * len(tr_s))
        df_train, df_test = tr_s.iloc[:cut].reset_index(drop=True), tr_s.iloc[cut:].reset_index(drop=True)
        y_tr_s = (df_train["BUILDINGID"].astype(str) + "_" + df_train["FLOOR"].astype(str) + "_" + df_train["SPACEID"].astype(str)).values
        y_te_s = (df_test["BUILDINGID"].astype(str) + "_" + df_test["FLOOR"].astype(str) + "_" + df_test["SPACEID"].astype(str)).values
    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    def _feat(df: pd.DataFrame):
        raw = df[WAP_COLS].values.astype(np.float32)
        mask = (raw != 100.0).astype(np.float32)
        rssi = np.where(raw == 100.0, RSSI_FILL, raw).astype(np.float32)
        return rssi, mask

    rssi_tr, mask_tr = _feat(df_train)
    rssi_te, mask_te = _feat(df_test)

    sc = StandardScaler()
    rssi_tr_s = sc.fit_transform(rssi_tr).astype(np.float32)
    rssi_te_s = sc.transform(rssi_te).astype(np.float32)

    if input_mode == "raw520":
        X_tr, X_te = rssi_tr_s, rssi_te_s
    elif input_mode == "mask520":
        X_tr, X_te = mask_tr, mask_te
    elif input_mode == "concat1040":
        X_tr, X_te = np.hstack([rssi_tr_s, mask_tr]), np.hstack([rssi_te_s, mask_te])
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    le = LabelEncoder().fit(sorted(set(y_tr_s)))
    y_tr = le.transform(y_tr_s).astype(np.int64)
    seen = np.isin(y_te_s, le.classes_)
    y_te_full = np.full(len(y_te_s), -1, dtype=np.int64)
    y_te_full[seen] = le.transform(y_te_s[seen])
    aligned = sorted(set(y_te_full[seen].tolist()))

    return {
        "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te,
        "y_te_full": y_te_full, "seen_te": seen, "aligned_ids": aligned,
        "num_classes": len(le.classes_), "n_aligned": len(aligned),
    }
