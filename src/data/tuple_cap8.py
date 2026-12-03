import numpy as np
import pandas as pd


def apply_tuple_cap8(df: pd.DataFrame, max_cap: int = 8) -> pd.DataFrame:
    """
    Apply the Tuple-Cap8 protocol to suppress packet-rate cross-day drift (-25.2% CMI).
    Uniformly retains at most `max_cap` packets per (timestamp_second, mac_address, room) tuple.
    """
    work = df.copy()
    work["timestamp_dt"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values(by=["timestamp_dt"]).reset_index(drop=True)

    keep_indices = []
    for _, grp_idx in work.groupby(["timestamp_second", "mac_address", "room"], sort=False).indices.items():
        n = len(grp_idx)
        if n <= max_cap:
            keep_indices.append(grp_idx)
        else:
            sel = np.linspace(0, n - 1, max_cap).astype(int)
            keep_indices.append(grp_idx[sel])

    if keep_indices:
        all_idx = np.sort(np.concatenate(keep_indices))
        capped = work.iloc[all_idx].reset_index(drop=True)
    else:
        capped = work.iloc[0:0].copy()

    if "timestamp_dt" in capped.columns:
        capped = capped.drop(columns=["timestamp_dt"])
    return capped
