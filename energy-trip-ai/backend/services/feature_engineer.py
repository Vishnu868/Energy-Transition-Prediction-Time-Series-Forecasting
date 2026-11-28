"""Breaker-relative features for the trip classifier and the forecaster input.

All power features are divided by P_max = V * I_breaker, so the classifier learns the
*margin to the breaker limit* and can be reused for other breaker ratings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["p", "mean_10", "max_10", "std_10", "mean_60", "diff_1", "cusum", "frac_warn_30",
            "hour_sin", "hour_cos"]


def engineer(df: pd.DataFrame, p_max: float, warn_ratio: float = 0.8, cusum_k: float = 0.05) -> pd.DataFrame:
    p = df["power"].astype(float) / p_max
    f = pd.DataFrame(index=df.index)
    f["p"] = p
    f["mean_10"] = p.rolling(10, min_periods=1).mean()
    f["max_10"] = p.rolling(10, min_periods=1).max()
    f["std_10"] = p.rolling(10, min_periods=2).std().fillna(0)
    f["mean_60"] = p.rolling(60, min_periods=1).mean()
    f["diff_1"] = p.diff().fillna(0)
    # one-sided CUSUM of upward deviations from the 60-minute mean (detects sustained load build-up)
    dev = (p - f["mean_60"] - cusum_k).values
    s = np.zeros(len(dev))
    for i in range(1, len(dev)):
        s[i] = max(0.0, s[i - 1] + dev[i])
    f["cusum"] = np.minimum(s, 5.0)
    f["frac_warn_30"] = (p > warn_ratio).astype(float).rolling(30, min_periods=1).mean()
    hour = df.index.hour + df.index.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return f.astype("float32")


def forecaster_inputs(df: pd.DataFrame, p_ref: float) -> np.ndarray:
    hour = df.index.hour + df.index.minute / 60
    return np.stack([df["power"].values / p_ref, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)],
                    axis=1).astype("float32")


def windows(arr: np.ndarray, ends: np.ndarray, seq_len: int) -> np.ndarray:
    """Stack arr[e-seq_len+1 .. e] for every end position e -> (len(ends), seq_len, F)."""
    idx = ends[:, None] + np.arange(-seq_len + 1, 1)[None, :]
    return arr[idx]


def valid_ends(df: pd.DataFrame, seq_len: int, horizon: int) -> np.ndarray:
    """End positions whose input window and label horizon lie on a gap-free 1-minute grid."""
    t = df.index.values.astype("datetime64[m]").astype(np.int64)
    ok = np.isfinite(df["power"].values)
    n = len(df)
    e = np.arange(seq_len - 1, n - horizon)
    contiguous = (t[e + horizon] - t[e - seq_len + 1]) == (seq_len - 1 + horizon)
    return e[contiguous & ok[e]]


def adf_diagnostic(power: pd.Series, max_n: int = 2000) -> dict:
    from statsmodels.tsa.stattools import adfuller
    import warnings
    x = power.values[-max_n:]
    if len(x) < 50 or np.std(x) == 0:
        return {"statistic": None, "p_value": None, "stationary": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, *_ = adfuller(x, autolag="AIC")
    return {"statistic": float(stat), "p_value": float(p), "stationary": bool(p < 0.05)}
