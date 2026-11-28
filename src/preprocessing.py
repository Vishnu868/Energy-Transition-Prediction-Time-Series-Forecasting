"""Chronological splitting, train-only scaling and stationarity / autocorrelation analysis."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def chrono_split(s: pd.Series, train_ratio: float = 0.8):
    """First ``train_ratio`` of the series for training, the rest for testing (no shuffling)."""
    n = int(len(s) * train_ratio)
    return s.iloc[:n], s.iloc[n:]


class MinMax:
    """x' = (x - min) / (max - min), with min/max estimated on the training data only."""

    def fit(self, x):
        x = np.asarray(x, float)
        self.lo, self.hi = float(np.min(x)), float(np.max(x))
        return self

    def transform(self, x):
        return (np.asarray(x, float) - self.lo) / (self.hi - self.lo)

    def inverse(self, x):
        return np.asarray(x, float) * (self.hi - self.lo) + self.lo

    def state(self):
        return {"lo": self.lo, "hi": self.hi}


def stationarity_tests(x, max_n: int | None = 20000) -> dict:
    """ADF (H0: unit root) and KPSS (H0: level-stationary) on a series.

    Very long series are truncated to the last ``max_n`` points to keep ADF lag search fast.
    """
    x = np.asarray(x, float)
    if max_n and len(x) > max_n:
        x = x[-max_n:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # KPSS warns when p is outside its lookup table
        adf_stat, adf_p, adf_lags, *_ = adfuller(x, autolag="AIC")
        kpss_stat, kpss_p, kpss_lags, _ = kpss(x, regression="c", nlags="auto")
    return {
        "n": int(len(x)),
        "ADF": {"statistic": float(adf_stat), "p_value": float(adf_p), "lags": int(adf_lags),
                "stationary": bool(adf_p < 0.05)},
        "KPSS": {"statistic": float(kpss_stat), "p_value": float(kpss_p), "lags": int(kpss_lags),
                 "stationary": bool(kpss_p > 0.05)},
    }


def stationarity_report(train: pd.Series) -> dict:
    """Tests on the level, the first difference and the daily (lag-24) seasonal difference."""
    x = train.values
    return {
        "level": stationarity_tests(x),
        "diff_1": stationarity_tests(np.diff(x)),
        "seasonal_diff_24": stationarity_tests(x[24:] - x[:-24]),
    }


def acf_pacf(x, nlags: int = 72):
    x = np.asarray(x, float)
    return acf(x, nlags=nlags, fft=True), pacf(x, nlags=nlags, method="ywm")
