"""Point-forecast, interval and significance metrics for time-series forecasts."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mae(y, f):
    return float(np.nanmean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.nanmean((np.asarray(y) - np.asarray(f)) ** 2)))


def mape(y, f):
    """Mean absolute percentage error in %. Undefined for y = 0, so those points are skipped."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    ok = np.abs(y) > 1e-9
    return float(100 * np.nanmean(np.abs((y[ok] - f[ok]) / y[ok])))


def smape(y, f):
    """Symmetric MAPE in % (0-200 scale): 200 * |y - f| / (|y| + |f|)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    den = np.abs(y) + np.abs(f)
    ok = den > 1e-9
    return float(100 * np.nanmean(2 * np.abs(y[ok] - f[ok]) / den[ok]))


def mase_scale(train, m: int = 24) -> float:
    """In-sample MAE of the seasonal-naive forecast y_t = y_{t-m} on the training data."""
    train = np.asarray(train, float)
    return float(np.mean(np.abs(train[m:] - train[:-m])))


def mase(y, f, scale: float):
    return mae(y, f) / scale


def point_metrics(y, f, scale: float) -> dict:
    return {"MAE": mae(y, f), "RMSE": rmse(y, f), "MAPE": mape(y, f),
            "sMAPE": smape(y, f), "MASE": mase(y, f, scale)}


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.nanmean((y >= lo) & (y <= hi)))


def winkler(y, lo, hi, alpha: float) -> float:
    """Mean Winkler (interval) score: width + (2/alpha) * distance outside the interval."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    w = hi - lo
    w = w + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.nanmean(w))


def interval_metrics(y, lo, hi, alpha: float) -> dict:
    return {"coverage": coverage(y, lo, hi), "mean_width": float(np.nanmean(np.asarray(hi) - np.asarray(lo))),
            "winkler": winkler(y, lo, hi, alpha)}


def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> dict:
    """Diebold-Mariano test (with Harvey-Leybourne-Newbold small-sample correction).

    e1, e2: forecast errors of model 1 and model 2 on the same targets (1-D, time-ordered).
    Negative statistic -> model 1 has the lower loss. Returns statistic and two-sided p-value.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    d = d[~np.isnan(d)]
    n = len(d)
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * k
    p = 2 * stats.t.sf(np.abs(dm_hln), df=n - 1)
    return {"statistic": float(dm_hln), "p_value": float(p), "n": int(n)}
