"""Breaker simulation -> labels 0 = Normal, 1 = Warning, 2 = Trip.

    P_max  = V * I_breaker            (230 V * 15 A = 3450 W)
    P_warn = warn_ratio * P_max       (0.8 * 3450 = 2760 W)

The label at minute t looks *ahead*: it is the worst state reached in minutes t+1 .. t+horizon,
so a model that predicts it gives an early warning before the overload happens.
"""
import numpy as np
import pandas as pd


def p_limits(voltage: float, breaker_amps: float, warn_ratio: float = 0.8):
    p_max = voltage * breaker_amps
    return p_max, warn_ratio * p_max


def state(power: np.ndarray, p_max: float, p_warn: float) -> np.ndarray:
    power = np.asarray(power, float)
    return np.where(power > p_max, 2, np.where(power > p_warn, 1, 0))


def future_max(power: np.ndarray, horizon: int) -> np.ndarray:
    """fm[t] = max(power[t+1 .. t+horizon]); NaN where the horizon runs past the end."""
    s = pd.Series(np.asarray(power, float))
    return s[::-1].rolling(horizon, min_periods=horizon).max()[::-1].shift(-1).values


def make_labels(power, p_max, p_warn, horizon=10) -> np.ndarray:
    fm = future_max(power, horizon)
    lab = state(np.nan_to_num(fm, nan=0.0), p_max, p_warn)
    lab = lab.astype(float)
    lab[np.isnan(fm)] = np.nan
    return lab
