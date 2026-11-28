"""Dataset loaders, gap filling, calendar features and a synthetic generator.

Every loader returns an *hourly* ``pandas.Series`` with a tz-aware UTC ``DatetimeIndex``
(or, for the household minute data, a ``DataFrame``) so that the rest of the pipeline
is dataset-agnostic.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

RAW = os.path.join("data", "raw")
PROCESSED = os.path.join("data", "processed")

OPSD_FILE = "opsd_time_series_60min_singleindex.csv"
UCI_FILE = "household_power_consumption.txt"

# Which country / local time zone / holiday calendar belongs to each named dataset.
DATASETS = {
    "opsd_de": {"country": "DE", "tz": "Europe/Berlin", "unit": "MW",
                "title": "Germany national electricity load (ENTSO-E via OPSD)"},
    "uci_household": {"country": "FR", "tz": "Europe/Paris", "unit": "kW",
                      "title": "Single household near Paris, hourly mean active power (UCI)"},
    "synthetic": {"country": None, "tz": "UTC", "unit": "units",
                  "title": "Synthetic hourly load (sanity check only)"},
}


# --------------------------------------------------------------------------- cleaning
def fill_gaps(s: pd.Series, max_interp: int = 3, season: int = 168) -> pd.Series:
    """Fill missing hourly values without inventing long stretches by linear interpolation.

    * gaps of at most ``max_interp`` steps: time interpolation;
    * longer gaps: the value one ``season`` (default one week) earlier, falling back to
      one season later and finally to interpolation.
    """
    s = s.copy().astype(float)
    s = s[~s.index.duplicated(keep="first")].sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="h", tz=s.index.tz)
    s = s.reindex(full)
    if not s.isna().any():
        return s
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    short = isna & (run_len <= max_interp)
    interp = s.interpolate(method="time", limit_area="inside")
    s[short] = interp[short]
    for _ in range(10):                           # repeat in case the week before is missing too
        if not s.isna().any():
            break
        s = s.fillna(s.shift(season)).fillna(s.shift(-season))
    return s.interpolate(method="time").bfill().ffill()


# --------------------------------------------------------------------------- loaders
def load_opsd(path: str | None = None, country: str = "DE") -> pd.DataFrame:
    """Hourly actual load, TSO day-ahead load forecast, solar and wind for one country (MW)."""
    path = path or os.path.join(RAW, OPSD_FILE)
    cols = {f"{country}_load_actual_entsoe_transparency": "load",
            f"{country}_load_forecast_entsoe_transparency": "tso_forecast",
            f"{country}_solar_generation_actual": "solar",
            f"{country}_wind_generation_actual": "wind"}
    df = pd.read_csv(path, usecols=["utc_timestamp", *cols], parse_dates=["utc_timestamp"])
    df = df.rename(columns=cols).set_index("utc_timestamp").sort_index()
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df.loc[df["load"].first_valid_index():df["load"].last_valid_index()]
    out = pd.DataFrame({c: fill_gaps(df[c]) for c in ["load", "solar", "wind"]})
    out["tso_forecast"] = df["tso_forecast"].reindex(out.index)   # kept raw: benchmark only
    return out


def load_uci_minutes(path: str | None = None) -> pd.DataFrame:
    """UCI household data at 1-minute resolution, in watts, with an 'other' sub-meter column.

    Sub-meters are energy (Wh) per minute -> multiplied by 60 to get mean watts.
    """
    path = path or os.path.join(RAW, UCI_FILE)
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False,
                     dtype={"Date": str, "Time": str})
    idx = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    out = pd.DataFrame({
        "power": df["Global_active_power"].astype("float32").values * 1000.0,
        "reactive": df["Global_reactive_power"].astype("float32").values * 1000.0,
        "voltage": df["Voltage"].astype("float32").values,
        "current": df["Global_intensity"].astype("float32").values,
        "kitchen": df["Sub_metering_1"].astype("float32").values * 60.0,
        "laundry": df["Sub_metering_2"].astype("float32").values * 60.0,
        "heater_ac": df["Sub_metering_3"].astype("float32").values * 60.0,
    }, index=idx)
    out = out[~out.index.duplicated()].sort_index()
    out["other"] = (out["power"] - out[["kitchen", "laundry", "heater_ac"]].sum(axis=1)).clip(lower=0)
    return out.astype("float32")


def uci_hourly(minutes: pd.DataFrame) -> pd.Series:
    """Hourly mean active power (kW). Hours with < 30 valid minutes are treated as missing."""
    p = minutes["power"] / 1000.0
    g = p.resample("h")
    hourly = g.mean().where(g.count() >= 30)
    hourly.index = hourly.index.tz_localize("Europe/Paris", ambiguous="NaT",
                                            nonexistent="NaT").tz_convert("UTC")
    hourly = hourly[hourly.index.notna()]
    return fill_gaps(hourly).rename("load")


def synthetic_series(n: int = 24 * 7 * 104, seed: int = 0) -> pd.Series:
    """Synthetic hourly load with daily + weekly seasonality, a slow trend and AR(1) noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    hour, dow = t % 24, (t // 24) % 7
    daily = 8 * np.sin(2 * np.pi * (hour - 7) / 24) + 4 * np.sin(4 * np.pi * hour / 24)
    weekly = np.where(dow >= 5, -10.0, 0.0)
    annual = 6 * np.cos(2 * np.pi * t / (24 * 365.25))
    noise = np.zeros(n)
    e = rng.normal(0, 1.5, n)
    for i in range(1, n):
        noise[i] = 0.8 * noise[i - 1] + e[i]
    y = 100 + 0.0005 * t + daily + weekly + annual + noise
    idx = pd.date_range("2018-01-01", periods=n, freq="h", tz="UTC")
    return pd.Series(y, index=idx, name="load")


def load_dataset(name: str) -> pd.Series:
    """Hourly target series for a named dataset (uses data/processed/*.csv if present)."""
    if name == "synthetic":
        return synthetic_series()
    cached = os.path.join(PROCESSED, f"{name}_hourly.csv")
    if os.path.exists(cached):
        df = pd.read_csv(cached, index_col=0, parse_dates=True)
        s = df["load"]
        s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
        s.index.freq = "h"
        return s
    if name == "opsd_de":
        return load_opsd()["load"]
    if name == "uci_household":
        return uci_hourly(load_uci_minutes())
    raise ValueError(f"unknown dataset {name}")


# --------------------------------------------------------------------------- features
def calendar_features(index: pd.DatetimeIndex, tz: str = "UTC", country: str | None = None) -> np.ndarray:
    """Known-in-advance calendar covariates, shape (len(index), 6).

    [sin hour, cos hour, sin day-of-week, cos day-of-week, weekend/holiday flag, sin day-of-year]
    Hours are taken in the *local* time zone because demand follows the local clock.
    """
    local = index.tz_convert(tz) if index.tz is not None else index
    h = local.hour.values
    dow = local.dayofweek.values
    doy = local.dayofyear.values
    off = (dow >= 5).astype(float)
    if country:
        import holidays
        years = range(local.year.min(), local.year.max() + 1)
        hol = holidays.country_holidays(country, years=years)
        is_hol = np.array([d in hol for d in local.date])
        off = np.maximum(off, is_hol.astype(float))
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                     np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                     off, np.sin(2 * np.pi * doy / 365.25)], axis=1).astype("float32")
