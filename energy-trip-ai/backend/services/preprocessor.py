"""CSV -> clean 1-minute DataFrame with a 'power' column in watts (+ optional appliance columns).

Accepted inputs
* ``timestamp`` as Unix seconds or any date string, plus ``power`` (W), or
* per-appliance columns (W) without ``power`` -> power = sum of appliances, or
* the raw UCI format (Date;Time;Global_active_power in kW; Sub_metering_1..3 in Wh/min).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

APPLIANCE_ALIASES = {"sub_metering_1": "kitchen", "sub_metering_2": "laundry", "sub_metering_3": "heater_ac"}


def read_csv_any(raw: bytes | str) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    sep = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, na_values=["?", "", "NA", "nan"], low_memory=False)


def _parse_time(df: pd.DataFrame) -> pd.DatetimeIndex:
    cols = {c.lower(): c for c in df.columns}
    if "date" in cols and "time" in cols:
        return pd.to_datetime(df[cols["date"]] + " " + df[cols["time"]], dayfirst=True, errors="coerce")
    for name in ("timestamp", "time", "datetime", "date", "utc_timestamp"):
        if name in cols:
            col = df[cols[name]]
            if pd.api.types.is_numeric_dtype(col):
                unit = "ms" if col.dropna().median() > 1e11 else "s"
                return pd.to_datetime(col, unit=unit, errors="coerce")
            ts = pd.to_datetime(col, errors="coerce", utc=True)
            return ts.dt.tz_convert(None)
    raise ValueError("no timestamp column found (expected 'timestamp', 'datetime' or Date+Time)")


def preprocess(df: pd.DataFrame, max_gap_min: int = 5) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    ts = _parse_time(df)
    lower = {c.lower(): c for c in df.columns}
    out = pd.DataFrame(index=ts)
    if "global_active_power" in lower:                              # raw UCI file
        out["power"] = pd.to_numeric(df[lower["global_active_power"]], errors="coerce").values * 1000
        for src, dst in APPLIANCE_ALIASES.items():
            if src in lower:
                out[dst] = pd.to_numeric(df[lower[src]], errors="coerce").values * 60
    else:
        skip = {"timestamp", "time", "datetime", "date", "utc_timestamp", "voltage", "current"}
        numeric = [c for c in df.columns if c.lower() not in skip and pd.api.types.is_numeric_dtype(df[c])]
        for c in numeric:
            out[APPLIANCE_ALIASES.get(c.lower(), c.lower())] = df[c].values
        if "power" not in out:
            if not numeric:
                raise ValueError("no numeric power column found")
            out["power"] = out[[c.lower() for c in numeric]].sum(axis=1)
    out = out[out.index.notna()]
    out = out[~out.index.duplicated()].sort_index()
    out = out.resample("1min").mean()                               # 1-minute grid (down/up-sampling)
    out = out.interpolate(limit=max_gap_min, limit_area="inside")
    apps = [c for c in out.columns if c != "power"]
    if apps and "other" not in apps and {"kitchen", "laundry", "heater_ac"} <= set(apps):
        out["other"] = (out["power"] - out[["kitchen", "laundry", "heater_ac"]].sum(axis=1)).clip(lower=0)
    out = out.dropna(subset=["power"])
    if len(out) == 0:
        raise ValueError("no valid rows after cleaning")
    return out.astype("float32")


def summary(df: pd.DataFrame) -> dict:
    return {"rows": int(len(df)), "start": str(df.index[0]), "end": str(df.index[-1]),
            "columns": list(df.columns), "mean_power_w": float(df["power"].mean()),
            "max_power_w": float(df["power"].max()),
            "missing_minutes": int(((df.index[-1] - df.index[0]).total_seconds() // 60 + 1) - len(df))}
