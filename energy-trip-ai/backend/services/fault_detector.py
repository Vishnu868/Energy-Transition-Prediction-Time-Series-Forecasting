"""Rank appliances by how much they push the household towards the breaker limit.

For each appliance channel (UCI sub-meters: kitchen, laundry, water-heater/AC, other):
    share   = mean power in the last ``window`` minutes / mean total power
    anomaly = (recent mean - long-run mean) / long-run std        (z-score)
    risk    = share * (1 + max(0, anomaly)) * (recent peak / P_max)
If the CSV has no appliance columns, the ranking is skipped and only total power is used.
"""
import numpy as np


def rank_appliances(df, p_max, window=30, apps=None):
    apps = apps or [c for c in df.columns if c not in ("power", "reactive", "voltage", "current")]
    if not apps:
        return {"available": False, "ranking": [],
                "note": "Upload per-appliance columns (e.g. kitchen, laundry, heater_ac) to enable fault ranking."}
    recent = df.iloc[-window:]
    total = max(float(recent["power"].mean()), 1e-6)
    out = []
    for a in apps:
        x = df[a].astype(float)
        mu, sd = float(x.mean()), float(x.std()) or 1.0
        r_mean, r_peak = float(recent[a].mean()), float(recent[a].max())
        share = r_mean / total
        anomaly = (r_mean - mu) / sd
        risk = share * (1 + max(0.0, anomaly)) * (r_peak / p_max)
        out.append({"appliance": a, "recent_mean_w": r_mean, "recent_peak_w": r_peak,
                    "share_of_load": share, "anomaly_z": anomaly, "risk_score": risk})
    out.sort(key=lambda d: -d["risk_score"])
    s = sum(d["risk_score"] for d in out) or 1.0
    for d in out:
        d["risk_share"] = d["risk_score"] / s
    return {"available": True, "ranking": out, "window_minutes": window}
