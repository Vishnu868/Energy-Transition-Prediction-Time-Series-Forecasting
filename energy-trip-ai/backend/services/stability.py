"""0-100 grid-stability score for the household connection (higher = safer).

    risk     = P(Trip) + 0.5 * P(Warning)                       (classifier)
    headroom = clip(1 - max(forecast) / P_max, 0, 1)            (forecaster)
    calm     = 1 - min(1, 2 * std(last 60 min) / P_max)         (volatility)
    score    = 100 * (0.5 * (1 - risk) + 0.35 * headroom + 0.15 * calm)

A heuristic summary indicator, not a calibrated probability.
"""
import numpy as np


def stability_score(probs, forecast_w, recent_power_w, p_max):
    risk = probs["Trip"] + 0.5 * probs["Warning"]
    headroom = float(np.clip(1 - np.max(forecast_w) / p_max, 0, 1))
    calm = 1 - min(1.0, 2 * float(np.std(recent_power_w[-60:])) / p_max)
    score = 100 * (0.5 * (1 - risk) + 0.35 * headroom + 0.15 * calm)
    band = "Stable" if score >= 70 else "At risk" if score >= 40 else "Critical"
    return {"score": round(float(score), 1), "band": band,
            "components": {"risk": float(risk), "headroom": headroom, "calm": float(calm)}}
