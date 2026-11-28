"""POST /api/predict - full pipeline: clean -> forecast -> classify -> explain -> rank -> score."""
import os
import re

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import config
from services import classifier, fault_detector, forecaster
from services.feature_engineer import adf_diagnostic
from services.label_generator import p_limits, state
from services.preprocessor import preprocess, read_csv_any, summary
from services.stability import stability_score

router = APIRouter()


def run_pipeline(df, voltage=config.DEFAULT_VOLTAGE, breaker_amps=config.DEFAULT_BREAKER,
                 location_type="residential", explain=True, history_minutes=240):
    if voltage <= 0 or breaker_amps <= 0:
        raise ValueError("voltage and breaker rating must be positive")
    warn_ratio = config.WARN_RATIO.get(location_type, 0.8)
    p_max, p_warn = p_limits(voltage, breaker_amps, warn_ratio)
    fc, fc_times = forecaster.forecast(df)
    fc_states = state(fc, p_max, p_warn)
    cls, x_hist = classifier.classify(df, p_max, warn_ratio, n_history=history_minutes)
    hist = df.iloc[-history_minutes:]
    bt_times, bt_vals = forecaster.backtest(df, n_points=min(history_minutes, len(df) - 1))
    observed_states = state(df["power"].values, p_max, p_warn)
    result = {
        "settings": {"voltage": voltage, "breaker_amps": breaker_amps, "location_type": location_type,
                     "warn_ratio": warn_ratio, "p_max_w": p_max, "p_warn_w": p_warn},
        "data": summary(df),
        "history": {"times": [str(t) for t in hist.index], "power_w": hist["power"].round(1).tolist(),
                    "one_step_forecast": {"times": bt_times, "power_w": [round(v, 1) for v in bt_vals]}},
        "forecast": {"times": fc_times, "power_w": [round(float(v), 1) for v in fc],
                     "states": [config.CLASSES[s] for s in fc_states], "peak_w": float(np.max(fc))},
        "classification": {k: v for k, v in cls.items()},
        "fault_ranking": fault_detector.rank_appliances(df, p_max),
        "stability": stability_score(cls["probabilities"], fc, df["power"].values, p_max),
        "observed_events": {"minutes_over_p_max": int((observed_states == 2).sum()),
                            "minutes_over_p_warn": int((observed_states >= 1).sum()),
                            "share_over_p_max": float((observed_states == 2).mean())},
        "diagnostics": {"adf_recent": adf_diagnostic(df["power"])},
    }
    result["classification"]["history_times"] = [str(t) for t in df.index[-len(cls["history_probabilities"]["trip"]):]]
    if explain:
        try:
            result["explanation"] = classifier.explain(x_hist)
        except Exception as e:  # SHAP is optional at runtime
            result["explanation"] = {"error": str(e)}
    return result


@router.post("/api/predict")
async def predict(file: UploadFile | None = File(None), file_id: str | None = Form(None),
                  voltage: float = Form(config.DEFAULT_VOLTAGE), breaker_amps: float = Form(config.DEFAULT_BREAKER),
                  location_type: str = Form("residential"), explain: bool = Form(True)):
    if file is not None:
        raw = await file.read()
    elif file_id:
        if not re.fullmatch(r"[0-9a-f]{32}", file_id):
            raise HTTPException(400, "invalid file_id")
        path = os.path.join(config.UPLOAD_DIR, f"{file_id}.csv")
        if not os.path.exists(path):
            raise HTTPException(404, "file_id not found; upload again")
        raw = open(path, "rb").read()
    else:
        raise HTTPException(400, "send a CSV file or a file_id from /api/upload")
    try:
        df = preprocess(read_csv_any(raw))
        return run_pipeline(df, voltage, breaker_amps, location_type, explain)
    except ValueError as e:
        raise HTTPException(400, str(e))
