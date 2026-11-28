"""Tests for the EnergyTripAI backend (labels, features, preprocessing, API)."""
import os

import numpy as np
import pandas as pd
import pytest

from services.feature_engineer import FEATURES, engineer, valid_ends, windows
from services.label_generator import future_max, make_labels, p_limits, state
from services.preprocessor import preprocess, read_csv_any
from services.stability import stability_score

BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "energy-trip-ai", "backend")
SAMPLE = os.path.join(os.path.dirname(BACKEND), "data", "sample_upload.csv")
MODELS_READY = all(os.path.exists(os.path.join(BACKEND, "saved_models", f)) for f in ("forecaster.pt", "classifier.pt"))


def test_p_limits_and_states():
    p_max, p_warn = p_limits(230, 15)
    assert p_max == 3450 and p_warn == pytest.approx(2760)
    assert state([100, 3000, 4000], p_max, p_warn).tolist() == [0, 1, 2]


def test_future_max_and_labels_look_ahead():
    p = np.array([0, 0, 0, 5000, 0, 0, 0, 0], float)
    fm = future_max(p, 2)
    assert fm[0] == 0 and fm[1] == 5000 and fm[2] == 5000 and fm[3] == 0 and np.isnan(fm[-1])
    lab = make_labels(p, 3450, 2760, horizon=2)
    assert lab[0] == 0 and lab[1] == 2 and lab[3] == 0 and np.isnan(lab[-1])


def test_preprocess_unix_and_uci_formats():
    csv = "timestamp,power,kitchen\n" + "\n".join(f"{1600000000 + 60 * i},{100 + i},{i}" for i in range(30))
    df = preprocess(read_csv_any(csv))
    assert len(df) == 30 and {"power", "kitchen"} <= set(df.columns)
    uci = ("Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
           "Sub_metering_1;Sub_metering_2;Sub_metering_3\n"
           "16/12/2006;17:24:00;4.216;0.418;234.840;18.400;0.000;1.000;17.000\n"
           "16/12/2006;17:25:00;5.360;0.436;233.630;23.000;0.000;1.000;16.000\n")
    d = preprocess(read_csv_any(uci))
    assert d["power"].iloc[0] == pytest.approx(4216) and d["heater_ac"].iloc[0] == pytest.approx(1020)
    assert "other" in d.columns


def test_features_and_windows():
    idx = pd.date_range("2020-01-01", periods=200, freq="min")
    df = pd.DataFrame({"power": np.linspace(100, 4000, 200)}, index=idx)
    F = engineer(df, 3450)
    assert list(F.columns) == FEATURES and not F.isna().any().any()
    ends = valid_ends(df, 60, 10)
    assert ends.min() == 59 and ends.max() == 189
    assert windows(F.values, ends[:5], 10).shape == (5, 10, len(FEATURES))


def test_stability_score_bounds():
    safe = stability_score({"Normal": 1, "Warning": 0, "Trip": 0}, [100], np.full(60, 100.0), 3450)
    bad = stability_score({"Normal": 0, "Warning": 0, "Trip": 1}, [5000], np.r_[np.zeros(30), np.full(30, 5000.0)], 3450)
    assert 0 <= bad["score"] < safe["score"] <= 100 and safe["band"] == "Stable" and bad["band"] == "Critical"


@pytest.mark.skipif(not (MODELS_READY and os.path.exists(SAMPLE)), reason="trained models / sample CSV missing")
def test_api_end_to_end():
    from fastapi.testclient import TestClient
    from main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    with open(SAMPLE, "rb") as f:
        up = c.post("/api/upload", files={"file": ("s.csv", f, "text/csv")}).json()
    assert up["rows"] == 480
    r = c.post("/api/predict", data={"file_id": up["file_id"], "breaker_amps": "15", "voltage": "230", "explain": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["forecast"]["power_w"]) == 10
    assert abs(sum(body["classification"]["probabilities"].values()) - 1) < 1e-4
    assert body["fault_ranking"]["available"] and 0 <= body["stability"]["score"] <= 100
    assert "features" in body["explanation"]
    assert c.post("/api/predict", data={"file_id": "../../etc/passwd"}).status_code == 400
