# EnergyTripAI: early power-trip prediction

Predicts whether a household breaker will be overloaded in the **next 10 minutes**, forecasts the power, ranks the appliances driving the load, and explains the decision with SHAP.

| Part | Model |
|---|---|
| Power forecaster | 2-layer LSTM, last 60 min → next 10 min |
| Trip classifier | Bidirectional LSTM + additive attention over 10 min of 10 breaker-relative features → Normal / Warning / Trip |
| Fault ranking | sub-meter share of load × anomaly z-score × peak / P_max |
| Explainability | SHAP GradientExplainer (expected gradients) |
| Stability score | 0–100 heuristic from P(Trip), forecast headroom and volatility |

P_max = V × I_breaker (230 V × 15 A = 3450 W); Warning above 0.8 × P_max (0.85 commercial, 0.90 industrial).

Trained on the UCI household data (1-minute, 2006–2009); tested on 2010. Results are in `results/energytripai/metrics.json` and in REPORT.md §6.8.

## Run

```bash
pip install -r backend/requirements.txt
cd backend && uvicorn main:app --port 8000
```

Open http://localhost:8000 (the API also serves the frontend; API docs at `/docs`) and upload `data/sample_upload.csv` or `data/sample_calm.csv`. You can also open `frontend/index.html` directly; it then calls `http://localhost:8000`.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/upload` | Upload a CSV → `file_id` + summary |
| POST | `/api/predict` | Form fields `file` or `file_id`, `voltage`, `breaker_amps`, `location_type` → full JSON result |
| GET | `/health` | Model status |

**CSV formats**: `timestamp` (Unix seconds or date string) + `power` in W, with optional appliance columns in W (`kitchen`, `laundry`, `heater_ac`, …); or the raw UCI `household_power_consumption.txt` format.

## Train / evaluate (from the repository root, after `scripts/download_data.py` and `scripts/prepare_data.py`)

```bash
python energy-trip-ai/backend/training/train_classifier.py --breaker 15 --voltage 230
python energy-trip-ai/backend/training/train_forecaster.py
python energy-trip-ai/backend/training/evaluate.py
python energy-trip-ai/data/make_sample.py
```

## Extending to IoT

Replace the CSV upload with an MQTT subscriber (CT clamp such as SCT-013 → ADS1115 → Raspberry Pi), push readings through the same `services/preprocessor.py`, and add a WebSocket endpoint for live updates.
