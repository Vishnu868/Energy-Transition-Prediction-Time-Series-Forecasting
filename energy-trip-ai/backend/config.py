"""Shared settings for the EnergyTripAI backend."""
import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(BACKEND_DIR)
REPO_DIR = os.path.dirname(APP_DIR)
MODEL_DIR = os.path.join(BACKEND_DIR, "saved_models")
UPLOAD_DIR = os.path.join(BACKEND_DIR, "uploads")
FRONTEND_DIR = os.path.join(APP_DIR, "frontend")
MINUTES_PKL = os.path.join(REPO_DIR, "data", "processed", "uci_minutes.pkl")
RESULTS_DIR = os.path.join(REPO_DIR, "results", "energytripai")

DEFAULT_VOLTAGE = 230.0          # V
DEFAULT_BREAKER = 15.0           # A  -> P_max = 3450 W
WARN_RATIO = {"residential": 0.80, "commercial": 0.85, "industrial": 0.90}

FORECAST_SEQ_LEN = 60            # minutes of history fed to the forecaster
FORECAST_PRED_LEN = 10           # minutes forecast
CLASSIFIER_SEQ_LEN = 10          # minutes of engineered features fed to the classifier
LABEL_HORIZON = 10               # label = worst state in the next 10 minutes
CLASSES = ["Normal", "Warning", "Trip"]
APPLIANCES = ["kitchen", "laundry", "heater_ac", "other"]

# chronological split of the UCI household data
TRAIN_END = "2009-06-30 23:59"
VAL_END = "2009-12-31 23:59"
