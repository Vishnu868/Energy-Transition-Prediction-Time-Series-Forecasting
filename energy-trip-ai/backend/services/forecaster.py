"""Load the trained LSTM forecaster and predict the next 10 minutes of power (W)."""
import os

import numpy as np
import torch

import config
from nets.lstm_forecaster import LSTMForecaster
from services.feature_engineer import forecaster_inputs

_CACHE = {}


def load(path=None):
    path = path or os.path.join(config.MODEL_DIR, "forecaster.pt")
    if path not in _CACHE:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = LSTMForecaster(n_features=ck["n_features"], pred_len=ck["pred_len"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        _CACHE[path] = (net, ck)
    return _CACHE[path]


def forecast(df, path=None):
    """Forecast from the last ``seq_len`` minutes; pads by repetition if the upload is shorter."""
    net, ck = load(path)
    X = forecaster_inputs(df, ck["p_ref"])
    seq = ck["seq_len"]
    if len(X) < seq:
        X = np.concatenate([np.repeat(X[:1], seq - len(X), axis=0), X])
    with torch.no_grad():
        y = net(torch.from_numpy(X[-seq:][None])).numpy()[0] * ck["p_ref"]
    last = df.index[-1]
    times = [str(last + np.timedelta64(h, "m")) for h in range(1, ck["pred_len"] + 1)]
    return np.clip(y, 0, None), times


def backtest(df, n_points=240, path=None):
    """Rolling one-step forecasts over the last ``n_points`` minutes (for the dashboard chart)."""
    net, ck = load(path)
    X = forecaster_inputs(df, ck["p_ref"])
    seq = ck["seq_len"]
    ends = np.arange(max(seq - 1, len(X) - 1 - n_points), len(X) - 1)
    if len(ends) == 0:
        return [], []
    idx = ends[:, None] + np.arange(-seq + 1, 1)[None, :]
    with torch.no_grad():
        y = net(torch.from_numpy(X[idx])).numpy()[:, 0] * ck["p_ref"]
    return [str(df.index[e + 1]) for e in ends], np.clip(y, 0, None).tolist()
