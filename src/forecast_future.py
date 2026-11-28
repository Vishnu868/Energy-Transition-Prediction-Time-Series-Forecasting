"""Out-of-sample forecast beyond the last observation (default: 7 days after 2020-09-30).

    python src/forecast_future.py --dataset opsd_de --days 7

Method
* LSTM: the trained day-ahead LSTMs (3 seeds, parameters from the training period only) are
  applied recursively: forecast 24 h, append the forecast to the history, forecast the next 24 h ...
* SARIMA: the selected SARIMA with fixed parameters, filtered on the last two weeks, 168-step forecast.
* Seasonal naive (168 h): last observed week repeated.
* Intervals: empirical error quantiles per lead time (1..168 h) from the *same* recursive
  procedure backtested at weekly origins over the test period, so they reflect the real growth
  of error with lead time.  (SARIMA also reports its model-based Gaussian interval.)
The future values are unknown, so these forecasts cannot be scored; the backtest numbers are.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import DATASETS, load_dataset  # noqa: E402
from metrics import mae, mape, rmse  # noqa: E402
from models import LSTMForecaster, SarimaModel  # noqa: E402
from preprocessing import chrono_split  # noqa: E402


def recursive_lstm(models, y, idx, origin, steps):
    """Recursive 24-h blocks from ``origin`` (forecast uses y[:origin] only)."""
    hist = list(y[:origin])
    times = idx[:origin]
    freq = pd.Timedelta(hours=1)
    out = []
    while len(out) < steps:
        fut_idx = pd.date_range(times[-1] + freq, periods=24, freq="h")
        full_idx = times.append(fut_idx)
        arr = np.concatenate([np.asarray(hist), np.zeros(24)])
        k = 400                                    # only the recent context is needed (window <= 168)
        a_s, i_s = arr[-(k + 24):], full_idx[-(k + 24):]
        preds = [m.forecast_origins(a_s, i_s, np.array([len(a_s) - 24]), 24)[0][0] for m in models]
        block = np.mean(preds, axis=0)
        out.extend(block)
        hist.extend(block)
        times = full_idx
    return np.array(out[:steps])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opsd_de")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    steps = 24 * args.days
    meta = DATASETS[args.dataset]
    s = load_dataset(args.dataset)
    y, idx = s.values.astype(float), s.index
    train, _ = chrono_split(s, 0.8)
    n_tr = len(train)
    paths = sorted(glob.glob(os.path.join(args.results, "models", f"lstm_{args.dataset}_w168_seed*.pt")))
    models = [LSTMForecaster.load(p) for p in paths]
    sel = json.load(open(os.path.join(args.out, args.dataset, "order_selection.json")))
    sarima = SarimaModel(sel["sarima"]["order"], sel["sarima"]["seasonal_order"], fit_window=sel["fit_window"])
    sarima.fit(y[:n_tr])

    # ---- backtest of the 7-day procedure at weekly origins (Mondays 00:00 UTC) in the test period
    pos = np.arange(n_tr + 168, len(y) - steps + 1)
    origins = pos[(idx[pos].hour == 0) & (idx[pos].dayofweek == 0)]
    E = {"lstm": [], "sarima": [], "snaive168": []}
    for o in origins:
        truth = y[o:o + steps]
        E["lstm"].append(truth - recursive_lstm(models, y, idx, o, steps))
        E["sarima"].append(truth - sarima.forecast_origins(y, idx, [o], steps)[0][0])
        E["snaive168"].append(truth - np.tile(y[o - 168:o], args.days))
    E = {k: np.array(v) for k, v in E.items()}
    back = {k: {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
                "MAPE": float(100 * np.mean(np.abs(e) / np.stack([y[o:o + steps] for o in origins]))),
                "MAE_by_day": [float(np.mean(np.abs(e[:, d * 24:(d + 1) * 24]))) for d in range(args.days)]}
            for k, e in E.items()}
    print("7-day backtest:", {k: round(v["MAPE"], 2) for k, v in back.items()}, f"({len(origins)} weekly origins)")

    # ---- the actual future forecast from the end of the data
    end = len(y)
    fut_idx = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=steps, freq="h")
    fc = {"lstm": recursive_lstm(models, y, idx, end, steps),
          "snaive168": np.tile(y[-168:], args.days)}
    m_s, iv_s = sarima.forecast_origins(np.concatenate([y, [0]]), idx, [end], steps)
    fc["sarima"] = m_s[0]
    out = {"times": [str(t) for t in fut_idx], "unit": meta["unit"], "backtest_weekly_origins": int(len(origins)),
           "backtest": back, "forecast": {}}
    for k, f in fc.items():
        lo80, hi80 = np.quantile(E[k], 0.1, axis=0), np.quantile(E[k], 0.9, axis=0)
        lo95, hi95 = np.quantile(E[k], 0.025, axis=0), np.quantile(E[k], 0.975, axis=0)
        out["forecast"][k] = {"mean": f.tolist(), "lo80": (f + lo80).tolist(), "hi80": (f + hi80).tolist(),
                              "lo95": (f + lo95).tolist(), "hi95": (f + hi95).tolist()}
    out["forecast"]["sarima"]["model_lo95"] = iv_s[0.05][0][0].tolist()
    out["forecast"]["sarima"]["model_hi95"] = iv_s[0.05][1][0].tolist()
    res_dir = os.path.join(args.results, "future_forecast")
    os.makedirs(res_dir, exist_ok=True)
    json.dump(out, open(os.path.join(res_dir, f"{args.dataset}_next{args.days}d.json"), "w"), indent=1)
    pd.DataFrame({"time": out["times"], **{f"{k}_mean": v["mean"] for k, v in out["forecast"].items()},
                  "lstm_lo95": out["forecast"]["lstm"]["lo95"], "lstm_hi95": out["forecast"]["lstm"]["hi95"]}
                 ).to_csv(os.path.join(res_dir, f"{args.dataset}_next{args.days}d.csv"), index=False)
    print("saved", res_dir)


if __name__ == "__main__":
    main()
