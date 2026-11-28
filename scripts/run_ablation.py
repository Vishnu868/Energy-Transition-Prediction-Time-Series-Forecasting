"""LSTM look-back window ablation (and univariate vs. +calendar inputs).

    python scripts/run_ablation.py --dataset opsd_de --windows 12 24 48 72 168

Each configuration is trained once (seed 0) on the training period and evaluated with the
same rolling-origin protocol as the main experiment. The window should be chosen on the
*validation* loss (column val_MSE); test errors are reported for transparency.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from data import DATASETS, load_dataset  # noqa: E402
from metrics import mase_scale, point_metrics  # noqa: E402
from models import LSTMForecaster, daily_origins  # noqa: E402
from preprocessing import chrono_split  # noqa: E402

H = 24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opsd_de")
    ap.add_argument("--windows", type=int, nargs="+", default=[12, 24, 48, 72, 168])
    ap.add_argument("--variants", nargs="+", default=["univariate", "calendar"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    meta = DATASETS[args.dataset]
    s = load_dataset(args.dataset)
    y, idx = s.values.astype(float), s.index
    train, _ = chrono_split(s, 0.8)
    n_tr = len(train)
    origins = daily_origins(idx, n_tr, H)
    scale = mase_scale(train.values, 24)
    out_dir = os.path.join(args.out, args.dataset, "ablation")
    res_dir = os.path.join(args.results, "ablation_window", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    rows = []
    for variant in args.variants:
        for w in args.windows:
            key = f"{variant}_w{w}"
            path = os.path.join(out_dir, key + ".json")
            if os.path.exists(path):
                rows.append(json.load(open(path)))
                print("[cache]", key)
                continue
            print(f"[ablation] {args.dataset} {key}", flush=True)
            m = LSTMForecaster(window=w, H=H, epochs=args.epochs, use_calendar=(variant == "calendar"),
                               tz=meta["tz"], country=meta["country"], seed=0)
            main_pred = os.path.join(args.out, args.dataset, "preds_lstm_s0.npz")
            m_train = os.path.join(args.out, args.dataset, "lstm_s0_train.json")
            if variant == "calendar" and w == 168 and os.path.exists(main_pred):
                d = np.load(main_pred)          # identical configuration to the main run -> reuse
                day, one = d["day_mean"], d["one_mean"]
                val = json.load(open(m_train))["best_val_mse"]
                epochs = len(json.load(open(m_train))["history"])
            else:
                m.fit(y[:n_tr], idx[:n_tr])
                day, _ = m.forecast_origins(y, idx, origins, H)
                one, _ = m.one_step(y, idx, n_tr)
                val, epochs = m.best_val_mse, len(m.history)
            Yday = np.stack([y[origins + h] for h in range(H)], axis=1)
            r = {"variant": variant, "window": w, "val_MSE_scaled": float(val), "epochs": epochs,
                 "one_step": point_metrics(y[n_tr:], one, scale), "day_ahead": point_metrics(Yday, day, scale)}
            json.dump(r, open(path, "w"), indent=1)
            rows.append(r)
    json.dump(rows, open(os.path.join(res_dir, "ablation.json"), "w"), indent=1)
    u = meta["unit"]
    lines = [f"# LSTM window ablation: {meta['title']}", "",
             f"| Inputs | Window (h) | val MSE (scaled) | 1-step RMSE ({u}) | 1-step MAE | 1-step MAPE % "
             f"| Day-ahead RMSE | Day-ahead MAE | Day-ahead MAPE % |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        o, d = r["one_step"], r["day_ahead"]
        lines.append(f"| {r['variant']} | {r['window']} | {r['val_MSE_scaled']:.5f} | {o['RMSE']:.2f} | {o['MAE']:.2f} | "
                     f"{o['MAPE']:.2f} | {d['RMSE']:.2f} | {d['MAE']:.2f} | {d['MAPE']:.2f} |")
    open(os.path.join(res_dir, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
