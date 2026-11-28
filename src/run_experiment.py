"""Full forecasting experiment for one dataset: stationarity analysis, baselines, ARIMA,
SARIMA, LSTM, GARCH, rolling-origin backtest, prediction intervals and significance tests.

    python src/run_experiment.py --dataset opsd_de
    python src/run_experiment.py --dataset uci_household
    python src/run_experiment.py --dataset synthetic --quick

Outputs
    outputs/<dataset>/preds_*.npz      cached predictions (re-runs skip finished models)
    results/<dataset>/metrics.json     every number reported in REPORT.md
    results/<dataset>/*.md|csv         tables;  results/models/*.pt  trained LSTMs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import DATASETS, load_dataset  # noqa: E402
from metrics import diebold_mariano, interval_metrics, mase_scale, point_metrics  # noqa: E402
from models import (ALPHAS, LSTMForecaster, Naive, SarimaModel, SeasonalNaive, daily_origins,  # noqa: E402
                    garch_on_residuals, gaussian_interval, select_order)
from preprocessing import acf_pacf, chrono_split, stationarity_report  # noqa: E402

H = 24


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_model(key, model, y, idx, n_tr, origins, out_dir, log, fit=True):
    """Fit (on the training part only) and produce day-ahead + one-step forecasts; cached."""
    path = os.path.join(out_dir, f"preds_{key}.npz")
    if os.path.exists(path):
        log(f"[cache] {key}")
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    log(f"[fit] {key}: {getattr(model, 'name', key)}")
    t0 = time.time()
    if fit:
        model.fit(y[:n_tr], idx[:n_tr])
    t_fit = time.time() - t0
    mean, iv = model.forecast_origins(y, idx, origins, H)
    m1, iv1 = model.one_step(y, idx, n_tr)
    out = {"day_mean": mean, "one_mean": m1, "fit_seconds": np.array(t_fit),
           "predict_seconds": np.array(time.time() - t0 - t_fit)}
    for a in ALPHAS:
        out[f"day_lo_{a}"], out[f"day_hi_{a}"] = iv[a]
        out[f"one_lo_{a}"], out[f"one_hi_{a}"] = iv1[a]
    np.savez_compressed(path, **out)
    log(f"   done in {time.time() - t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="opsd_de", choices=list(DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--window", type=int, default=168)
    ap.add_argument("--quick", action="store_true", help="small grids / few epochs (tests, synthetic)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    name = args.dataset
    meta = DATASETS[name]
    out_dir = os.path.join(args.out, name)
    res_dir = os.path.join(args.results, name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(os.path.join(args.results, "models"), exist_ok=True)
    log = Logger(os.path.join(out_dir, "log.txt"))
    log(f"===== {name}: {meta['title']}  ({time.strftime('%Y-%m-%d %H:%M')})")

    s = load_dataset(name)
    y, idx = s.values.astype(float), s.index
    train, test = chrono_split(s, 0.8)
    n_tr = len(train)
    origins = daily_origins(idx, n_tr, H)
    log(f"n={len(s)}  train={n_tr} ({train.index[0]} .. {train.index[-1]})  test={len(test)}"
        f"  day-ahead origins={len(origins)}")
    scale24 = mase_scale(train.values, 24)
    M = {"dataset": name, "title": meta["title"], "unit": meta["unit"], "n": len(s), "n_train": n_tr,
         "n_test": len(test), "start": str(idx[0]), "end": str(idx[-1]), "test_start": str(test.index[0]),
         "n_origins": int(len(origins)), "horizon": H, "mase_scale_m24": scale24,
         "describe": {k: float(v) for k, v in train.describe().items()}}

    # ---------------------------------------------------------------- 1. stationarity + ACF/PACF
    log("[stationarity] ADF / KPSS on the training series")
    M["stationarity"] = stationarity_report(train)
    for k, v in M["stationarity"].items():
        log(f"   {k:17s} ADF={v['ADF']['statistic']:.3f} (p={v['ADF']['p_value']:.4f})"
            f"  KPSS={v['KPSS']['statistic']:.3f} (p={v['KPSS']['p_value']:.3f})")
    a, p = acf_pacf(train.values, 192)
    np.savez_compressed(os.path.join(out_dir, "acf_pacf.npz"), acf=a, pacf=p)
    M["acf"] = {str(k): float(a[k]) for k in (1, 2, 12, 24, 48, 168)}

    # ---------------------------------------------------------------- 2. models
    preds = {}
    preds["naive"] = run_model("naive", Naive().fit(y[:n_tr]), y, idx, n_tr, origins, out_dir, log, fit=False)
    preds["snaive24"] = run_model("snaive24", SeasonalNaive(24).fit(y[:n_tr]), y, idx, n_tr, origins, out_dir,
                                  log, fit=False)
    preds["snaive168"] = run_model("snaive168", SeasonalNaive(168).fit(y[:n_tr]), y, idx, n_tr, origins,
                                   out_dir, log, fit=False)

    fit_window = 24 * 7 * (4 if args.quick else 8)
    sel_path = os.path.join(out_dir, "order_selection.json")
    if os.path.exists(sel_path):
        sel = json.load(open(sel_path))
    else:
        log("[order selection] ARIMA by AIC on the last %d training hours" % fit_window)
        grid = [((p_, 0, q_), (0, 0, 0, 0)) for p_ in (1, 2, 3) for q_ in (0, 1, 2)]
        if args.quick:
            grid = [((1, 0, 1), (0, 0, 0, 0)), ((2, 0, 1), (0, 0, 0, 0))]
        best_a, rows_a = select_order(y[:n_tr], grid, fit_window, log)
        log("[order selection] SARIMA (s=24) by AIC")
        sgrid = [((1, 0, 1), (0, 1, 1, 24)), ((2, 0, 1), (0, 1, 1, 24)), ((1, 0, 1), (1, 1, 1, 24)),
                 ((2, 0, 1), (1, 1, 1, 24)), ((2, 0, 2), (1, 1, 1, 24))]
        if args.quick:
            sgrid = sgrid[:2]
        best_s, rows_s = select_order(y[:n_tr], sgrid, fit_window, log)
        sel = {"arima": {"order": list(best_a.order), "seasonal_order": list(best_a.seasonal_order), "grid": rows_a},
               "sarima": {"order": list(best_s.order), "seasonal_order": list(best_s.seasonal_order), "grid": rows_s},
               "fit_window": fit_window}
        json.dump(sel, open(sel_path, "w"), indent=2)
    M["order_selection"] = sel
    arima = SarimaModel(sel["arima"]["order"], sel["arima"]["seasonal_order"], fit_window=fit_window)
    sarima = SarimaModel(sel["sarima"]["order"], sel["sarima"]["seasonal_order"], fit_window=fit_window)
    preds["arima"] = run_model("arima", arima, y, idx, n_tr, origins, out_dir, log)
    preds["sarima"] = run_model("sarima", sarima, y, idx, n_tr, origins, out_dir, log)
    names = {"naive": "Naive", "snaive24": "Seasonal naive (24 h)", "snaive168": "Seasonal naive (168 h)",
             "arima": f"ARIMA{tuple(sel['arima']['order'])}",
             "sarima": f"SARIMA{tuple(sel['sarima']['order'])}{tuple(sel['sarima']['seasonal_order'][:3])}_24"}

    # LSTM, several seeds
    lstm_keys = []
    lstm_info = []
    for seed in range(args.seeds):
        key = f"lstm_s{seed}"
        ck = os.path.join(args.results, "models", f"lstm_{name}_w{args.window}_seed{seed}.pt")
        model = LSTMForecaster(window=args.window, H=H, epochs=3 if args.quick else args.epochs,
                               tz=meta["tz"], country=meta["country"], seed=seed, log=log,
                               max_train=4000 if args.quick else None)
        if os.path.exists(os.path.join(out_dir, f"preds_{key}.npz")):
            preds[key] = run_model(key, model, y, idx, n_tr, origins, out_dir, log)
        else:
            preds[key] = run_model(key, model, y, idx, n_tr, origins, out_dir, log)
            model.save(ck, {"dataset": name, "history": model.history})
            json.dump({"history": model.history, "best_val_mse": model.best_val_mse, "n_params": model.n_params,
                       "train_seconds": model.train_seconds},
                      open(os.path.join(out_dir, f"{key}_train.json"), "w"), indent=1)
        lstm_info.append(json.load(open(os.path.join(out_dir, f"{key}_train.json"))))
        lstm_keys.append(key)
    names.update({k: f"LSTM seed {k[-1]}" for k in lstm_keys})
    # seed ensemble (mean of seeds); intervals = mean of the conformal bounds
    ens = {k: np.mean([preds[s_][k] for s_ in lstm_keys], axis=0) for k in preds[lstm_keys[0]]}
    preds["lstm"] = ens
    names["lstm"] = f"LSTM (w={args.window}, {args.seeds}-seed ensemble)"
    M["lstm_training"] = [{k: v for k, v in i.items() if k != "history"} for i in lstm_info]

    # ---------------------------------------------------------------- 3. evaluation
    Yday = np.stack([y[origins + h] for h in range(H)], axis=1)
    Yone = y[n_tr:]
    order = ["naive", "snaive24", "snaive168", "arima", "sarima", "lstm"]
    if name == "opsd_de":
        tso = pd.read_csv(os.path.join("data", "processed", "opsd_de_hourly.csv"), index_col=0)["tso_forecast"].values
        tday = np.stack([tso[origins + h] for h in range(H)], axis=1)
        preds["tso"] = {"day_mean": tday, "one_mean": tso[n_tr:]}
        names["tso"] = "ENTSO-E/TSO day-ahead forecast (official)"
    M["models"] = names

    def table(kind):
        rows = {}
        Y = Yday if kind == "day" else Yone
        for k in order + [k for k in lstm_keys] + (["tso"] if "tso" in preds else []):
            f = preds[k][f"{kind}_mean"]
            ok = ~np.isnan(f) & ~np.isnan(Y)
            r = point_metrics(Y[ok], f[ok], scale24)
            for a in ALPHAS:
                if f"{kind}_lo_{a}" in preds[k]:
                    r[f"PI{int(100 * (1 - a))}"] = interval_metrics(Y, preds[k][f"{kind}_lo_{a}"],
                                                                     preds[k][f"{kind}_hi_{a}"], a)
            rows[k] = r
        return rows

    M["one_step"] = table("one")
    M["day_ahead"] = table("day")
    M["day_ahead_by_h"] = {k: [float(np.nanmean(np.abs(Yday[:, h] - preds[k]["day_mean"][:, h]))) for h in range(H)]
                           for k in order + (["tso"] if "tso" in preds else [])}
    # LSTM seed spread
    for kind in ("one_step", "day_ahead"):
        seeds = [M[kind][k] for k in lstm_keys]
        M[kind + "_lstm_seed_mean_std"] = {m_: [float(np.mean([s_[m_] for s_ in seeds])),
                                                 float(np.std([s_[m_] for s_ in seeds]))]
                                           for m_ in ("MAE", "RMSE", "MAPE", "sMAPE", "MASE")}

    # Diebold-Mariano: LSTM vs every other model, day-ahead (daily mean loss, h=1 on daily series)
    def daily_loss(k):
        return np.sqrt(np.nanmean((Yday - preds[k]["day_mean"]) ** 2, axis=1))
    M["dm_tests_day_ahead"] = {}
    for k in ["naive", "snaive24", "snaive168", "arima", "sarima"] + (["tso"] if "tso" in preds else []):
        M["dm_tests_day_ahead"][k] = diebold_mariano(daily_loss("lstm"), daily_loss(k), h=1, power=1)
    M["dm_tests_one_step"] = {k: diebold_mariano(Yone - preds["lstm"]["one_mean"], Yone - preds[k]["one_mean"], h=1)
                              for k in ["naive", "snaive24", "snaive168", "arima", "sarima"]}

    # ---------------------------------------------------------------- 4. GARCH on SARIMA residuals
    log("[garch] GARCH(1,1) on one-step SARIMA residuals")
    sarima.fit(y[:n_tr]) if not hasattr(sarima, "res") else None
    tr_res = sarima.train_residuals()
    te_res = Yone - preds["sarima"]["one_mean"]
    g = garch_on_residuals(tr_res, te_res)
    sig_const = float(np.std(tr_res))
    g_out = {k: v for k, v in g.items() if k != "sigma_test"}
    for a in ALPHAS:
        lo_c, hi_c = gaussian_interval(preds["sarima"]["one_mean"], sig_const, a)
        lo_g, hi_g = gaussian_interval(preds["sarima"]["one_mean"], g["sigma_test"], a)
        g_out[f"PI{int(100 * (1 - a))}"] = {"constant_sigma": interval_metrics(Yone, lo_c, hi_c, a),
                                             "garch_sigma": interval_metrics(Yone, lo_g, hi_g, a),
                                             "sarima_model_based": M["one_step"]["sarima"][f"PI{int(100 * (1 - a))}"]}
    # does the GARCH sigma track the realised absolute error?
    g_out["corr_sigma_abs_err"] = float(np.corrcoef(g["sigma_test"], np.abs(te_res))[0, 1])
    M["garch"] = g_out
    np.savez_compressed(os.path.join(out_dir, "garch.npz"), sigma=g["sigma_test"], resid=te_res)
    log(f"   persistence a+b={g['persistence']:.3f}  ARCH-LM p={g['arch_lm']['p_value']:.2e}"
        f"  corr(sigma,|e|)={g_out['corr_sigma_abs_err']:.3f}")

    # ---------------------------------------------------------------- 5. save
    np.savez_compressed(os.path.join(out_dir, "eval_arrays.npz"), origins=origins, Yday=Yday,
                        index=np.array(idx.astype("int64")), y=y, n_tr=n_tr)
    json.dump(to_jsonable(M), open(os.path.join(res_dir, "metrics.json"), "w"), indent=2)
    write_tables(M, res_dir, order + (["tso"] if "tso" in preds else []), lstm_keys)
    log(f"[saved] {res_dir}/metrics.json")


def write_tables(M, res_dir, order, lstm_keys):
    u = M["unit"]
    lines = [f"# {M['title']}", "", f"Test period {M['test_start'][:10]} .. {M['end'][:10]} "
             f"({M['n_test']} hours, {M['n_origins']} day-ahead origins). Unit: {u}.", ""]
    for kind, title in (("one_step", "One-step-ahead (h = 1), every test hour"),
                        ("day_ahead", "Day-ahead (h = 1..24), origins at 00:00 UTC")):
        lines += [f"## {title}", "", f"| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |",
                  "|---|---|---|---|---|---|---|---|"]
        for k in order:
            r = M[kind][k]
            c80 = f"{r['PI80']['coverage']:.3f}" if "PI80" in r else "–"
            c95 = f"{r['PI95']['coverage']:.3f}" if "PI95" in r else "–"
            lines.append(f"| {M['models'][k]} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['MAPE']:.2f} | "
                         f"{r['sMAPE']:.2f} | {r['MASE']:.3f} | {c80} | {c95} |")
        ms = M[kind + "_lstm_seed_mean_std"]
        lines += ["", f"LSTM single seeds (mean ± std over {len(lstm_keys)}): MAE {ms['MAE'][0]:.2f} ± {ms['MAE'][1]:.2f}, "
                  f"RMSE {ms['RMSE'][0]:.2f} ± {ms['RMSE'][1]:.2f}, MAPE {ms['MAPE'][0]:.2f} ± {ms['MAPE'][1]:.2f} %", ""]
    open(os.path.join(res_dir, "results.md"), "w").write("\n".join(lines) + "\n")
    pd.DataFrame(M["day_ahead_by_h"], index=range(1, 25)).rename_axis("h").to_csv(
        os.path.join(res_dir, "mae_by_horizon.csv"))


if __name__ == "__main__":
    main()
