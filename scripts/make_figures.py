"""All result figures for README / REPORT (reads outputs/ and results/).

    python scripts/make_figures.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from data import load_dataset  # noqa: E402

OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)
# fixed colour per model (validated categorical reference palette); actuals in near-black
COL = {"actual": "#191919", "naive": "#8c8c8c", "snaive24": "#f47230", "snaive168": "#f2a600",
       "arima": "#ee7fac", "sarima": "#6a4ce2", "lstm": "#257de0", "tso": "#008a17"}
LABEL = {"naive": "Naive", "snaive24": "Seasonal naive 24 h", "snaive168": "Seasonal naive 168 h",
         "arima": "ARIMA", "sarima": "SARIMA", "lstm": "LSTM", "tso": "TSO official forecast"}
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                     "legend.frameon": False, "figure.dpi": 100, "lines.linewidth": 1.6})
DS = {"opsd_de": ("Germany (OPSD/ENTSO-E)", "MW"), "uci_household": ("Household (UCI)", "kW")}


def M(ds):
    return json.load(open(f"results/{ds}/metrics.json"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=150)
    plt.close(fig)
    print("wrote", name)


def preds(ds, key):
    d = np.load(f"outputs/{ds}/preds_{key}.npz")
    return {k: d[k] for k in d.files}


def lstm_ens(ds):
    ps = [preds(ds, f"lstm_s{i}") for i in range(3) if os.path.exists(f"outputs/{ds}/preds_lstm_s{i}.npz")]
    return {k: np.mean([p[k] for p in ps], axis=0) for k in ps[0]}


# --------------------------------------------------------------------------- data
def fig_dataset():
    de = pd.read_csv("data/processed/opsd_de_hourly.csv", index_col=0, parse_dates=True)
    uci = load_dataset("uci_household")
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.2))
    daily = de["load"].resample("D").mean() / 1000
    split = de.index[int(0.8 * len(de))]
    ax[0].plot(daily.index, daily.values, color=COL["lstm"], lw=0.9)
    ax[0].axvspan(split, de.index[-1], color="#f2a600", alpha=0.12, lw=0)
    ax[0].text(split, daily.max() * 0.99, "  test (last 20 %)", va="top", fontsize=9, color="#555")
    ax[0].set_ylabel("GW (daily mean)")
    ax[0].set_title("Germany: national electricity load, 2015-2020 (50,400 hourly values)", loc="left")
    share = (de["solar"] + de["wind"]).resample("YE").sum() / de["load"].resample("YE").sum() * 100
    ax[1].bar(share.index.year, share.values, color=COL["tso"], width=0.6)
    for x, v in zip(share.index.year, share.values):
        ax[1].text(x, v + 0.6, f"{v:.0f} %", ha="center", fontsize=9)
    ax[1].set_ylabel("% of load")
    ax[1].set_title("Energy-transition context: wind + solar generation as a share of German load "
                    "(2020 = Jan-Sep)", loc="left")
    ax[1].set_ylim(0, 45)
    du = uci.resample("D").mean()
    split_u = uci.index[int(0.8 * len(uci))]
    ax[2].plot(du.index, du.values, color=COL["sarima"], lw=0.8)
    ax[2].axvspan(split_u, uci.index[-1], color="#f2a600", alpha=0.12, lw=0)
    ax[2].set_ylabel("kW (daily mean)")
    ax[2].set_title("Household near Paris: mean active power, 2006-2010 (34,589 hourly values)", loc="left")
    save(fig, "dataset_overview.png")


def fig_seasonality():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, ds, tz in ((ax[0], "opsd_de", "Europe/Berlin"), (ax[1], "uci_household", "Europe/Paris")):
        s = load_dataset(ds)
        loc = s.tz_convert(tz)
        df = pd.DataFrame({"y": loc.values, "h": loc.index.hour, "d": loc.index.dayofweek})
        prof = df.groupby(["d", "h"]).y.mean().unstack(0)
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        cols = ["#257de0"] * 5 + ["#f47230", "#ec4647"]
        for d in range(7):
            a.plot(prof.index, prof[d] / (1000 if ds == "opsd_de" else 1), color=cols[d],
                   alpha=0.45 if d < 5 else 1, lw=1.2 if d < 5 else 2, label=names[d] if d in (0, 5, 6) else None)
        a.set_xlabel("hour of day (local time)")
        a.set_ylabel("GW" if ds == "opsd_de" else "kW")
        a.set_title(f"{DS[ds][0]}: mean daily profile by weekday", loc="left")
        a.set_xticks(range(0, 24, 3))
    ax[0].legend(title="weekdays = blue", fontsize=8)
    save(fig, "seasonality.png")


def fig_acf():
    fig, ax = plt.subplots(2, 2, figsize=(11, 5.5))
    for r, ds in enumerate(("opsd_de", "uci_household")):
        d = np.load(f"outputs/{ds}/acf_pacf.npz")
        for c, (key, name) in enumerate((("acf", "ACF"), ("pacf", "PACF"))):
            v = d[key]
            a = ax[r, c]
            a.vlines(range(len(v)), 0, v, color=COL["lstm"], lw=1)
            a.axhline(0, color="#888", lw=0.6)
            for L in (24, 48, 168):
                a.axvline(L, color="#f47230", lw=0.6, ls="--")
            a.set_title(f"{DS[ds][0]}: {name} (dashed: lags 24, 48, 168)", loc="left")
            a.set_xlabel("lag (hours)")
    save(fig, "acf_pacf.png")


# --------------------------------------------------------------------------- results
def fig_forecast_examples():
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        ev = np.load(f"outputs/{ds}/eval_arrays.npz")
        y, origins = ev["y"], ev["origins"]
        idx = load_dataset(ds).index
        k0 = 70 if ds == "opsd_de" else 60                      # one test week (7 consecutive days)
        sel = range(k0, k0 + 7)
        t = np.concatenate([np.arange(origins[i], origins[i] + 24) for i in sel])
        L = lstm_ens(ds)
        S = preds(ds, "sarima")
        N = preds(ds, "snaive168")
        div = 1000 if ds == "opsd_de" else 1
        a.fill_between(idx[t], L["day_lo_0.05"][list(sel)].ravel() / div, L["day_hi_0.05"][list(sel)].ravel() / div,
                       color=COL["lstm"], alpha=0.15, lw=0, label="LSTM 95 % interval")
        a.plot(idx[t], y[t] / div, color=COL["actual"], lw=1.8, label="actual")
        a.plot(idx[t], N["day_mean"][list(sel)].ravel() / div, color=COL["snaive168"], lw=1.2, label="seasonal naive 168 h")
        a.plot(idx[t], S["day_mean"][list(sel)].ravel() / div, color=COL["sarima"], lw=1.2, label="SARIMA")
        a.plot(idx[t], L["day_mean"][list(sel)].ravel() / div, color=COL["lstm"], lw=1.6, label="LSTM")
        a.set_ylabel("GW" if ds == "opsd_de" else "kW")
        a.set_title(f"{DS[ds][0]}: day-ahead forecasts for one test week (each day forecast at 00:00 UTC)", loc="left")
    ax[0].legend(ncol=5, fontsize=8.5, loc="upper left")
    save(fig, "forecast_examples.png")


def fig_horizon():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        m = M(ds)
        for k, v in m["day_ahead_by_h"].items():
            if k == "naive":
                continue
            v = np.array(v) / (1000 if ds == "opsd_de" else 1)
            a.plot(range(1, 25), v, color=COL[k], label=LABEL[k], lw=2.2 if k == "lstm" else 1.4,
                   ls="--" if k == "tso" else "-")
        a.set_xlabel("forecast horizon h (hours ahead of 00:00 UTC origin)")
        a.set_ylabel("MAE (GW)" if ds == "opsd_de" else "MAE (kW)")
        a.set_title(f"{DS[ds][0]}: day-ahead MAE by horizon", loc="left")
    ax[0].legend(fontsize=8)
    save(fig, "mae_by_horizon.png")


def fig_model_comparison():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        m = M(ds)
        keys = [k for k in ("naive", "snaive24", "snaive168", "arima", "sarima", "lstm", "tso") if k in m["day_ahead"]]
        x = np.arange(len(keys))
        one = [m["one_step"][k]["MASE"] for k in keys]
        day = [m["day_ahead"][k]["MASE"] for k in keys]
        a.bar(x - 0.19, one, 0.36, color="#9cc3f0", label="one-step (h = 1)")
        a.bar(x + 0.19, day, 0.36, color=COL["lstm"], label="day-ahead (h = 1..24)")
        for i, v in enumerate(day):
            a.text(i + 0.19, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
        a.axhline(1, color="#888", lw=0.8, ls="--")
        a.set_xticks(x, [LABEL[k].replace("Seasonal naive", "S-naive").replace("TSO official forecast", "TSO")
                         for k in keys], rotation=20, fontsize=8.5)
        a.set_ylabel("MASE (lower is better)")
        a.set_title(f"{DS[ds][0]}: MASE (1 = seasonal naive, train)", loc="left")
    ax[0].legend(fontsize=8)
    save(fig, "model_comparison.png")


def fig_intervals():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        m = M(ds)
        keys = ["naive", "snaive24", "snaive168", "arima", "sarima", "lstm"]
        for j, (lvl, nom) in enumerate((("PI80", 0.8), ("PI95", 0.95))):
            cov = [m["day_ahead"][k][lvl]["coverage"] for k in keys]
            a.scatter(np.arange(len(keys)) + (j - 0.5) * 0.25, cov, s=46, color=[COL[k] for k in keys],
                      marker="o" if j == 0 else "s", edgecolor="white", linewidth=1.5, zorder=3,
                      label=f"{int(nom * 100)} % interval")
            a.axhline(nom, color="#888", lw=0.8, ls="--")
        a.set_xticks(range(len(keys)), [LABEL[k].replace("Seasonal naive", "S-naive") for k in keys], rotation=20,
                     fontsize=8.5)
        a.set_ylim(0.3, 1.02)
        a.set_ylabel("empirical coverage")
        a.set_title(f"{DS[ds][0]}: PI coverage (dashed = nominal)", loc="left")
    ax[0].legend(fontsize=8, loc="lower left")
    save(fig, "interval_coverage.png")


def fig_garch():
    ds = "opsd_de"
    g = np.load(f"outputs/{ds}/garch.npz")
    ev = np.load(f"outputs/{ds}/eval_arrays.npz")
    idx = load_dataset(ds).index[int(ev["n_tr"]):]
    m = M(ds)["garch"]
    sl = slice(0, 24 * 60)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(idx[sl], g["resid"][sl], color="#8c8c8c", lw=0.6, label="one-step SARIMA error")
    ax.plot(idx[sl], 1.96 * g["sigma"][sl], color=COL["sarima"], lw=1.4, label="±1.96 σ_t (GARCH)")
    ax.plot(idx[sl], -1.96 * g["sigma"][sl], color=COL["sarima"], lw=1.4)
    ax.set_ylabel("MW")
    ax.set_title(f"Germany: GARCH(1,1) conditional volatility of SARIMA errors, first 60 test days "
                 f"(α+β = {m['persistence']:.2f})", loc="left")
    ax.legend(fontsize=8.5, loc="upper right")
    save(fig, "garch_volatility.png")


def fig_ablation():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        p = f"results/ablation_window/{ds}/ablation.json"
        if not os.path.exists(p):
            continue
        rows = json.load(open(p))
        div = 1000 if ds == "opsd_de" else 1
        for var, col in (("univariate", "#8c8c8c"), ("calendar", COL["lstm"])):
            r = sorted([x for x in rows if x["variant"] == var], key=lambda x: x["window"])
            w = [x["window"] for x in r]
            a.plot(w, [x["one_step"]["RMSE"] / div for x in r], color=col, ls="--", marker="o", ms=5,
                   label=f"{var}: one-step")
            a.plot(w, [x["day_ahead"]["RMSE"] / div for x in r], color=col, marker="s", ms=5,
                   label=f"{var}: day-ahead")
        a.set_xscale("log")
        a.set_xticks([12, 24, 48, 72, 168], ["12", "24", "48", "72", "168"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("look-back window (hours)")
        a.set_ylabel("RMSE (GW)" if ds == "opsd_de" else "RMSE (kW)")
        a.set_title(f"{DS[ds][0]}: LSTM window ablation", loc="left")
    ax[0].legend(fontsize=8)
    save(fig, "window_ablation.png")


def fig_monthly():
    ds = "opsd_de"
    ev = np.load(f"outputs/{ds}/eval_arrays.npz")
    origins, Yday = ev["origins"], ev["Yday"]
    idx = load_dataset(ds).index
    month = idx[origins].strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    m = M(ds)
    for k in ("snaive168", "sarima", "lstm", "tso"):
        f = lstm_ens(ds)["day_mean"] if k == "lstm" else (
            np.stack([pd.read_csv("data/processed/opsd_de_hourly.csv")["tso_forecast"].values[origins + h]
                      for h in range(24)], 1) if k == "tso" else preds(ds, k)["day_mean"])
        ape = pd.Series(np.nanmean(np.abs(Yday - f) / Yday, axis=1) * 100).groupby(month).mean()
        ax.plot(ape.index, ape.values, color=COL[k], marker="o", ms=4, label=LABEL[k], lw=2 if k == "lstm" else 1.3,
                ls="--" if k == "tso" else "-")
    ax.axvspan("2020-03", "2020-05", color="#ec4647", alpha=0.08, lw=0)
    ax.text("2020-03", ax.get_ylim()[1] * 0.95, " COVID-19 lockdown", fontsize=8.5, color="#a33", va="top")
    ax.set_ylabel("day-ahead MAPE (%)")
    ax.set_title("Germany: monthly day-ahead MAPE over the test period", loc="left", pad=24)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "monthly_error.png")


def fig_training():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, ds in zip(ax, ("opsd_de", "uci_household")):
        for s in range(3):
            p = f"outputs/{ds}/lstm_s{s}_train.json"
            if not os.path.exists(p):
                continue
            h = json.load(open(p))["history"]
            e = [x["epoch"] for x in h]
            a.plot(e, [x["train_mse"] for x in h], color="#8c8c8c", lw=1, label="train" if s == 0 else None)
            a.plot(e, [x["val_mse"] for x in h], color=COL["lstm"], lw=1.5, label="validation" if s == 0 else None)
        a.set_yscale("log")
        a.set_xlabel("epoch")
        a.set_ylabel("MSE (min-max scaled)")
        a.set_title(f"{DS[ds][0]}: LSTM training curves (3 seeds)", loc="left")
    ax[0].legend(fontsize=8.5)
    save(fig, "lstm_training.png")


def fig_future():
    p = "results/future_forecast/opsd_de_next7d.json"
    if not os.path.exists(p):
        return
    F = json.load(open(p))
    de = pd.read_csv("data/processed/opsd_de_hourly.csv", index_col=0, parse_dates=True)["load"]
    t = pd.to_datetime(F["times"])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    hist = de.iloc[-24 * 14:]
    ax.plot(hist.index, hist.values / 1000, color=COL["actual"], lw=1.4, label="observed (last 14 days)")
    L = F["forecast"]["lstm"]
    ax.fill_between(t, np.array(L["lo95"]) / 1000, np.array(L["hi95"]) / 1000, color=COL["lstm"], alpha=0.15, lw=0,
                    label="LSTM 95 % interval (backtest-calibrated)")
    ax.fill_between(t, np.array(L["lo80"]) / 1000, np.array(L["hi80"]) / 1000, color=COL["lstm"], alpha=0.25, lw=0,
                    label="LSTM 80 % interval")
    ax.plot(t, np.array(L["mean"]) / 1000, color=COL["lstm"], lw=1.8, label="LSTM (recursive day-ahead)")
    ax.plot(t, np.array(F["forecast"]["sarima"]["mean"]) / 1000, color=COL["sarima"], lw=1.1, label="SARIMA")
    ax.axvline(t[0], color="#888", lw=0.8, ls="--")
    ax.set_ylabel("GW")
    ax.set_title("Germany: 7-day forecast beyond the end of the data (1-7 Oct 2020; not scored)", loc="left")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    save(fig, "future_forecast.png")


def fig_synthetic():
    p = "results/synthetic/metrics.json"
    if not os.path.exists(p):
        return
    m = json.load(open(p))
    keys = ["naive", "snaive24", "snaive168", "arima", "sarima", "lstm"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(range(len(keys)), [m["day_ahead"][k]["MASE"] for k in keys], color=[COL[k] for k in keys], width=0.6)
    ax.set_xticks(range(len(keys)), [LABEL[k].replace("Seasonal naive", "S-naive") for k in keys], fontsize=8.5,
                  rotation=15)
    ax.set_ylabel("day-ahead MASE")
    ax.set_title("SYNTHETIC sanity check (not real data)", loc="left")
    save(fig, "synthetic_check.png")


# --------------------------------------------------------------------------- EnergyTripAI
def fig_energytripai():
    p = "results/energytripai/metrics.json"
    if not os.path.exists(p):
        return
    R = json.load(open(p))
    classes = ["Normal", "Warning", "Trip"]
    cm = np.array(R["classifier"]["models"]["Bi-LSTM + attention"]["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[0].grid(False)
    for i in range(3):
        for j in range(3):
            ax[0].text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j]):,})", ha="center", va="center", fontsize=8,
                       color="white" if cmn[i, j] > 0.55 else "#191919")
    ax[0].set_xticks(range(3), classes)
    ax[0].set_yticks(range(3), classes)
    ax[0].set_xlabel("predicted")
    ax[0].set_ylabel("true (next 10 min)")
    ax[0].set_title("Bi-LSTM confusion (15 A, 2010 test)", loc="left", fontsize=9.5)
    models = ["Bi-LSTM + attention", "Logistic regression (same inputs)", "Persistence rule (current state)",
              "Majority class (Normal)"]
    short = ["Bi-LSTM+att.", "Logistic reg.", "Persistence", "Majority"]
    f1 = [R["classifier"]["models"][k]["macro_f1"] for k in models]
    tr = [R["classifier"]["models"][k]["per_class"]["Trip"]["recall"] for k in models]
    x = np.arange(len(models))
    ax[1].bar(x - 0.19, f1, 0.36, color=COL["lstm"], label="macro-F1")
    ax[1].bar(x + 0.19, tr, 0.36, color=COL["snaive24"], label="Trip recall")
    for i in range(len(models)):
        ax[1].text(i - 0.19, f1[i] + 0.01, f"{f1[i]:.2f}", ha="center", fontsize=7.5)
        ax[1].text(i + 0.19, tr[i] + 0.01, f"{tr[i]:.2f}", ha="center", fontsize=7.5)
    ax[1].set_xticks(x, short, fontsize=8.5)
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8)
    ax[1].set_title("Classifier vs. baselines", loc="left", fontsize=9.5)
    sc = R["breaker_scenarios"]
    amps = list(sc)
    ax[2].plot([int(a[:-1]) for a in amps], [sc[a]["lstm_macro_f1"] for a in amps], marker="o", color=COL["lstm"],
               label="Bi-LSTM macro-F1")
    ax[2].plot([int(a[:-1]) for a in amps], [sc[a]["persistence_macro_f1"] for a in amps], marker="s",
               color="#8c8c8c", label="persistence macro-F1")
    ax2 = [sc[a]["share_trip_minutes"] * 100 for a in amps]
    for a_, v in zip(amps, ax2):
        ax[2].text(int(a_[:-1]), 0.05, f"{v:.1f} %\nover", ha="center", fontsize=7.5, color="#555")
    ax[2].set_ylim(0, 1)
    ax[2].set_xticks([10, 15, 20, 25])
    ax[2].set_xlabel("breaker rating (A) at 230 V  (text: % of minutes over P_max)")
    ax[2].legend(fontsize=8, loc="upper right")
    ax[2].set_title("Scenario: other breaker ratings", loc="left", fontsize=9.5)
    save(fig, "energytripai_results.png")
    if isinstance(R.get("global_shap"), dict) and "error" not in R["global_shap"]:
        g = R["global_shap"]
        feats = sorted(g, key=lambda f: -g[f]["Trip"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.barh(range(len(feats))[::-1], [g[f]["Trip"] for f in feats], color=COL["lstm"], height=0.6)
        ax.set_yticks(range(len(feats))[::-1], feats)
        ax.set_xlabel("mean |SHAP| for the Trip class (300 test windows)")
        ax.set_title("EnergyTripAI: global feature importance", loc="left")
        save(fig, "energytripai_shap.png")


if __name__ == "__main__":
    for f in (fig_dataset, fig_seasonality, fig_acf, fig_forecast_examples, fig_horizon, fig_model_comparison,
              fig_intervals, fig_garch, fig_ablation, fig_monthly, fig_training, fig_future, fig_synthetic,
              fig_energytripai):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, "-", e)
