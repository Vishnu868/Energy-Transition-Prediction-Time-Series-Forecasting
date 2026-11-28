"""Evaluate both EnergyTripAI models on the held-out 2010 test period (UCI household).

    python energy-trip-ai/backend/training/evaluate.py

* forecaster vs. persistence and 10-minute-mean baselines (MAE / RMSE / MASE per horizon)
* classifier vs. majority class, persistence rule and logistic regression
  (accuracy, macro-F1, per-class precision/recall, confusion matrix)
* event level: share of overload (trip) events flagged 1-10 min *before* onset, false alarms/day
* scenario analysis: the same models under 10, 15, 20 and 25 A breakers
* global SHAP feature importance
Writes results/energytripai/metrics.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from services import classifier as clf_service  # noqa: E402
from services import forecaster as fc_service  # noqa: E402
from services.feature_engineer import forecaster_inputs, valid_ends, windows  # noqa: E402
from services.label_generator import state  # noqa: E402
from training.common import class_counts, classification_data, load_minutes, split_positions  # noqa: E402


def cls_metrics(y, p, k=3):
    cm = np.zeros((k, k), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    per = {}
    for c in range(k):
        tp = cm[c, c]
        prec = tp / max(1, cm[:, c].sum())
        rec = tp / max(1, cm[c].sum())
        per[config.CLASSES[c]] = {"precision": float(prec), "recall": float(rec),
                                  "f1": float(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)),
                                  "support": int(cm[c].sum())}
    return {"accuracy": float(np.trace(cm) / cm.sum()), "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "balanced_accuracy": float(np.mean([v["recall"] for v in per.values()])), "per_class": per,
            "confusion": cm.tolist()}


def predict_classes(net, F, ends, seq_len, bs=16384):
    out = []
    with torch.no_grad():
        for i in range(0, len(ends), bs):
            out.append(torch.softmax(net(torch.from_numpy(windows(F, ends[i:i + bs], seq_len))), 1).numpy())
    return np.concatenate(out)


def event_metrics(power, ends, pred, p_max, horizon, minutes_per_day=1440):
    """Overload events = runs of minutes with power > P_max that start after >= 10 normal minutes."""
    over = power > p_max
    onset = np.where(over[1:] & ~over[:-1])[0] + 1
    pos = {e: i for i, e in enumerate(ends)}
    detected, leads, n = 0, [], 0
    for o in onset:
        if over[max(0, o - horizon):o].any():
            continue                                    # still inside a previous event
        flags = [k for k in range(1, horizon + 1) if (o - k) in pos and pred[pos[o - k]] == 2]
        if not any((o - k) in pos for k in range(1, horizon + 1)):
            continue
        n += 1
        if flags:
            detected += 1
            leads.append(max(flags))
    alarms = pred == 2
    false_alarm = alarms & ~np.array([over[e + 1:e + horizon + 1].any() for e in ends])
    days = len(ends) / minutes_per_day
    return {"events": int(n), "detected_before_onset": int(detected), "event_recall": detected / max(1, n),
            "median_lead_min": float(np.median(leads)) if leads else None,
            "false_alarms_per_day": float(false_alarm.sum() / days)}


def main():
    t0 = time.time()
    R = {}
    df = load_minutes()
    # ---------------------------------------------------------------- forecaster
    net_f, ck_f = fc_service.load()
    seq, pl, p_ref = ck_f["seq_len"], ck_f["pred_len"], ck_f["p_ref"]
    X = forecaster_inputs(df, p_ref)
    power = df["power"].values.astype(float)
    ends = valid_ends(df, seq, pl)
    tr, _, te = split_positions(df, ends)
    te = te[::5]
    with torch.no_grad():
        pred = np.concatenate([net_f(torch.from_numpy(windows(X, te[i:i + 8192], seq))).numpy()
                               for i in range(0, len(te), 8192)]) * p_ref
    Y = np.stack([power[te + h] for h in range(1, pl + 1)], axis=1)
    persist = np.repeat(power[te][:, None], pl, axis=1)
    mean10 = np.repeat(np.stack([power[te - k] for k in range(10)], 1).mean(1)[:, None], pl, axis=1)
    scale = float(np.mean(np.abs(np.diff(power[tr[::7]]))))         # in-sample 1-step naive MAE
    fc = {}
    for name, f in (("LSTM forecaster", pred), ("Persistence", persist), ("Mean of last 10 min", mean10)):
        e = Y - f
        fc[name] = {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
                    "MASE": float(np.mean(np.abs(e)) / scale),
                    "MAE_by_h": np.mean(np.abs(e), axis=0).round(2).tolist(),
                    "peak_state_accuracy": None}
    R["forecaster"] = {"test_windows": int(len(te)), "models": fc, "unit": "W"}
    print("forecaster:", {k: round(v["MAE"], 1) for k, v in fc.items()})

    # ---------------------------------------------------------------- classifier
    net_c, ck_c = clf_service.load()
    scen = {}
    for amps in (10, 15, 20, 25):
        _, F, L, ends_c, p_max, p_warn = classification_data(breaker=amps, seq_len=ck_c["seq_len"], df=df)
        trc, _, tec = split_positions(df, ends_c)
        y = L[tec].astype(int)
        proba = predict_classes(net_c, F, tec, ck_c["seq_len"])
        p_lstm = proba.argmax(1)
        p_persist = state(power[tec], p_max, p_warn)
        # forecaster-threshold rule on the test windows that also have forecaster inputs
        rows = {"Bi-LSTM + attention": cls_metrics(y, p_lstm),
                "Persistence rule (current state)": cls_metrics(y, p_persist),
                "Majority class (Normal)": cls_metrics(y, np.zeros_like(y))}
        if amps == 15:
            from sklearn.linear_model import LogisticRegression
            rng = np.random.default_rng(0)
            sub = rng.choice(trc, 200_000, replace=False)
            lr = LogisticRegression(max_iter=500, class_weight="balanced")
            lr.fit(windows(F, sub, ck_c["seq_len"]).reshape(len(sub), -1), L[sub].astype(int))
            p_lr = np.concatenate([lr.predict(windows(F, tec[i:i + 50000], ck_c["seq_len"]).reshape(-1, F.shape[1] *
                                   ck_c["seq_len"])) for i in range(0, len(tec), 50000)])
            rows["Logistic regression (same inputs)"] = cls_metrics(y, p_lr)
            fmask = np.isin(tec, te)                          # minutes where forecaster output exists
            ff = pred.max(1)
            p_fc = state(ff, p_max, p_warn)
            yf = L[te].astype(int)
            rows["Forecaster + thresholds (every 5th min)"] = cls_metrics(yf, p_fc)
            rows["Bi-LSTM + attention (same 5th-min subset)"] = cls_metrics(y[fmask], p_lstm[fmask])
            R["events_15A"] = {"Bi-LSTM + attention": event_metrics(power, tec, p_lstm, p_max, config.LABEL_HORIZON),
                               "Persistence rule": event_metrics(power, tec, p_persist, p_max, config.LABEL_HORIZON)}
            R["test_class_counts"] = class_counts(L, tec)
            np.savez_compressed(os.path.join(config.RESULTS_DIR, "classifier_test_15A.npz"),
                                y=y, proba=proba.astype("float16"))
            # global SHAP on 300 random test windows
            try:
                import shap
                sel = rng.choice(tec, 300, replace=False)
                bg = torch.from_numpy(windows(F, rng.choice(trc, 200, replace=False), ck_c["seq_len"]))
                xs = torch.from_numpy(windows(F, sel, ck_c["seq_len"]))
                sv = np.asarray(shap.GradientExplainer(net_c, bg).shap_values(xs, nsamples=100, rseed=0))
                if sv.ndim == 4 and sv.shape[-1] == 3:     # (N, T, F, C)
                    imp = np.abs(sv).sum(axis=1).mean(axis=0)          # (F, C)
                else:                                       # (C, N, T, F)
                    imp = np.abs(sv).sum(axis=2).mean(axis=1).T
                R["global_shap"] = {f: {c: float(imp[i, j]) for j, c in enumerate(config.CLASSES)}
                                    for i, f in enumerate(ck_c["features"])}
            except Exception as e:  # pragma: no cover
                R["global_shap"] = {"error": str(e)}
        scen[f"{amps}A"] = {"p_max_w": p_max, "test_class_counts": class_counts(L, tec),
                            "share_trip_minutes": float(np.mean(power[tec] > p_max)), "models": rows}
        print(f"{amps} A: macro-F1 LSTM {rows['Bi-LSTM + attention']['macro_f1']:.3f}  "
              f"persistence {rows['Persistence rule (current state)']['macro_f1']:.3f}", flush=True)
    R["classifier"] = scen["15A"]
    R["breaker_scenarios"] = {k: {"p_max_w": v["p_max_w"], "test_class_counts": v["test_class_counts"],
                                  "share_trip_minutes": v["share_trip_minutes"],
                                  "lstm_macro_f1": v["models"]["Bi-LSTM + attention"]["macro_f1"],
                                  "persistence_macro_f1": v["models"]["Persistence rule (current state)"]["macro_f1"],
                                  "lstm_trip_recall": v["models"]["Bi-LSTM + attention"]["per_class"]["Trip"]["recall"]}
                              for k, v in scen.items()}
    R["seconds"] = time.time() - t0
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    json.dump(R, open(os.path.join(config.RESULTS_DIR, "metrics.json"), "w"), indent=2)
    print("saved", os.path.join(config.RESULTS_DIR, "metrics.json"))


if __name__ == "__main__":
    main()
