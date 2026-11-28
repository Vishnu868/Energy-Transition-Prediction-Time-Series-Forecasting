"""Forecasting models with a common rolling-origin interface.

Every model implements

    fit(y_train, index_train)                       -> self
    forecast_origins(y, index, origins, H, alphas) -> (mean (n, H), {alpha: (lo, hi)})
    one_step(y, index, start, alphas)              -> (mean (N-start,), {alpha: (lo, hi)})

``y`` is always the *full* series; a forecast made at origin ``o`` may only use ``y[:o]``.
That is what makes the evaluation leakage-free: parameters are estimated on the training
period only, and at test time the models just condition on the observations that would
have been available at the forecast origin.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from data import calendar_features
from preprocessing import MinMax

ALPHAS = (0.2, 0.05)                 # 80 % and 95 % prediction intervals


# =========================================================================== baselines
def _empirical_quantiles(err: np.ndarray, alphas) -> dict:
    """Per-horizon lower/upper error quantiles from a (n, H) matrix of training errors."""
    return {a: (np.nanquantile(err, a / 2, axis=0), np.nanquantile(err, 1 - a / 2, axis=0)) for a in alphas}


class Naive:
    """Random walk: every future value equals the last observation, f_{o+h} = y_{o-1}."""

    name = "Naive"

    def _point(self, y, origins, H):
        return np.repeat(y[origins - 1][:, None], H, axis=1)

    def fit(self, y_train, index_train=None, H: int = 24, alphas=ALPHAS):
        y_train = np.asarray(y_train, float)
        o = np.arange(max(self.min_history(), 1), len(y_train) - H + 1)
        target = np.stack([y_train[o + h] for h in range(H)], axis=1)
        err = target - self._point(y_train, o, H)
        self.q = _empirical_quantiles(err, alphas)
        return self

    def min_history(self):
        return 1

    def forecast_origins(self, y, index, origins, H, alphas=ALPHAS):
        y = np.asarray(y, float)
        mean = self._point(y, np.asarray(origins), H)
        return mean, {a: (mean + self.q[a][0][:H], mean + self.q[a][1][:H]) for a in alphas}

    def one_step(self, y, index, start, alphas=ALPHAS):
        o = np.arange(start, len(y))
        mean, iv = self.forecast_origins(y, index, o, 1, alphas)
        return mean[:, 0], {a: (lo[:, 0], hi[:, 0]) for a, (lo, hi) in iv.items()}


class SeasonalNaive(Naive):
    """f_{o+h} = y_{o+h-m}: the value at the same hour one season (24 h or 168 h) earlier."""

    def __init__(self, m: int = 24):
        self.m = m
        self.name = f"Seasonal naive (m={m})"

    def min_history(self):
        return self.m

    def _point(self, y, origins, H):
        # for h >= m the lag-m value is itself unknown at the origin -> repeat the last season
        return np.stack([y[origins - self.m + (h % self.m)] for h in range(H)], axis=1)


# =========================================================================== ARIMA / SARIMA
class SarimaModel:
    """(S)ARIMA via statsmodels SARIMAX.

    Parameters are estimated once on the last ``fit_window`` training points; at each
    forecast origin the fixed-parameter model is re-filtered on the most recent
    ``context`` observations (Kalman filter), and h-step forecasts + Gaussian intervals
    come from the state-space recursion.
    """

    def __init__(self, order=(2, 0, 2), seasonal_order=(0, 0, 0, 0), fit_window: int = 24 * 7 * 8,
                 context: int = 24 * 14, name: str | None = None):
        self.order, self.seasonal_order = tuple(order), tuple(seasonal_order)
        self.fit_window, self.context = fit_window, context
        s = self.seasonal_order
        self.name = name or (f"SARIMA{self.order}{s[:3]}_{s[3]}" if s[3] else f"ARIMA{self.order}")

    def _model(self, endog):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(endog, order=self.order, seasonal_order=self.seasonal_order, trend="c"
                       if self.order[1] == 0 and self.seasonal_order[1] == 0 else "n")

    def fit(self, y_train, index_train=None):
        y = np.asarray(y_train, float)[-self.fit_window:]
        self.center = float(np.mean(y))
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = self._model(y - self.center).fit(disp=False, maxiter=200)
        self.fit_seconds = time.time() - t0
        self.aic = float(self.res.aic)
        self.params = self.res.params
        return self

    def _apply(self, endog):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.res.apply(endog - self.center)

    def forecast_origins(self, y, index, origins, H, alphas=ALPHAS):
        y = np.asarray(y, float)
        mean = np.zeros((len(origins), H))
        iv = {a: (np.zeros((len(origins), H)), np.zeros((len(origins), H))) for a in alphas}
        for i, o in enumerate(origins):
            r = self._apply(y[max(0, o - self.context):o])
            fc = r.get_forecast(H)
            mean[i] = fc.predicted_mean + self.center
            for a in alphas:
                ci = np.asarray(fc.conf_int(alpha=a))
                iv[a][0][i], iv[a][1][i] = ci[:, 0] + self.center, ci[:, 1] + self.center
        return mean, iv

    def one_step(self, y, index, start, alphas=ALPHAS):
        y = np.asarray(y, float)
        b = max(0, start - self.context)
        r = self._apply(y[b:])
        pr = r.get_prediction(start=start - b)
        mean = np.asarray(pr.predicted_mean) + self.center
        iv = {}
        for a in alphas:
            ci = np.asarray(pr.conf_int(alpha=a))
            iv[a] = (ci[:, 0] + self.center, ci[:, 1] + self.center)
        self.one_step_se = np.asarray(pr.se_mean)
        return mean, iv

    def train_residuals(self, burn: int = 48):
        return np.asarray(self.res.resid)[burn:]


def select_order(y_train, candidates, fit_window, log=print):
    """Pick the (S)ARIMA order with the lowest AIC on the training window."""
    rows, best = [], None
    for order, sorder in candidates:
        m = SarimaModel(order, sorder, fit_window=fit_window)
        try:
            m.fit(y_train)
        except Exception as e:  # pragma: no cover - numerical failure of one candidate
            log(f"   {m.name}: failed ({e})")
            continue
        rows.append({"model": m.name, "order": list(order), "seasonal_order": list(sorder),
                     "aic": m.aic, "fit_seconds": round(m.fit_seconds, 1)})
        log(f"   {m.name:32s} AIC={m.aic:12.1f}  ({m.fit_seconds:.1f}s)")
        if best is None or m.aic < best.aic:
            best = m
    return best, rows


# =========================================================================== GARCH
def garch_on_residuals(train_resid, test_resid):
    """GARCH(1,1) for the conditional variance of one-step (S)ARIMA errors.

    Fitted on training residuals; on the test period the fitted parameters are fixed and
    the variance recursion sigma2_t = omega + a*e_{t-1}^2 + b*sigma2_{t-1} is run forward,
    so sigma_t uses information up to t-1 only.
    """
    from arch import arch_model
    from statsmodels.stats.diagnostic import het_arch

    train_resid, test_resid = np.asarray(train_resid, float), np.asarray(test_resid, float)
    scale = float(np.std(train_resid))
    am = arch_model(train_resid / scale, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(disp="off")
    full = np.concatenate([train_resid, test_resid]) / scale
    fixed = arch_model(full, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fix(res.params)
    sigma = np.asarray(fixed.conditional_volatility)[len(train_resid):] * scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm_stat, lm_p, _, _ = het_arch(train_resid, nlags=24)
    return {"params": {k: float(v) for k, v in res.params.items()}, "sigma_test": sigma,
            "nu": float(res.params.get("nu", np.inf)), "arch_lm": {"statistic": float(lm_stat), "p_value": float(lm_p)},
            "persistence": float(res.params["alpha[1]"] + res.params["beta[1]"])}


# =========================================================================== LSTM
class _LSTMNet:
    """Built lazily so that importing this module does not require torch."""

    @staticmethod
    def build(n_feat, n_cal, H, hidden=64, layers=2, dropout=0.2):
        import torch.nn as nn
        import torch

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                                    dropout=dropout if layers > 1 else 0.0)
                self.head = nn.Sequential(nn.Linear(hidden + H * n_cal, 128), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(128, H))

            def forward(self, x, fut):
                _, (h, _) = self.lstm(x)
                z = h[-1]
                if fut is not None and fut.shape[-1] > 0:
                    z = torch.cat([z, fut.flatten(1)], dim=1)
                return self.head(z)

        return Net()


class LSTMForecaster:
    """Sequence-to-vector LSTM: last ``window`` hours (+ calendar) -> next ``H`` hours.

    * input  x_t = [scaled load, 6 calendar features] over the look-back window
    * known-future calendar features of the H target hours are concatenated to h_T
    * multi-output (MIMO) head predicts all H steps at once (no error feedback)
    * split-conformal prediction intervals from validation residuals, per horizon
    """

    def __init__(self, window=168, H=24, hidden=64, layers=2, dropout=0.2, epochs=25, batch=256, lr=1e-3,
                 patience=4, use_calendar=True, tz="UTC", country=None, val_frac=0.1, seed=0,
                 max_train=None, log=print):
        self.__dict__.update(dict(window=window, H=H, hidden=hidden, layers=layers, dropout=dropout,
                                  epochs=epochs, batch=batch, lr=lr, patience=patience,
                                  use_calendar=use_calendar, tz=tz, country=country, val_frac=val_frac,
                                  seed=seed, max_train=max_train, log=log))
        self.name = f"LSTM (w={window}{', +calendar' if use_calendar else ', univariate'})"

    # ---- tensors
    def _prepare(self, y, index):
        z = self.scaler.transform(y).astype("float32")
        cal = calendar_features(index, self.tz, self.country) if self.use_calendar else np.zeros((len(y), 0), "float32")
        return z, cal

    def _batch(self, z, cal, origins):
        w, H = self.window, self.H
        idx = origins[:, None] + np.arange(-w, 0)[None, :]
        x = z[idx][..., None]
        if cal.shape[1]:
            x = np.concatenate([x, cal[idx]], axis=2)
        fidx = np.minimum(origins[:, None] + np.arange(H)[None, :], len(z) - 1)
        fut = cal[fidx] if cal.shape[1] else np.zeros((len(origins), H, 0), "float32")
        return x.astype("float32"), fut.astype("float32")

    def _targets(self, z, origins):
        return np.stack([z[origins + h] for h in range(self.H)], axis=1).astype("float32")

    def _predict_scaled(self, z, cal, origins, bs=2048):
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(origins), bs):
                x, fut = self._batch(z, cal, origins[i:i + bs])
                out.append(self.net(torch.from_numpy(x), torch.from_numpy(fut)).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.H))

    # ---- training
    def fit(self, y_train, index_train):
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)
        y_train = np.asarray(y_train, float)
        n = len(y_train)
        self.scaler = MinMax().fit(y_train)
        z, cal = self._prepare(y_train, index_train)
        n_val = int(n * self.val_frac)
        split = n - n_val
        tr_o = np.arange(self.window, split - self.H + 1)
        va_o = np.arange(split, n - self.H + 1)
        if self.max_train and len(tr_o) > self.max_train:
            tr_o = np.sort(rng.choice(tr_o, self.max_train, replace=False))
        Xv, Fv = self._batch(z, cal, va_o)
        Yv = self._targets(z, va_o)
        self.net = _LSTMNet.build(1 + cal.shape[1], cal.shape[1], self.H, self.hidden, self.layers, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
        loss_fn = torch.nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        self.history = []
        t0 = time.time()
        for ep in range(1, self.epochs + 1):
            self.net.train()
            perm = rng.permutation(tr_o)
            tot = 0.0
            for i in range(0, len(perm), self.batch):
                o = perm[i:i + self.batch]
                x, fut = self._batch(z, cal, o)
                yb = torch.from_numpy(self._targets(z, o))
                opt.zero_grad()
                loss = loss_fn(self.net(torch.from_numpy(x), torch.from_numpy(fut)), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(o)
            self.net.eval()
            with torch.no_grad():
                vl = float(loss_fn(self.net(torch.from_numpy(Xv), torch.from_numpy(Fv)), torch.from_numpy(Yv)))
            sched.step(vl)
            self.history.append({"epoch": ep, "train_mse": tot / len(perm), "val_mse": vl})
            self.log(f"   epoch {ep:2d}  train {tot / len(perm):.5f}  val {vl:.5f}  ({time.time() - t0:.0f}s)")
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_val_mse = best
        self.train_seconds = time.time() - t0
        # split-conformal calibration on the validation origins (absolute residuals per horizon)
        pred_v = self.scaler.inverse(self._predict_scaled(z, cal, va_o))
        true_v = self.scaler.inverse(Yv)
        self.cal_abs_err = np.abs(true_v - pred_v)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        return self

    def _conformal(self, alpha):
        n = len(self.cal_abs_err)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        return np.quantile(self.cal_abs_err, level, axis=0)

    def forecast_origins(self, y, index, origins, H=None, alphas=ALPHAS):
        y = np.asarray(y, float)
        z, cal = self._prepare(y, index)
        mean = self.scaler.inverse(self._predict_scaled(z, cal, np.asarray(origins)))
        return mean, {a: (mean - self._conformal(a), mean + self._conformal(a)) for a in alphas}

    def one_step(self, y, index, start, alphas=ALPHAS):
        o = np.arange(start, len(y))
        mean, iv = self.forecast_origins(y, index, o, self.H, alphas)
        return mean[:, 0], {a: (lo[:, 0], hi[:, 0]) for a, (lo, hi) in iv.items()}

    # ---- persistence
    def save(self, path, extra=None):
        import torch
        torch.save({"state_dict": self.net.state_dict(), "scaler": self.scaler.state(),
                    "cal_abs_err": self.cal_abs_err,
                    "config": {k: getattr(self, k) for k in ("window", "H", "hidden", "layers", "dropout",
                                                              "use_calendar", "tz", "country")},
                    **(extra or {})}, path)

    @classmethod
    def load(cls, path):
        import torch
        ck = torch.load(path, weights_only=False)
        m = cls(**ck["config"])
        m.scaler = MinMax()
        m.scaler.lo, m.scaler.hi = ck["scaler"]["lo"], ck["scaler"]["hi"]
        n_cal = 6 if m.use_calendar else 0
        m.net = _LSTMNet.build(1 + n_cal, n_cal, m.H, m.hidden, m.layers, m.dropout)
        m.net.load_state_dict(ck["state_dict"])
        m.cal_abs_err = ck["cal_abs_err"]
        return m


def gaussian_interval(mean, sigma, alpha):
    z = stats.norm.ppf(1 - alpha / 2)
    return mean - z * sigma, mean + z * sigma


def daily_origins(index: pd.DatetimeIndex, start: int, H: int, hour: int = 0) -> np.ndarray:
    """Positions >= start where the timestamp is ``hour``:00 UTC and H future points exist."""
    pos = np.arange(start, len(index) - H + 1)
    return pos[index[pos].hour == hour]
