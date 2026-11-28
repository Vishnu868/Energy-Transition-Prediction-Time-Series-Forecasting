"""Unit tests for the forecasting library (run: pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from data import calendar_features, fill_gaps, synthetic_series
from metrics import coverage, diebold_mariano, mae, mape, mase_scale, rmse, smape, winkler
from models import LSTMForecaster, Naive, SarimaModel, SeasonalNaive, daily_origins
from preprocessing import MinMax, chrono_split, stationarity_tests


@pytest.fixture(scope="module")
def series():
    return synthetic_series(n=24 * 7 * 20, seed=1)


def test_metrics_known_values():
    y, f = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert mae(y, f) == pytest.approx(15)
    assert rmse(y, f) == pytest.approx(np.sqrt((100 + 400) / 2))
    assert mape(y, f) == pytest.approx(10.0)
    assert smape(y, f) == pytest.approx(100 * np.mean([20 / 210, 40 / 380]))
    assert mase_scale(np.arange(50.0), m=24) == pytest.approx(24.0)


def test_interval_metrics():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert coverage(y, y - 1, y + 1) == 1.0
    assert winkler(y, y - 1, y + 1, 0.05) == pytest.approx(2.0)
    assert winkler(np.array([5.0]), np.array([0.0]), np.array([1.0]), 0.1) == pytest.approx(1 + 20 * 4)


def test_dm_test_detects_better_model():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 500), rng.normal(0, 2, 500)
    r = diebold_mariano(e_good, e_bad)
    assert r["statistic"] < 0 and r["p_value"] < 0.01


def test_fill_gaps_short_and_long():
    idx = pd.date_range("2020-01-01", periods=24 * 21, freq="h", tz="UTC")
    s = pd.Series(np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + 10, index=idx)
    t = s.copy()
    t.iloc[100:102] = np.nan                         # short gap -> interpolation
    t.iloc[300:330] = np.nan                         # long gap -> value one week earlier
    out = fill_gaps(t)
    assert not out.isna().any() and len(out) == len(s)
    np.testing.assert_allclose(out.iloc[300:330].values, s.iloc[300 - 168:330 - 168].values)


def test_chrono_split_and_scaler(series):
    tr, te = chrono_split(series, 0.8)
    assert tr.index.max() < te.index.min() and len(tr) + len(te) == len(series)
    sc = MinMax().fit(tr.values)
    z = sc.transform(tr.values)
    assert z.min() == pytest.approx(0) and z.max() == pytest.approx(1)
    np.testing.assert_allclose(sc.inverse(z), tr.values)


def test_stationarity_white_noise_vs_random_walk():
    rng = np.random.default_rng(0)
    wn = stationarity_tests(rng.normal(size=2000))
    rw = stationarity_tests(np.cumsum(rng.normal(size=2000)))
    assert wn["ADF"]["stationary"] and wn["KPSS"]["stationary"]
    assert not rw["ADF"]["stationary"] and not rw["KPSS"]["stationary"]


def test_calendar_features_shape_and_holiday():
    idx = pd.date_range("2019-12-24", periods=72, freq="h", tz="UTC")
    f = calendar_features(idx, "Europe/Berlin", "DE")
    assert f.shape == (72, 6)
    local = idx.tz_convert("Europe/Berlin")
    assert f[(local.day == 25) & (local.hour == 12), 4][0] == 1.0     # Christmas is a holiday


def test_seasonal_naive_is_exact_on_periodic_series():
    y = np.tile(np.arange(24.0), 30)
    m = SeasonalNaive(24).fit(y[:500])
    mean, iv = m.forecast_origins(y, None, np.array([600, 624]), 24)
    np.testing.assert_allclose(mean, np.stack([y[600:624], y[624:648]]))
    assert Naive().fit(y[:500]).forecast_origins(y, None, np.array([600]), 3)[0][0].tolist() == [y[599]] * 3


def _no_leakage(model, y, idx, origin):
    a, _ = model.forecast_origins(y, idx, np.array([origin]), 24)
    y2 = y.copy()
    y2[origin:] += 1000.0                             # change only the future
    b, _ = model.forecast_origins(y2, idx, np.array([origin]), 24)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_no_leakage_baselines_and_sarima(series):
    y, idx = series.values, series.index
    n_tr = int(0.8 * len(y))
    _no_leakage(SeasonalNaive(168).fit(y[:n_tr]), y, idx, n_tr + 30)
    s = SarimaModel((1, 0, 1), (0, 1, 1, 24), fit_window=24 * 7 * 3).fit(y[:n_tr])
    _no_leakage(s, y, idx, n_tr + 30)
    mean, iv = s.forecast_origins(y, idx, daily_origins(idx, n_tr, 24)[:3], 24)
    assert mean.shape == (3, 24) and np.all(iv[0.05][0] < mean) and np.all(iv[0.05][1] > mean)


def test_lstm_learns_and_does_not_leak(series):
    y, idx = series.values, series.index
    n_tr = int(0.8 * len(y))
    m = LSTMForecaster(window=48, H=24, epochs=4, hidden=16, batch=128, log=lambda *a: None).fit(y[:n_tr], idx[:n_tr])
    origins = daily_origins(idx, n_tr, 24)
    mean, iv = m.forecast_origins(y, idx, origins, 24)
    truth = np.stack([y[origins + h] for h in range(24)], axis=1)
    naive = Naive().fit(y[:n_tr]).forecast_origins(y, idx, origins, 24)[0]
    assert mae(truth, mean) < mae(truth, naive)               # beats the random walk on synthetic data
    assert np.all(iv[0.05][1] - iv[0.05][0] >= iv[0.2][1] - iv[0.2][0])
    _no_leakage(m, y, idx, n_tr + 30)
    one, _ = m.one_step(y, idx, n_tr)
    assert one.shape == (len(y) - n_tr,)


def test_daily_origins_are_midnight(series):
    o = daily_origins(series.index, 100, 24)
    assert np.all(series.index[o].hour == 0) and o.min() >= 100 and o.max() + 24 <= len(series)
