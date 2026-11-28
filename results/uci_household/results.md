# Single household near Paris, hourly mean active power (UCI)

Test period 2010-02-11 .. 2010-11-26 (6918 hours, 287 day-ahead origins). Unit: kW.

## One-step-ahead (h = 1), every test hour

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 0.39 | 0.60 | 45.52 | 38.05 | 0.587 | 0.845 | 0.973 |
| Seasonal naive (24 h) | 0.53 | 0.78 | 67.26 | 49.48 | 0.790 | 0.870 | 0.978 |
| Seasonal naive (168 h) | 0.55 | 0.80 | 73.11 | 52.14 | 0.821 | 0.840 | 0.975 |
| ARIMA(2, 0, 1) | 0.47 | 0.59 | 82.98 | 51.68 | 0.712 | 0.873 | 0.969 |
| SARIMA(2, 0, 2)(1, 1, 1)_24 | 0.35 | 0.50 | 47.47 | 37.31 | 0.528 | 0.890 | 0.968 |
| LSTM (w=168, 3-seed ensemble) | 0.41 | 0.56 | 55.87 | 43.54 | 0.615 | 0.866 | 0.972 |

LSTM single seeds (mean ± std over 3): MAE 0.42 ± 0.01, RMSE 0.57 ± 0.01, MAPE 56.86 ± 0.72 %

## Day-ahead (h = 1..24), origins at 00:00 UTC

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 0.66 | 0.93 | 66.56 | 69.55 | 0.992 | 0.888 | 0.987 |
| Seasonal naive (24 h) | 0.53 | 0.78 | 67.30 | 49.49 | 0.790 | 0.870 | 0.978 |
| Seasonal naive (168 h) | 0.55 | 0.80 | 73.06 | 52.17 | 0.821 | 0.840 | 0.974 |
| ARIMA(2, 0, 1) | 0.73 | 0.85 | 150.91 | 68.94 | 1.088 | 0.895 | 0.992 |
| SARIMA(2, 0, 2)(1, 1, 1)_24 | 0.44 | 0.61 | 63.36 | 45.47 | 0.658 | 0.901 | 0.974 |
| LSTM (w=168, 3-seed ensemble) | 0.44 | 0.60 | 62.78 | 45.66 | 0.659 | 0.870 | 0.971 |

LSTM single seeds (mean ± std over 3): MAE 0.44 ± 0.00, RMSE 0.60 ± 0.00, MAPE 63.46 ± 0.89 %

