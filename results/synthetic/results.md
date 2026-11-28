# Synthetic hourly load (sanity check only)

Test period 2019-08-06 .. 2019-12-29 (3495 hours, 145 day-ahead origins). Unit: units.

## One-step-ahead (h = 1), every test hour

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 2.23 | 2.84 | 2.11 | 2.11 | 0.464 | 0.805 | 0.950 |
| Seasonal naive (24 h) | 4.59 | 6.09 | 4.39 | 4.38 | 0.956 | 0.807 | 0.957 |
| Seasonal naive (168 h) | 2.74 | 3.42 | 2.60 | 2.61 | 0.571 | 0.829 | 0.964 |
| ARIMA(3, 0, 2) | 1.86 | 2.44 | 1.76 | 1.77 | 0.388 | 0.811 | 0.953 |
| SARIMA(1, 0, 1)(0, 1, 1)_24 | 1.37 | 1.91 | 1.31 | 1.31 | 0.285 | 0.869 | 0.973 |
| LSTM (w=168, 3-seed ensemble) | 2.68 | 3.38 | 2.49 | 2.53 | 0.559 | 0.700 | 0.905 |

LSTM single seeds (mean ± std over 3): MAE 2.80 ± 0.19, RMSE 3.52 ± 0.22, MAPE 2.60 ± 0.16 %

## Day-ahead (h = 1..24), origins at 00:00 UTC

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 10.38 | 12.80 | 9.45 | 10.10 | 2.160 | 0.706 | 0.886 |
| Seasonal naive (24 h) | 4.61 | 6.10 | 4.41 | 4.40 | 0.959 | 0.807 | 0.957 |
| Seasonal naive (168 h) | 2.74 | 3.42 | 2.60 | 2.61 | 0.571 | 0.830 | 0.964 |
| ARIMA(3, 0, 2) | 9.59 | 12.03 | 8.64 | 9.16 | 1.996 | 0.561 | 0.757 |
| SARIMA(1, 0, 1)(0, 1, 1)_24 | 4.16 | 5.21 | 3.99 | 3.97 | 0.865 | 0.748 | 0.899 |
| LSTM (w=168, 3-seed ensemble) | 2.51 | 3.17 | 2.34 | 2.36 | 0.522 | 0.779 | 0.937 |

LSTM single seeds (mean ± std over 3): MAE 2.57 ± 0.09, RMSE 3.25 ± 0.11, MAPE 2.40 ± 0.08 %

