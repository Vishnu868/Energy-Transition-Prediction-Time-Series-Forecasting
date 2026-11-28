# Germany national electricity load (ENTSO-E via OPSD)

Test period 2019-08-08 .. 2020-09-30 (10080 hours, 420 day-ahead origins). Unit: MW.

## One-step-ahead (h = 1), every test hour

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 1878.70 | 2463.10 | 3.57 | 3.59 | 0.414 | 0.821 | 0.966 |
| Seasonal naive (24 h) | 4125.03 | 6308.97 | 7.80 | 7.89 | 0.908 | 0.831 | 0.969 |
| Seasonal naive (168 h) | 2267.75 | 3886.99 | 4.34 | 4.30 | 0.499 | 0.801 | 0.959 |
| ARIMA(2, 0, 2) | 992.96 | 1351.18 | 1.86 | 1.86 | 0.219 | 0.794 | 0.917 |
| SARIMA(2, 0, 2)(1, 1, 1)_24 | 611.09 | 843.73 | 1.19 | 1.19 | 0.135 | 0.778 | 0.912 |
| LSTM (w=168, 3-seed ensemble) | 1334.83 | 1796.11 | 2.57 | 2.55 | 0.294 | 0.767 | 0.928 |
| ENTSO-E/TSO day-ahead forecast (official) | 1528.76 | 1952.02 | 2.87 | 2.85 | 0.337 | – | – |

LSTM single seeds (mean ± std over 3): MAE 1378.77 ± 25.76, RMSE 1849.15 ± 36.29, MAPE 2.66 ± 0.04 %

## Day-ahead (h = 1..24), origins at 00:00 UTC

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 10577.15 | 12991.70 | 18.05 | 20.65 | 2.329 | 0.799 | 0.961 |
| Seasonal naive (24 h) | 4125.03 | 6308.97 | 7.80 | 7.89 | 0.908 | 0.830 | 0.969 |
| Seasonal naive (168 h) | 2267.75 | 3886.99 | 4.34 | 4.30 | 0.499 | 0.801 | 0.959 |
| ARIMA(2, 0, 2) | 6969.17 | 8860.66 | 12.67 | 12.80 | 1.535 | 0.771 | 0.940 |
| SARIMA(2, 0, 2)(1, 1, 1)_24 | 3571.09 | 4602.13 | 6.69 | 6.59 | 0.786 | 0.748 | 0.905 |
| LSTM (w=168, 3-seed ensemble) | 1555.54 | 2142.01 | 2.97 | 2.92 | 0.343 | 0.730 | 0.910 |
| ENTSO-E/TSO day-ahead forecast (official) | 1528.76 | 1952.02 | 2.87 | 2.85 | 0.337 | – | – |

LSTM single seeds (mean ± std over 3): MAE 1587.28 ± 77.45, RMSE 2176.46 ± 98.88, MAPE 3.03 ± 0.14 %

