# LSTM window ablation: Single household near Paris, hourly mean active power (UCI)

| Inputs | Window (h) | val MSE (scaled) | 1-step RMSE (kW) | 1-step MAE | 1-step MAPE % | Day-ahead RMSE | Day-ahead MAE | Day-ahead MAPE % |
|---|---|---|---|---|---|---|---|---|
| univariate | 24 | 0.01467 | 0.51 | 0.37 | 50.66 | 0.62 | 0.47 | 72.08 |
| univariate | 72 | 0.01319 | 0.51 | 0.36 | 49.03 | 0.61 | 0.46 | 67.64 |
| univariate | 168 | 0.01292 | 0.52 | 0.37 | 49.33 | 0.60 | 0.44 | 63.01 |
| calendar | 24 | 0.01282 | 0.58 | 0.44 | 67.67 | 0.64 | 0.49 | 77.43 |
| calendar | 72 | 0.01267 | 0.56 | 0.41 | 56.14 | 0.60 | 0.45 | 65.26 |
| calendar | 168 | 0.01224 | 0.58 | 0.43 | 57.59 | 0.61 | 0.45 | 64.68 |
