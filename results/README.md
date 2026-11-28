# Results

Every file here was produced by the code in this repository on real data (except `synthetic/`).

| Folder | Content |
|---|---|
| `opsd_de/` | **Main result**: German national load. `metrics.json` (all metrics, stationarity, order selection, GARCH, DM tests), `results.md` (tables), `mae_by_horizon.csv` |
| `uci_household/` | Same experiment on the UCI household (hourly) |
| `synthetic/` | Synthetic sanity check (**not real data**) |
| `ablation_window/<dataset>/` | LSTM window ablation (`ablation.json`, `results.md`) |
| `future_forecast/` | 7-day forecast after 2020-09-30 (+ 7-day backtest) |
| `energytripai/` | EnergyTripAI evaluation (`metrics.json`), training histories |
| `models/` | Trained LSTM checkpoints: `lstm_<dataset>_w168_seed<k>.pt` (load with `models.LSTMForecaster.load`) |

Per-model predictions (`outputs/<dataset>/preds_*.npz`) are not committed; regenerate them with `src/run_experiment.py`.
