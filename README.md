# Energy Transition Prediction: Time-Series Forecasting of Electricity Load

**Forecasting electricity demand with ARIMA, SARIMA and LSTM (plus naive baselines and GARCH volatility), evaluated with leakage-free rolling-origin backtesting on real German grid data. The repo also includes *EnergyTripAI*, a dashboard that predicts household breaker trips before they happen.**

As grids move toward variable renewable generation (wind + solar covered 23 % of German demand in 2015 and 39 % in 2020), accurate load forecasting is essential for grid stability, generation scheduling and outage prevention. Full methodology, results and discussion: **[REPORT.md](REPORT.md)**. Start-to-end explanation for beginners and for a viva: **[docs/Project_Guide.pdf](docs/Project_Guide.pdf)**.

---

## Highlights

- **Real data**: German national load, hourly, 2015–2020 (50,400 values; Open Power System Data / ENTSO-E). A household (UCI, 34,589 h) is a second dataset
- Statistical (**ARIMA, SARIMA s = 24**) vs deep learning (**LSTM**, 3 seeds) vs **naive / seasonal-naive** baselines vs the **official TSO day-ahead forecast**
- Stationarity (**ADF, KPSS**), order selection (**ACF/PACF + AIC**), **GARCH(1,1)** for error volatility
- **Rolling-origin backtest**: one-step (h = 1, every test hour) and day-ahead (h = 1..24, 420 daily origins). Metrics: **MAE, RMSE, MAPE, sMAPE, MASE**; **80/95 % prediction intervals** (coverage, Winkler); **Diebold–Mariano** tests
- **Window-size ablation** (12–168 h, with and without calendar inputs) and a **7-day forecast beyond the data**
- **EnergyTripAI** (FastAPI + PyTorch): LSTM 10-minute power forecast, Bi-LSTM-with-attention trip classifier (Normal / Warning / Trip), appliance fault ranking, SHAP explanations, 0–100 stability score, Chart.js dashboard

## Key results (German load, test period Aug 2019 – Sep 2020)

| Model | One-step MAPE | Day-ahead MAPE | Day-ahead MASE |
|---|---|---|---|
| Naive | 3.57 % | 18.05 % | 2.329 |
| Seasonal naive (168 h) | 4.34 % | 4.34 % | 0.499 |
| ARIMA(2,0,2) | 1.86 % | 12.67 % | 1.535 |
| SARIMA(2,0,2)(1,1,1)₂₄ | **1.19 %** | 6.69 % | 0.786 |
| **LSTM** (w = 168 h + calendar) | 2.57 % | **2.97 %** | **0.343** |
| *Official TSO day-ahead forecast* | – | *2.87 %* | *0.337* |

- **One hour ahead, SARIMA is best**; **one day ahead, the LSTM is best of our models.** It beats every baseline and SARIMA (Diebold–Mariano p < 10⁻⁶) and comes within 0.1 points of the professional TSO forecast, which is significantly better (p = 0.02).
- Household: SARIMA ≈ LSTM day-ahead (MASE 0.658 vs 0.659), both better than all baselines.
- The original README's figures (LSTM MAPE 4.3 %, ARIMA 7.8 %) could not be reproduced: the original data was lost. See *Results reported in the original project* in REPORT.md for the comparison.
- EnergyTripAI (2010 test year, 15 A): macro-F1 **0.669** vs 0.659 for a persistence rule. It flags **27 %** of overload events 1–10 minutes before they start.

![Day-ahead MAE by horizon](docs/figures/mae_by_horizon.png)

## Pipeline

```mermaid
flowchart LR
    A[OPSD / UCI download] --> B[Cleaning<br/>UTC grid · gap filling]
    B --> C[ADF · KPSS · ACF/PACF]
    B --> F[Min-Max train-only<br/>calendar + holidays]
    C --> E1[ARIMA] & E2[SARIMA s=24]
    F --> E3[LSTM w=168, MIMO 24 h]
    B --> E0[Naive · seasonal naive]
    E2 --> G[GARCH on errors]
    E0 & E1 & E2 & E3 & G --> H[Rolling-origin backtest<br/>h=1 and h=1..24]
    H --> I[MAE · RMSE · MAPE · sMAPE · MASE<br/>PI coverage · Winkler · DM test]
```

## Project structure

```
├── scripts/
│   ├── download_data.py        # resumable download of OPSD + UCI (data/raw/)
│   ├── prepare_data.py         # cleaning -> data/processed/
│   ├── run_ablation.py         # LSTM window ablation
│   ├── run_all_experiments.sh  # reproduces every number in REPORT.md
│   ├── make_figures.py         # result figures
│   └── make_guide_figures.py   # explanatory diagrams
├── src/
│   ├── data.py                 # loaders, gap filling, calendar features, synthetic generator
│   ├── preprocessing.py        # split, Min-Max, ADF/KPSS, ACF/PACF
│   ├── models.py               # naive, seasonal naive, (S)ARIMA, LSTM, GARCH
│   ├── metrics.py              # MAE ... MASE, coverage, Winkler, Diebold-Mariano
│   ├── run_experiment.py       # full experiment for one dataset
│   └── forecast_future.py      # 7-day forecast beyond the data
├── energy-trip-ai/             # EnergyTripAI app (see energy-trip-ai/README.md)
│   ├── backend/                # FastAPI: routes/, services/, nets/, training/, saved_models/
│   ├── frontend/               # index.html, dashboard.html, style.css, script.js
│   └── data/                   # make_sample.py + two demo CSVs
├── results/                    # metrics.json / results.md per experiment, trained LSTMs
├── docs/                       # Project_Guide.pdf, build_guide_pdf.py, figures/
├── tests/                      # pytest (17 tests)
├── REPORT.md
└── requirements.txt
```

## Getting started

```bash
pip install -r requirements.txt
python scripts/download_data.py          # ~150 MB from data.open-power-system-data.org and archive.ics.uci.edu
python scripts/prepare_data.py
python src/run_experiment.py --dataset opsd_de          # ~30 min on a 4-core CPU
python src/run_experiment.py --dataset uci_household
python src/run_experiment.py --dataset synthetic --quick  # 1-minute sanity check, no download needed
pytest -q
```

`bash scripts/run_all_experiments.sh` reproduces everything (~3 h CPU). Re-runs resume from the cached predictions in `outputs/`.

**EnergyTripAI**

```bash
cd energy-trip-ai/backend
uvicorn main:app --port 8000
# open http://localhost:8000  and upload energy-trip-ai/data/sample_upload.csv
```

![EnergyTripAI dashboard](docs/figures/app_dashboard.png)

## Datasets

| Dataset | Content | Source |
|---|---|---|
| OPSD Time series v2020-10-06 | Hourly load, TSO day-ahead forecast, solar, wind for Germany (ENTSO-E Transparency) | https://doi.org/10.25832/time_series/2020-10-06 |
| UCI Individual household electric power consumption | 1-minute active power + 3 sub-meters, one house near Paris, 2006–2010 | https://doi.org/10.24432/C58K54 |

## Tech stack

Python · pandas · NumPy · statsmodels · arch · PyTorch · scikit-learn · SHAP · FastAPI · Chart.js · Matplotlib · ReportLab

## References

1. G. Box & G. Jenkins, *Time Series Analysis: Forecasting and Control*.
2. S. Hochreiter & J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 1997.
3. W. Kong et al., "Short-Term Residential Load Forecasting Based on LSTM," *IEEE Trans. Smart Grid*, 2019.
4. J. Taylor, "Short-term electricity demand forecasting using double seasonal exponential smoothing," 2003.
5. S. Smyl, "A hybrid method of exponential smoothing and recurrent neural networks," 2020.
6. T. Hong et al., "Global Energy Forecasting Competition 2012," 2014.
7. R. Hyndman & A. Koehler, "Another look at measures of forecast accuracy," 2006.

## Team

Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore

- Dodla Nithya Sai
- M. Vishnu Vardhan
- P. Sreekar Reddy
- S. Beena Reddy
