#!/usr/bin/env bash
# Reproduces every number in REPORT.md (CPU, about 3-4 hours in total).
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/download_data.py                      # OPSD (130 MB) + UCI household (20 MB zip)
python scripts/prepare_data.py                       # -> data/processed/

# 1) main forecasting experiments (baselines, ARIMA, SARIMA, LSTM x3 seeds, GARCH)
python src/run_experiment.py --dataset opsd_de
python src/run_experiment.py --dataset uci_household
python src/run_experiment.py --dataset synthetic     # sanity check (synthetic, labelled as such)

# 2) LSTM window ablation
python scripts/run_ablation.py --dataset opsd_de --windows 12 24 48 72 168 --variants univariate calendar
python scripts/run_ablation.py --dataset uci_household --windows 24 72 168 --variants univariate calendar

# 3) future (out-of-sample) forecast beyond the last observation
python src/forecast_future.py --dataset opsd_de --days 7

# 4) EnergyTripAI: household trip-prediction models
python energy-trip-ai/backend/training/train_forecaster.py
python energy-trip-ai/backend/training/train_classifier.py
python energy-trip-ai/backend/training/evaluate.py

# 5) figures for README / REPORT and the PDF guide
python scripts/make_figures.py
python scripts/make_guide_figures.py
python docs/build_guide_pdf.py
