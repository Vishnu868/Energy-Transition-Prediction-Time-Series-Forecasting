# Energy Transition Prediction: Time-Series Forecasting of Electricity Load

**Project Report · Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore**

Dodla Nithya Sai · M. Vishnu Vardhan · P. Sreekar Reddy · S. Beena Reddy

---

## Abstract

Grids are moving to variable wind and solar generation; in Germany, wind + solar already covered 23 % of electricity demand in 2015 and 39 % in January–September 2020 (our data). Balancing such a system depends on accurate **load forecasts**. We compare statistical models (**ARIMA, SARIMA with a 24-hour season**) and deep learning (**LSTM**) against **naive and seasonal-naive baselines** and against the **official day-ahead forecast published by the German transmission system operators (TSOs)**. **GARCH(1,1)** models the volatility of the forecast errors. The main dataset is the real hourly German national load from Open Power System Data (ENTSO-E Transparency Platform, 2015–2020, 50,400 hours). A single household from the UCI repository (34,589 hours) is the second dataset. Evaluation is strictly leakage-free: chronological 80/20 split, parameters estimated on the training period only, and **rolling-origin backtesting** for one-step (h = 1, every test hour) and day-ahead (h = 1..24, 420 daily origins) forecasts. We report MAE, RMSE, MAPE, sMAPE and MASE, 80 %/95 % prediction-interval coverage and Winkler scores, and Diebold–Mariano tests.

On German load, **SARIMA is the best one-step model (MAPE 1.19 %, vs 3.57 % for the naive forecast)**. **The LSTM is the best of our day-ahead models (MAPE 2.97 %, MASE 0.343)**. It beats seasonal-naive-168 h (4.34 %) and SARIMA (6.69 %), with p < 10⁻⁶ for both. It is close to, but significantly behind, the TSOs' official forecast (2.87 %, DM p = 0.02). On the noisy household series, SARIMA and LSTM tie for day-ahead (MASE 0.658 vs 0.659, p = 0.23), and both beat every baseline. A companion app, **EnergyTripAI**, predicts household breaker trips with a Bi-LSTM-with-attention classifier. It reaches macro-F1 0.669 (persistence rule 0.659) and flags 27 % of overload events 1–10 minutes before they start. All numbers here were produced by the code in this repository; synthetic data is used only as a labelled sanity check.

## 1. Introduction

Electricity must be generated at the same moment it is consumed. System operators therefore schedule power plants, buy balancing energy and plan grid operation from **load forecasts**: one hour ahead for real-time balancing, and one day ahead for the day-ahead market. As coal and nuclear plants are replaced by weather-dependent wind and solar, the system gains flexibility needs. Load forecasting errors add directly to the renewable forecasting errors that operators must absorb, so accurate load forecasts are a building block of the energy transition. At the household level, short-term forecasts can warn residents before a breaker trips as electrification (heat pumps, EV charging, induction cooking) raises peak demand.

## 2. Problem Statement

> Given the history of hourly electricity load, how accurately can we forecast the next hour and the next day, and do deep-learning models beat classical statistical models and simple baselines when the evaluation is honest (no look-ahead, rolling origins, real data)?

A secondary problem: from minute-level household power, can we predict a breaker **overload (trip)** in the next 10 minutes early enough to act?

## 3. Objectives

1. Build a reproducible pipeline that downloads, cleans and analyses real public load data (stationarity: ADF, KPSS; ACF/PACF).
2. Implement ARIMA, SARIMA (s = 24) and LSTM forecasters exactly as specified in the original project, plus naive and seasonal-naive baselines, and GARCH for volatility.
3. Evaluate with rolling-origin backtesting and a full metric set (MAE, RMSE, MAPE, sMAPE, MASE), prediction intervals and significance tests.
4. Repeat the LSTM **window-size ablation** (12, 24, 48, 72 h, plus 168 h).
5. Produce a genuine out-of-sample forecast beyond the end of the data.
6. Rebuild **EnergyTripAI** (FastAPI + PyTorch): LSTM power forecaster, Bi-LSTM + attention trip classifier, appliance fault ranking, SHAP explanations, 0–100 stability score, dashboard.

## 4. Dataset

### 4.1 Choice of data and justification

The original project's dataset was lost; its README described about 50,000 samples of hourly electricity load with a daily (s = 24) season, and a household app at 230 V / 15 A trained on UK-DALE. We chose:

| Use | Dataset | Why |
|---|---|---|
| **Main forecasting** | **Open Power System Data (OPSD), "Time series" package v2020-10-06**, 60-minute CSV; column `DE_load_actual_entsoe_transparency` (German national load from the ENTSO-E Transparency Platform) | Real, public, well documented and widely used in research. Hourly load with **50,400 values (2015-01-01 to 2020-09-30)**, which matches the "≈50,000 samples, s = 24" of the original. It also contains the **TSOs' official day-ahead forecast** (a professional benchmark) and solar/wind generation (energy-transition context). Fits the "energy transition / grid" framing better than annual country statistics such as OWID or Ember, which are too short for hourly LSTM/SARIMA modelling. |
| Second forecasting dataset | **UCI "Individual household electric power consumption"** (id 235): one house near Paris, 1-minute readings Dec 2006 – Nov 2010, aggregated to 34,589 hourly means | Tests the same pipeline on a noisy, household-scale series. |
| **EnergyTripAI** | The same UCI data at **1-minute** resolution (2,049,280 valid minutes), with three sub-meters (kitchen, laundry, water-heater/AC) | European 230 V-class supply, matching the 230 V × 15 A breaker logic. Sub-meters enable appliance fault ranking. Replaces UK-DALE, whose host was not reachable from our environment and which is far larger. |

`scripts/download_data.py` downloads both files (resumable HTTP-Range downloads with retries and size checks); `scripts/prepare_data.py` produces the processed series. Raw data is not committed.

### 4.2 Cleaning

* All timestamps converted to **UTC** on a complete hourly grid; duplicates dropped.
* **Gap filling** (`src/data.py: fill_gaps`): gaps ≤ 3 h by time interpolation; longer gaps with the value one week earlier, which keeps the daily and weekly shape instead of drawing a straight line. German load had a single missing hour; the household had 1.25 % missing minutes, including multi-day outages.
* Household hours with fewer than 30 valid minutes are treated as missing before gap filling.
* The TSO forecast is kept raw and used only as a benchmark.

![Figure 1. The data: German national load with the test period shaded, the rising wind + solar share, and the household series.](docs/figures/dataset_overview.png)

![Figure 2. Mean daily load profile by weekday. Weekends (orange/red) are clearly different from weekdays in Germany, so a weekly (168 h) pattern exists on top of the daily one.](docs/figures/seasonality.png)

### 4.3 Exploratory analysis

The training series (German load, last 20,000 h) gives:

| Series | ADF stat (p) | KPSS stat (p) | Conclusion |
|---|---|---|---|
| Level | −17.11 (p < 10⁻²⁹) | 0.805 (p = 0.01) | ADF rejects a unit root, but KPSS rejects level-stationarity, so the series is trend/seasonally non-stationary |
| First difference | −24.27 (p ≈ 0) | 0.006 (p ≥ 0.10) | stationary |
| Seasonal difference (lag 24) | −24.76 (p ≈ 0) | 0.002 (p ≥ 0.10) | stationary, which motivates D = 1, s = 24 |

The household gives the same pattern (level: ADF −9.75, KPSS 2.11 with p = 0.01; both differences stationary). The ACF of German load is 0.97 at lag 1, 0.75 at lag 24 and **0.91 at lag 168**: the weekly correlation is even stronger than the daily one (Figure 3).

![Figure 3. ACF and PACF of the training series, with lags 24, 48 and 168 marked.](docs/figures/acf_pacf.png)

## 5. Methodology

![Figure 4. Pipeline.](docs/figures/guide_pipeline.png)

### 5.1 Split and leakage control

* Chronological split: first **80 % train** (DE: 2015-01-01 → 2019-08-08; 40,320 h), last **20 % test** (2019-08-08 → 2020-09-30; 10,080 h).
* Every parameter, including Min-Max scaling bounds, ARIMA orders and coefficients, LSTM weights, conformal residuals and GARCH parameters, is estimated on the training period only.
* **Rolling-origin backtest** (Figure 5). At each forecast origin *o* a model may use only *y₁..y₍ₒ₋₁₎*. Two protocols:
  * **One-step (h = 1)**: an origin at every test hour (10,080 forecasts).
  * **Day-ahead (h = 1..24)**: an origin every day at 00:00 UTC (420 days × 24 h).
* A unit test (`tests/test_forecasting.py::test_no_leakage_*`) changes all values after the origin by +1000 and checks that the forecasts do not change.

![Figure 5. Rolling-origin evaluation.](docs/figures/guide_rolling_origin.png)

### 5.2 Baselines

* **Naive (random walk)**: ŷ₍ₒ₊ₕ₎ = y₍ₒ₋₁₎
* **Seasonal naive**: ŷ₍ₒ₊ₕ₎ = y₍ₒ₊ₕ₋ₘ₎ with m = 24 (yesterday) and m = 168 (same hour last week)

Their prediction intervals are empirical quantiles of their own h-step errors on the training data.

### 5.3 ARIMA and SARIMA

ARIMA(p, d, q):

  φ(B)(1 − B)ᵈ yₜ = c + θ(B) εₜ,  φ(B) = 1 − φ₁B − … − φₚBᵖ,  θ(B) = 1 + θ₁B + … + θ_qB^q

which for d = 0 is the README's form yₜ = c + Σ φᵢ yₜ₋ᵢ + Σ θⱼ εₜ₋ⱼ + εₜ.

SARIMA(p, d, q)(P, D, Q)ₛ adds seasonal polynomials:

  φ(B) Φ(Bˢ) (1 − B)ᵈ (1 − Bˢ)ᴰ yₜ = θ(B) Θ(Bˢ) εₜ,  s = 24

* **Order selection by AIC** = 2k − 2 log L on the last 8 weeks (1,344 h) of the training period. ARIMA grid p ∈ {1,2,3}, q ∈ {0,1,2}, d = 0 (stationary per ADF); selected **ARIMA(2,0,2)**. SARIMA grid of five candidates with D = 1; selected **SARIMA(2,0,2)(1,1,1)₂₄** (AIC 21,124).
* Estimating on a recent window keeps the state-space fit tractable on CPU (a seasonal model with s = 24 has more than 50 states). At each origin the **fixed-parameter** model is re-filtered (Kalman filter) on the last 14 days, and its h-step forecasts and Gaussian intervals come from the state-space recursions (`statsmodels` SARIMAX).

### 5.4 LSTM

![Figure 6. LSTM forecaster.](docs/figures/guide_lstm.png)

LSTM cell, for input xₜ, hidden state hₜ, cell state Cₜ:

  fₜ = σ(W_f[hₜ₋₁, xₜ] + b_f), iₜ = σ(W_i[hₜ₋₁, xₜ] + b_i), oₜ = σ(W_o[hₜ₋₁, xₜ] + b_o)
  C̃ₜ = tanh(W_C[hₜ₋₁, xₜ] + b_C), Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ, hₜ = oₜ ⊙ tanh(Cₜ)

* **Input**: a sliding window of the last **w = 168 h** with 7 features per hour. These are the Min-Max-scaled load x′ = (x − x_min)/(x_max − x_min), using training min/max, plus 6 calendar features: sin/cos of the local hour, sin/cos of the day of week, a weekend/public-holiday flag (German or French holidays from the `holidays` package) and sin of the day of year.
* **Network**: 2-layer LSTM (64 units, dropout 0.2). The final hidden state h_T is concatenated with the **known-future calendar features of the 24 target hours**, then passed to Dense 128 (ReLU, dropout 0.2) and Dense 24. This is a direct multi-output (MIMO) forecast of the next 24 hours, with no recursive error feedback. 81,816 parameters.
* **Training**: MSE loss, Adam (lr 10⁻³, halved on plateau), batch 256, gradient clipping 1.0. Early stopping (patience 4, at most 20 epochs) on the last 10 % of the training period. Training samples are all hourly origins of the training period (about 36,000 windows). **Three seeds** are trained; the reported "LSTM" is the mean of the three forecasts, and single-seed mean ± std is also given.
* **Prediction intervals**: split-conformal. For each horizon h, the interval is ŷ ± q̂ₕ, where q̂ₕ is the ⌈(n+1)(1−α)⌉/n empirical quantile of the absolute validation errors.
* One-step forecasts use the first output of the same model at every test hour.

### 5.5 GARCH(1,1)

The one-step SARIMA errors εₜ are modelled as εₜ = σₜ zₜ, with zₜ Student-t and

  σₜ² = ω + α εₜ₋₁² + β σₜ₋₁²

The model is fitted on training residuals. On the test period the fitted parameters are fixed and the recursion runs forward, so σₜ uses information up to t − 1 only. We compare SARIMA ± z·σₜ intervals with constant-variance intervals. Engle's ARCH-LM test (24 lags) checks for volatility clustering. The original project applied GARCH to percentage changes of the load. Modelling the forecast errors instead answers the practically relevant question: *when are our forecasts less reliable?*

### 5.6 Metrics

For targets yᵢ, forecasts ŷᵢ and n test points:

* MAE = (1/n) Σ |yᵢ − ŷᵢ|
* RMSE = √[(1/n) Σ (yᵢ − ŷᵢ)²]
* MAPE = (100/n) Σ |yᵢ − ŷᵢ| / |yᵢ|
* sMAPE = (100/n) Σ 2|yᵢ − ŷᵢ| / (|yᵢ| + |ŷᵢ|)
* **MASE** = MAE / [(1/(T − m)) Σₜ₌ₘ₊₁ᵀ |yₜ − yₜ₋ₘ|], with m = 24 on the training data. MASE < 1 means the model beats the in-sample seasonal-naive forecast.
* Interval coverage = share of yᵢ inside [Lᵢ, Uᵢ]
* **Winkler score** = (U − L) + (2/α)(L − y)·1{y < L} + (2/α)(y − U)·1{y > U}. Lower is better; it rewards narrow intervals and penalises misses.
* **Diebold–Mariano test** with the Harvey–Leybourne–Newbold correction on the per-day RMSE (day-ahead) or the per-hour squared error (one-step). A negative statistic favours the LSTM.

### 5.7 EnergyTripAI

![Figure 7. EnergyTripAI architecture.](docs/figures/guide_app.png)

* **Limits**: P_max = V × I = 230 V × 15 A = **3,450 W**; P_warn = 0.8 P_max = 2,760 W (0.85 for commercial, 0.90 for industrial).
* **Labels** (look-ahead, i.e. early warning): the label at minute t is the worst state in minutes t+1..t+10. It is **Trip** if max P > P_max, **Warning** if max P > P_warn, and **Normal** otherwise.
* **Features** (10 per minute, all divided by P_max so the model learns the margin to the limit): power; 10-min mean, max and std; 60-min mean; first difference; a one-sided **CUSUM** Sₜ = max(0, Sₜ₋₁ + pₜ − μ₆₀,ₜ − k) with k = 0.05; the fraction of the last 30 min above P_warn; and sin/cos of the hour.
* **Forecaster**: 2-layer LSTM (64) mapping the last 60 minutes (power/3450 W, hour sin/cos) to the next 10 minutes; MSE loss; 8 epochs × 200k random windows.
* **Classifier**: bidirectional LSTM (64 per direction) with additive attention, eₜ = vᵀ tanh(W hₜ + b), aₜ = softmax(eₜ), c = Σ aₜ hₜ, then softmax(W_c c + b_c). Input is the last 10 minutes of features. Loss is cross-entropy with softened inverse-frequency class weights √(N / 3Nₖ); AdamW; the model with the best validation macro-F1 is kept.
* **Split**: train ≤ 2009-06-30, validation 2009-07 to 2009-12, **test = 2010** (456,418 windows: 90 % Normal, 4.2 % Warning, 5.7 % Trip).
* **Fault ranking**: for each sub-meter a, risk = share × (1 + max(0, z)) × (recent peak / P_max), where share is the appliance's fraction of the last 30 minutes of load and z the anomaly z-score of its recent mean.
* **SHAP**: `shap.GradientExplainer` (expected gradients) on the classifier, summed over the 10 time steps per feature.
* **Stability score** (heuristic) = 100 × [0.5(1 − P(Trip) − 0.5 P(Warning)) + 0.35·headroom + 0.15·calm], where headroom = clip(1 − max forecast / P_max, 0, 1) and calm = 1 − min(1, 2σ₆₀ / P_max).

## 6. Results

All results are for the test periods only. Units: MW (Germany) and kW (household).

### 6.1 Germany, one-step-ahead (h = 1, 10,080 forecasts)

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. |
|---|---|---|---|---|---|---|---|
| Naive | 1,879 | 2,463 | 3.57 | 3.59 | 0.414 | 0.821 | 0.966 |
| Seasonal naive (24 h) | 4,125 | 6,309 | 7.80 | 7.89 | 0.908 | 0.831 | 0.969 |
| Seasonal naive (168 h) | 2,268 | 3,887 | 4.34 | 4.30 | 0.499 | 0.801 | 0.959 |
| ARIMA(2,0,2) | 993 | 1,351 | 1.86 | 1.86 | 0.219 | 0.794 | 0.917 |
| **SARIMA(2,0,2)(1,1,1)₂₄** | **611** | **844** | **1.19** | **1.19** | **0.135** | 0.778 | 0.912 |
| LSTM (w = 168, 3-seed mean) | 1,335 | 1,796 | 2.57 | 2.55 | 0.294 | 0.767 | 0.928 |

LSTM single seeds: MAE 1,379 ± 26, MAPE 2.66 ± 0.04 %. For one hour ahead, the Kalman-filtered SARIMA, which updates on the latest observation, is clearly best; its advantage over the LSTM is significant (DM statistic +34.2 in favour of SARIMA, p < 10⁻²⁰⁰).

### 6.2 Germany, day-ahead (h = 1..24, 420 daily origins) — main result

| Model | MAE | RMSE | MAPE % | sMAPE % | MASE | PI80 cov. | PI95 cov. | Winkler 95 |
|---|---|---|---|---|---|---|---|---|
| Naive | 10,577 | 12,992 | 18.05 | 20.65 | 2.329 | 0.799 | 0.961 | 41,414 |
| Seasonal naive (24 h) | 4,125 | 6,309 | 7.80 | 7.89 | 0.908 | 0.830 | 0.969 | 34,076 |
| Seasonal naive (168 h) | 2,268 | 3,887 | 4.34 | 4.30 | 0.499 | 0.801 | 0.959 | 27,437 |
| ARIMA(2,0,2) | 6,969 | 8,861 | 12.67 | 12.80 | 1.535 | 0.771 | 0.940 | 36,950 |
| SARIMA(2,0,2)(1,1,1)₂₄ | 3,571 | 4,602 | 6.69 | 6.59 | 0.786 | 0.748 | 0.905 | 23,314 |
| **LSTM (w = 168, 3-seed mean)** | **1,556** | 2,142 | 2.97 | 2.92 | 0.343 | 0.730 | 0.910 | **12,700** |
| *TSO official day-ahead forecast* | 1,529 | **1,952** | **2.87** | **2.85** | **0.337** | – | – | – |

LSTM single seeds: MAE 1,587 ± 77, RMSE 2,176 ± 99, MAPE 3.03 ± 0.14 %.

**Diebold–Mariano (LSTM vs. …, per-day RMSE, n = 420):** naive −49.8, seasonal naive 24 h −13.6, seasonal naive 168 h −5.1, ARIMA −37.6, SARIMA −19.1 (all p < 10⁻⁶, LSTM better); **TSO +2.30 (p = 0.022, TSO better)**.

![Figure 8. Scaled error (MASE) of every model, one-step and day-ahead.](docs/figures/model_comparison.png)

![Figure 9. Day-ahead MAE by horizon. SARIMA and ARIMA are good for the first 2–3 hours and then drift; the LSTM is flat across the day and tracks the TSO forecast.](docs/figures/mae_by_horizon.png)

![Figure 10. One test week of day-ahead forecasts. SARIMA (s = 24) repeats a weekday profile into the weekend; the LSTM, which sees the calendar, does not.](docs/figures/forecast_examples.png)

![Figure 11. Monthly day-ahead MAPE. Errors rise in December/January (holidays) and during the COVID-19 lockdown of spring 2020, when demand fell suddenly.](docs/figures/monthly_error.png)

### 6.3 Household (UCI), 6,918 test hours / 287 daily origins

| Model | 1-step MAE | 1-step RMSE | 1-step MASE | Day-ahead MAE | Day-ahead RMSE | Day-ahead MASE | Day-ahead sMAPE % | PI95 cov. (day-ahead) |
|---|---|---|---|---|---|---|---|---|
| Naive | 0.39 | 0.60 | 0.587 | 0.66 | 0.93 | 0.992 | 69.6 | 0.987 |
| Seasonal naive (24 h) | 0.53 | 0.78 | 0.790 | 0.53 | 0.78 | 0.790 | 49.5 | 0.978 |
| Seasonal naive (168 h) | 0.55 | 0.80 | 0.821 | 0.55 | 0.80 | 0.821 | 52.2 | 0.974 |
| ARIMA(2,0,1) | 0.47 | 0.59 | 0.712 | 0.73 | 0.85 | 1.088 | 68.9 | 0.992 |
| **SARIMA(2,0,2)(1,1,1)₂₄** | **0.35** | **0.50** | **0.528** | **0.44** | 0.61 | **0.658** | **45.5** | 0.974 |
| LSTM (3-seed mean) | 0.41 | 0.56 | 0.615 | **0.44** | **0.60** | 0.659 | 45.7 | 0.971 |

Household MAPE is 45–150 % for every model, because the night-time base load is only 0.2–0.4 kW and dividing by it inflates percentage errors. MASE and MAE are the meaningful metrics here (full table in `results/uci_household/results.md`). Day-ahead, SARIMA and LSTM are statistically tied (DM p = 0.23). Both beat all baselines (p < 10⁻²⁸). One step ahead, SARIMA is best again (p < 10⁻³⁰).

### 6.4 Prediction intervals and GARCH

![Figure 12. Empirical coverage of the nominal 80 % and 95 % intervals (day-ahead).](docs/figures/interval_coverage.png)

* Empirical baseline intervals are well calibrated (by construction). The model-based SARIMA intervals and the conformal LSTM intervals **under-cover** on German load: 90–91 % for a nominal 95 % interval, and 73–75 % for 80 %. The test period contains COVID-19 and holiday periods that are more irregular than the validation period. Even so, the LSTM intervals are by far the most useful: mean 95 % width 6,564 MW vs 18,196 MW for seasonal naive 168 h, and the best Winkler score, 12,700 vs 27,437.
* On the household series all intervals are slightly conservative (97 % for a nominal 95 %).
* **GARCH**: the SARIMA one-step errors show strong volatility clustering (ARCH-LM = 357, p = 4 × 10⁻⁶¹ for Germany; p = 1.5 × 10⁻⁵ for the household). Fitted German parameters: α = 0.50, β = 0.17 (persistence 0.68), Student-t ν = 6.9. GARCH intervals keep coverage the same (95 %: 0.917 vs 0.915) but **improve the 95 % Winkler score from 4,950 to 4,460 (−10 %)**, because they widen when errors cluster. σₜ correlates with the realised absolute error (r = 0.27). On the household series the gain is small (Winkler 2.88 → 2.82).

![Figure 13. GARCH(1,1) conditional volatility bands around the one-step SARIMA errors.](docs/figures/garch_volatility.png)

### 6.5 LSTM window-size ablation (seed 0)

| Inputs | Window | val MSE | 1-step RMSE (MW) | 1-step MAPE % | Day-ahead RMSE (MW) | Day-ahead MAPE % |
|---|---|---|---|---|---|---|
| univariate | 12 | 0.00782 | 1,418 | **2.11** | 4,381 | 5.98 |
| univariate | 24 | 0.00486 | 1,618 | 2.42 | 3,742 | 5.25 |
| univariate | 48 | 0.00448 | 1,665 | 2.48 | 3,271 | 4.41 |
| univariate | 72 | 0.00478 | 1,758 | 2.58 | 3,449 | 4.65 |
| univariate | 168 | 0.00419 | 1,923 | 2.71 | 2,935 | 3.82 |
| + calendar | 12 | 0.00136 | 1,773 | 2.57 | **1,998** | **2.72** |
| + calendar | 24 | **0.00133** | 1,809 | 2.61 | 2,054 | 2.86 |
| + calendar | 48 | 0.00137 | 1,805 | 2.59 | 2,141 | 2.96 |
| + calendar | 72 | 0.00134 | 1,831 | 2.66 | 2,102 | 2.93 |
| + calendar | 168 | 0.00138 | 1,838 | 2.67 | 2,073 | 2.89 |

![Figure 14. Window ablation for both datasets.](docs/figures/window_ablation.png)

* **Univariate LSTM** (as in the original project): longer windows clearly help day-ahead forecasting (RMSE 4,381 → 2,935 MW from 12 h to 168 h), because a 168-h window contains last week's profile. For one step ahead, shorter windows are slightly better.
* **Calendar features matter much more than the window length**: with them, every window reaches 2.7–3.0 % day-ahead MAPE, and the differences between windows are within seed-to-seed noise (± 0.14 %). By validation loss, w = 24 would be selected; we kept w = 168, fixed in advance, for the main runs.
* Household: the window has little effect (day-ahead RMSE 0.60–0.64 kW); calendar inputs do not help there.

### 6.6 7-day out-of-sample forecast

`src/forecast_future.py` applies the trained day-ahead LSTMs **recursively** for 7 days beyond the last observation (1–7 Oct 2020). It calibrates intervals from the same procedure backtested at 58 weekly origins in the test period.

| 7-day backtest (58 origins) | MAPE % | MAE day 1 → day 7 (MW) |
|---|---|---|
| LSTM, recursive day-ahead | 4.82 | 2,203 → 1,911 |
| **Seasonal naive 168 h** | **4.40** | 2,561 → 1,414 |
| SARIMA, 168-step | 10.50 | 5,494 → 8,845 |

For a full week ahead, the recursive LSTM does **not** beat simply repeating last week. Feeding its own forecasts back accumulates error, and its day-ahead advantage holds only for the first day. A weekly model trained directly (H = 168) or a combination with seasonal naive would be the next step. The future forecast (Figure 15) correctly predicts lower load on Saturday 3 October 2020 (German Unity Day, a public holiday); SARIMA does not. These forecasts cannot be scored because the dataset ends on 30 September 2020.

![Figure 15. Forecast beyond the end of the data, with backtest-calibrated 80/95 % intervals.](docs/figures/future_forecast.png)

### 6.7 Synthetic sanity check (not real data)

On a synthetic series with known daily, weekly and annual seasonality plus AR(1) noise, the pipeline behaves as expected. Day-ahead MASE: LSTM 0.522 < seasonal naive 168 h 0.571 < SARIMA 0.865 < seasonal naive 24 h 0.959 < ARIMA 2.00 < naive 2.16. One-step: SARIMA 0.285 is best. LSTM 95 % interval coverage is 0.937. This only confirms that the code works; all conclusions above come from real data.

### 6.8 EnergyTripAI (UCI household, 2010 test year)

**Forecaster (60 min → 10 min), 91,284 test windows**

| Model | MAE (W) | RMSE (W) | MASE (1-step naive) |
|---|---|---|---|
| LSTM forecaster | 234 | **450** | 0.822 |
| Persistence (last value) | **221** | 489 | 0.777 |
| Mean of last 10 min | 288 | 549 | 1.013 |

At minute resolution household power behaves almost like a random walk with sudden jumps (appliances switching). The MSE-trained LSTM lowers RMSE by 8 %, because it handles large jumps better, but it does not beat persistence on MAE.

**Trip classifier (15 A, 456,418 test windows)**

| Model | Accuracy | Macro-F1 | Trip precision / recall | Warning precision / recall |
|---|---|---|---|---|
| **Bi-LSTM + attention** | 0.924 | **0.669** | 0.76 / **0.54** | 0.38 / 0.46 |
| Persistence rule (current state) | **0.936** | 0.659 | **0.91** / 0.46 | 0.54 / 0.31 |
| Logistic regression (same inputs) | 0.821 | 0.565 | 0.53 / 0.57 | 0.15 / 0.56 |
| Forecaster + thresholds | 0.930 | 0.620 | 0.91 / 0.38 | 0.43 / 0.30 |
| Majority class | 0.901 | 0.316 | – | – |

**Event level**: of 1,183 overload events in 2010 (each preceded by at least 10 normal minutes), the classifier raised a Trip alarm 1–10 minutes **before the onset** for 324 (**27.4 %**; median lead 2 min). The persistence rule cannot, by construction (0 %). The cost is 13.9 false alarms per day.

**Breaker scenarios** (the same models, with features and labels re-computed for other ratings): macro-F1 is 0.706 / 0.669 / 0.643 / 0.598 for 10 / 15 / 20 / 25 A, against 0.715 / 0.659 / 0.654 / 0.634 for persistence. Overloads are rarer at higher ratings (9.1 % → 0.2 % of minutes). Normalising features by P_max lets the model transfer, but it is only better than persistence at the 15 A rating it was trained on.

![Figure 16. EnergyTripAI: confusion matrix, comparison with baselines, breaker-rating scenarios.](docs/figures/energytripai_results.png)

![Figure 17. Global SHAP importance (Trip class): the current power level dominates, followed by the time of day and recent changes.](docs/figures/energytripai_shap.png)

![Figure 18. The dashboard on the demo file `energy-trip-ai/data/sample_upload.csv` (an overload starts 3 minutes after the file ends; the model reports Normal with P(Trip) = 23 % — a miss).](docs/figures/app_dashboard.png)

## 7. Results reported in the original project

The original README reported the following. The dataset, code and outputs behind these numbers were lost, so they **could not be reproduced or verified**.

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| ARIMA | 14.2 | 18.6 | 7.8 % |
| SARIMA | 11.9 | 16.4 | 6.1 % |
| LSTM | 9.1 | 13.5 | 4.3 % |

| Window | RMSE | MAE |
|---|---|---|
| 12 | 18.6 | 12.3 |
| 24 | 15.2 | 10.1 |
| 48 | 13.9 | 9.2 |
| 72 | 13.5 | 9.0 |

Stationarity: ADF −3.3917 (p = 0.0112), KPSS 0.3387 (p = 0.10), so both tests indicated a stationary series.

**Comparison with the reproduced results:**

* **Units and data differ.** The original numbers (MAE ≈ 9–14 with MAPE ≈ 4–8 %, so a mean level of roughly 200) come from an unknown ~50,000-sample load series. Ours are in MW for Germany and kW for a household, so the MAE/RMSE values cannot be compared directly; only MAPE-type metrics can.
* **Ranking.** The original found LSTM < SARIMA < ARIMA in error. We find the same ranking **for day-ahead forecasts** on German load (MAPE 2.97 < 6.69 < 12.67 %). For **one-step** forecasts SARIMA beats the LSTM (1.19 % vs 2.57 %), and on the household series SARIMA and LSTM tie. The original appears to have used one-step forecasts over an 80/20 split, and our one-step LSTM result does not support "LSTM is best" in that setting. The difference is most likely due to (a) the dataset, (b) our SARIMA being re-filtered at every origin (the original forecast the whole 20 % test block from a single origin, which handicaps ARIMA/SARIMA heavily — compare our day-ahead ARIMA), and (c) the original not reporting naive baselines.
* **Window ablation.** The original found a monotone improvement from 12 to 72 h. We reproduce this trend for the univariate LSTM in the **day-ahead** setting (RMSE 4,381 → 3,449 MW from 12 to 72 h, best at 168 h), but not one-step, where 12 h is best. With calendar features the window barely matters.
* **Stationarity.** We also find ADF rejecting a unit root. KPSS, however, rejects level-stationarity for both our series (p = 0.01); only after first or seasonal differencing do both tests agree. The original's "both stationary" result probably reflects a shorter or different series.
* **EnergyTripAI** had no reported metrics in the original README. All numbers in Section 6.8 are new.

## 8. Discussion

**Seasonality is the main signal, and the weekly cycle matters as much as the daily one.** Seasonal naive with m = 168 (4.34 %) beats SARIMA with s = 24 (6.69 %) day-ahead. SARIMA, conditioned on yesterday, cannot know that tomorrow is Saturday or a holiday (Figure 10), and its error grows to 6 GW by 07:00 when the morning ramp differs between weekdays and weekends. An LSTM that receives the calendar for the target day avoids this and halves the error again (2.97 %).

**The best model depends on the horizon.** For one hour ahead, a linear state-space model that updates on the latest observation is very hard to beat (SARIMA 1.19 %). For a whole day ahead, non-linear use of calendar information wins. For a week ahead, the recursive LSTM falls behind the simple weekly profile. "The LSTM is best" is therefore only true for the day-ahead task.

**Professional benchmark.** The official TSO forecast (2.87 %) is slightly but significantly better than our LSTM (2.97 %). TSOs use weather forecasts (temperature, cloud cover) and extensive holiday handling, which our univariate-plus-calendar model lacks. On the other hand, our model uses observations up to midnight, while the TSO forecast is made on the previous morning; the comparison is indicative, not perfectly fair. Being within 0.1 percentage points of the operational forecast with a CPU-trained 82k-parameter model is a solid result.

**Structural breaks.** The test period contains the COVID-19 lockdown (March–May 2020). German demand dropped sharply and every model's error rose (Figure 11). The LSTM's error stays elevated through June (3.7 % vs 2.2 % for the TSO forecast), because its weights were trained on pre-COVID behaviour. By July the weekly seasonal naive, which adapts to the new level within a week, is better than the LSTM (2.05 % vs 2.63 %). This, together with the under-coverage of intervals, shows why models should be refitted or monitored in production.

**Household load is mostly unpredictable noise at the hourly and minute level.** All models stay above MASE 0.5, and the minute-level LSTM forecaster cannot beat persistence on MAE. The trip classifier is useful as an early warning (27 % of events caught before onset) rather than as an accurate predictor, and its false-alarm rate would need tuning, e.g. by a probability threshold, for real use.

## 9. Limitations

* Single-country national load and a single household; no weather inputs.
* ARIMA/SARIMA parameters are estimated once on an 8-week window and not refitted during the test year (cheap and leakage-free, but conservative).
* The LSTM's early-stopping set and conformal-calibration set coincide (the last 10 % of training), which may make intervals slightly optimistic. The test period also contains a structural break.
* The TSO comparison is not perfectly like-for-like (information set and timing).
* EnergyTripAI labels are a simplified breaker model: any minute-mean above V·I counts as a trip, whereas real breakers follow time–current curves. The 230 V nominal value is used, while the measured household voltage averages 241 V.
* CPU training only; limited hyper-parameter search; three seeds.

## 10. Future Work

* Add weather forecasts (temperature, irradiance, wind) and richer holiday/bridge-day features; forecast residual load (load − wind − solar), which the dataset already contains.
* Direct 168-h multi-output and ensembles of LSTM with seasonal naive; Transformer models (Temporal Fusion Transformer) and gradient-boosted trees as further baselines.
* Periodic re-estimation and drift detection (e.g. after COVID-19); adaptive conformal intervals.
* EnergyTripAI: breaker time–current curves, decision thresholds tuned to a target false-alarm rate, streaming input (MQTT) and on-device deployment.

## 11. Reproducibility

```bash
pip install -r requirements.txt
bash scripts/run_all_experiments.sh        # downloads data and reproduces every number (~3 h on a 4-core CPU)
pytest -q                                  # 17 tests
```

`results/` contains every metric (`metrics.json`, `results.md`), the trained LSTM checkpoints (`results/models/`) and the EnergyTripAI evaluation; `energy-trip-ai/backend/saved_models/` holds the app models.

## References

1. G. E. P. Box, G. M. Jenkins, G. C. Reinsel, G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed., Wiley, 2015.
2. S. Hochreiter, J. Schmidhuber, "Long Short-Term Memory," *Neural Computation* 9(8), 1997.
3. W. Kong, Z. Y. Dong, Y. Jia, D. J. Hill, Y. Xu, Y. Zhang, "Short-Term Residential Load Forecasting Based on LSTM Recurrent Neural Network," *IEEE Trans. Smart Grid* 10(1), 2019.
4. J. W. Taylor, "Short-term electricity demand forecasting using double seasonal exponential smoothing," *J. Operational Research Society* 54, 2003.
5. S. Smyl, "A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting," *Int. J. Forecasting* 36(1), 2020.
6. T. Hong, P. Pinson, S. Fan, "Global Energy Forecasting Competition 2012," *Int. J. Forecasting* 30(2), 2014.
7. R. J. Hyndman, A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecasting* 22(4), 2006 (MASE).
8. F. X. Diebold, R. S. Mariano, "Comparing predictive accuracy," *J. Business & Economic Statistics* 13(3), 1995; D. Harvey, S. Leybourne, P. Newbold, *Int. J. Forecasting* 13(2), 1997.
9. T. Bollerslev, "Generalized autoregressive conditional heteroskedasticity," *J. Econometrics* 31, 1986.
10. V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005 (conformal prediction).
11. Open Power System Data, "Data Package Time series," version 2020-10-06, https://doi.org/10.25832/time_series/2020-10-06 (data from the ENTSO-E Transparency Platform).
12. G. Hébrail, A. Bérard, "Individual household electric power consumption," UCI Machine Learning Repository, 2012, https://doi.org/10.24432/C58K54.
13. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017 (SHAP).
14. D. Bahdanau, K. Cho, Y. Bengio, "Neural machine translation by jointly learning to align and translate," *ICLR*, 2015 (additive attention).
