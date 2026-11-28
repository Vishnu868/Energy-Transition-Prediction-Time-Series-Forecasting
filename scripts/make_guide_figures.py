"""Explanatory diagrams for the report and the PDF guide.

    python scripts/make_guide_figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
C = {"data": "#257de0", "prep": "#00b894", "stat": "#6a4ce2", "dl": "#f47230", "eval": "#ec4647",
     "app": "#f2a600", "grey": "#8c8c8c"}


def box(ax, x, y, w, h, text, color, fs=9, alpha=0.16):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=color,
                                alpha=alpha, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="none", ec=color,
                                lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#222")


def arrow(ax, x1, y1, x2, y2, color="#555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


def pipeline():
    fig, ax = canvas(13, 5.6)
    box(ax, 0.2, 2.2, 1.9, 1.2, "Public data\nOPSD (DE load)\nUCI household", C["data"])
    box(ax, 2.5, 2.2, 2.0, 1.2, "Cleaning\nUTC hourly grid\ngap filling\nduplicates", C["prep"])
    box(ax, 4.9, 3.6, 2.0, 1.2, "Analysis\nADF · KPSS\nACF · PACF", C["prep"])
    box(ax, 4.9, 0.8, 2.0, 1.2, "Features\nMin-Max (train only)\ncalendar + holidays", C["prep"])
    box(ax, 7.3, 4.3, 2.1, 1.0, "Baselines\nnaive · seasonal naive", C["grey"])
    box(ax, 7.3, 3.0, 2.1, 1.0, "ARIMA · SARIMA(s=24)\n(order by AIC)", C["stat"])
    box(ax, 7.3, 1.7, 2.1, 1.0, "LSTM (w = 168 h)\n3 seeds, MIMO 24 h", C["dl"])
    box(ax, 7.3, 0.4, 2.1, 1.0, "GARCH(1,1)\non SARIMA errors", C["stat"])
    box(ax, 9.8, 1.6, 1.6, 2.6, "Rolling-origin\nbacktest\n\nh = 1 (every hour)\nh = 1..24\n(daily at 00:00)",
        C["eval"])
    box(ax, 11.7, 2.9, 1.15, 1.3, "MAE · RMSE\nMAPE · sMAPE\nMASE", C["eval"], fs=8)
    box(ax, 11.7, 1.3, 1.15, 1.3, "PI coverage\nWinkler\nDM test", C["eval"], fs=8)
    arrow(ax, 2.1, 2.8, 2.5, 2.8)
    arrow(ax, 4.5, 3.0, 4.9, 4.0)
    arrow(ax, 4.5, 2.6, 4.9, 1.5)
    for y in (4.8, 3.5, 2.2, 0.9):
        arrow(ax, 6.9, 1.4 if y < 3 else 4.2, 7.3, y)
        arrow(ax, 9.4, y, 9.8, 2.9)
    arrow(ax, 11.4, 3.3, 11.7, 3.5)
    arrow(ax, 11.4, 2.5, 11.7, 2.0)
    ax.text(6.5, 0.05, "Every parameter is estimated on the first 80 % (training period); the last 20 % is only "
            "ever used as 'future' data.", ha="center", fontsize=9, color="#444", style="italic")
    save(fig, "guide_pipeline.png")


def rolling_origin():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 5.2)
    ax.axis("off")
    for r in range(5):
        y = 4.2 - r
        o = 60 + 6 * r
        ax.add_patch(Rectangle((0, y), 60, 0.6, fc="#257de0", alpha=0.25, lw=0))
        if o > 60:
            ax.add_patch(Rectangle((60, y), o - 60, 0.6, fc="#257de0", alpha=0.10, lw=0))
        ax.add_patch(Rectangle((o, y), 6, 0.6, fc="#f47230", alpha=0.8, lw=0))
        ax.text(o + 7, y + 0.3, f"origin {r + 1}: forecast next 24 h", va="center", fontsize=8.5)
    ax.axvline(60, color="#333", lw=1, ls="--")
    ax.text(30, 5.0, "training period (80 %): fit parameters, choose orders, train LSTM", ha="center", fontsize=9)
    ax.text(80, 5.0, "test period (20 %)", ha="center", fontsize=9)
    ax.text(0, -0.4, "dark blue = data used to fit the model;  light blue = test data that has *already happened* "
            "at that origin (used only as input);  orange = forecast target", fontsize=8.5, color="#444")
    save(fig, "guide_rolling_origin.png")


def lstm_arch():
    fig, ax = canvas(12, 4.4)
    box(ax, 0.2, 1.6, 2.2, 1.4, "Input window\nlast 168 hours\n× 7 features\n(load + 6 calendar)", C["data"])
    xs = [2.9, 4.0, 5.1, 6.2]
    for i, x in enumerate(xs):
        box(ax, x, 2.6, 0.8, 0.8, "LSTM\ncell" if i < 3 else "h_T", C["dl"], fs=8)
        box(ax, x, 1.2, 0.8, 0.8, "LSTM\ncell" if i < 3 else "h_T", C["dl"], fs=8)
        if i < 3:
            arrow(ax, x + 0.8, 3.0, x + 1.1, 3.0)
            arrow(ax, x + 0.8, 1.6, x + 1.1, 1.6)
        arrow(ax, x + 0.4, 2.0, x + 0.4, 2.6)
    ax.text(4.6, 3.7, "layer 2 (64 units)", ha="center", fontsize=8.5)
    ax.text(4.6, 0.85, "layer 1 (64 units), dropout 0.2", ha="center", fontsize=8.5)
    arrow(ax, 2.4, 2.3, 2.9, 1.6)
    box(ax, 7.4, 3.2, 2.0, 0.9, "known future calendar\n24 h × 6 features", C["prep"], fs=8)
    box(ax, 7.4, 1.6, 2.0, 1.2, "concat [h_T ; future]\nDense 128 + ReLU\nDropout 0.2", C["dl"], fs=8.5)
    arrow(ax, 7.0, 3.0, 7.4, 2.4)
    arrow(ax, 8.4, 3.2, 8.4, 2.8)
    box(ax, 9.9, 1.6, 1.9, 1.2, "Dense 24\n= next 24 hours\n(MIMO output)", C["eval"], fs=8.5)
    arrow(ax, 9.4, 2.2, 9.9, 2.2)
    ax.text(6, 0.2, "Loss: MSE on min-max scaled load · Adam (lr 1e-3, halved on plateau) · early stopping on the "
            "last 10 % of training · split-conformal intervals", ha="center", fontsize=8.5, color="#444")
    save(fig, "guide_lstm.png")


def app_arch():
    fig, ax = canvas(13, 4.8)
    box(ax, 0.2, 1.9, 1.7, 1.1, "CSV upload\n(timestamp, power,\nappliances)", C["data"], fs=8.5)
    box(ax, 2.3, 1.9, 1.7, 1.1, "Preprocessor\n1-min grid\ninterpolate ≤ 5 min", C["prep"], fs=8.5)
    box(ax, 4.4, 3.3, 2.0, 1.1, "LSTM forecaster\n60 min → next 10 min", C["dl"], fs=8.5)
    box(ax, 4.4, 1.9, 2.0, 1.1, "Feature engineer\n10 features / P_max\nrolling · CUSUM", C["prep"], fs=8.5)
    box(ax, 4.4, 0.5, 2.0, 1.1, "Fault detector\nsub-meter share\n× anomaly z", C["app"], fs=8.5)
    box(ax, 6.8, 1.9, 2.2, 1.1, "Bi-LSTM + attention\nNormal / Warning / Trip\n(next 10 min)", C["dl"], fs=8.5)
    box(ax, 9.4, 3.3, 1.8, 1.1, "SHAP\n(expected gradients)", C["stat"], fs=8.5)
    box(ax, 9.4, 1.9, 1.8, 1.1, "Stability score\n0-100", C["eval"], fs=8.5)
    box(ax, 11.5, 1.6, 1.4, 1.7, "FastAPI JSON\n→ Chart.js\ndashboard", C["app"], fs=8.5)
    arrow(ax, 1.9, 2.45, 2.3, 2.45)
    for y in (3.85, 2.45, 1.05):
        arrow(ax, 4.0, 2.45, 4.4, y)
    arrow(ax, 6.4, 2.45, 6.8, 2.45)
    arrow(ax, 9.0, 2.6, 9.4, 3.6)
    arrow(ax, 9.0, 2.45, 9.4, 2.45)
    arrow(ax, 6.4, 3.85, 10.0, 3.02)
    arrow(ax, 11.2, 2.45, 11.5, 2.45)
    arrow(ax, 11.2, 3.85, 11.5, 3.0)
    arrow(ax, 6.4, 1.05, 11.5, 1.9)
    ax.text(6.5, 4.6, "P_max = V × I_breaker = 230 V × 15 A = 3450 W ;  P_warn = 0.8 × P_max = 2760 W",
            ha="center", fontsize=9.5)
    save(fig, "guide_app.png")


def thresholds():
    rng = np.random.default_rng(3)
    t = np.arange(120)
    base = 600 + 300 * np.sin(t / 15) + rng.normal(0, 80, 120)
    base[60:75] += 2400
    base[90:96] += 3200
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t, base, color="#257de0", lw=1.4)
    ax.axhline(3450, color="#ec4647", ls="--", lw=1)
    ax.axhline(2760, color="#f2a600", ls="--", lw=1)
    ax.text(121, 3450, " P_max (Trip)", va="center", fontsize=8.5)
    ax.text(121, 2760, " P_warn (Warning)", va="center", fontsize=8.5)
    ax.axvspan(50, 60, color="#ec4647", alpha=0.08, lw=0)
    ax.text(55, 4150, "label at t=50 looks\n10 min ahead → Warning", ha="center", fontsize=8)
    ax.set_xlabel("minutes (illustrative)")
    ax.set_ylabel("W")
    ax.set_xlim(0, 135)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "guide_thresholds.png")


if __name__ == "__main__":
    pipeline()
    rolling_origin()
    lstm_arch()
    app_arch()
    thresholds()
