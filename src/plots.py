import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_figures(predictions_csv: str, out_dir: str) -> None:
    df = pd.read_csv(predictions_csv)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1: Keeling curve + Trend fits
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    ax.plot(df["Decimal Date"], df["Carbon Dioxide (ppm)"], label="Observed Monthly CO2", color="#1f77b4", lw=1.0, alpha=0.8)
    ax.plot(df["Decimal Date"], df["pred_linear"], label="Linear Trend Fit", color="#d62728", ls="--", lw=1.5)
    ax.plot(df["Decimal Date"], df["pred_quadratic"], label="Quadratic Trend Fit", color="#2ca02c", lw=1.8)
    ax.set_title("Mauna Loa Atmospheric CO2 Concentration and Secular Trend Models (1958–2017)")
    ax.set_xlabel("Year")
    ax.set_ylabel("CO2 Concentration (ppm)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig1_trend_fits.png")
    plt.close(fig)

    # Figure 2: Harmonic + Quadratic Fit Zoom & Residuals
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), dpi=300, sharex=True)
    ax1.plot(df["Decimal Date"], df["Carbon Dioxide (ppm)"], label="Observed CO2", color="#1f77b4", lw=1.0)
    ax1.plot(df["Decimal Date"], df["pred_harmonic_quadratic"], label="Quadratic + 2-Harmonic Fit", color="#ff7f0e", lw=1.0, alpha=0.9)
    ax1.set_ylabel("CO2 (ppm)")
    ax1.set_title("Harmonic + Quadratic Model Fit and Residuals")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.scatter(df["Decimal Date"], df["residual_harmonic"], s=8, color="#444444", alpha=0.7)
    ax2.axhline(0.0, color="#d62728", ls="--", lw=1.0)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Residual (ppm)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig2_harmonic_residuals.png")
    plt.close(fig)

    # Figure 3: FFT Power Spectrum of Detrended Series
    detrended = (df["Carbon Dioxide (ppm)"] - df["pred_quadratic"]).to_numpy()
    fft_vals = np.fft.rfft(detrended)
    freqs = np.fft.rfftfreq(len(detrended), d=1.0 / 12.0)
    power = np.abs(fft_vals) ** 2

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    ax.plot(freqs[1:], power[1:], color="#9467bd", lw=1.4)
    ax.axvline(1.0, color="#d62728", ls="--", lw=1.1, label="1.0 cycle/yr (Annual)")
    ax.axvline(2.0, color="#2ca02c", ls=":", lw=1.1, label="2.0 cycles/yr (Semi-annual)")
    ax.set_xlim(0, 6)
    ax.set_title("FFT Power Spectrum of Detrended Mauna Loa CO2 Series")
    ax.set_xlabel("Frequency (cycles / year)")
    ax.set_ylabel("Spectral Power")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig3_fft_spectrum.png")
    plt.close(fig)

    # Figure 4: Annual Growth Rate Acceleration
    annual_mean = df.groupby("Year")["Seasonally Adjusted CO2 (ppm)"].mean()
    growth_rate = annual_mean.diff().dropna()
    rolling_5yr = growth_rate.rolling(5, center=True).mean()

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    ax.bar(growth_rate.index, growth_rate.values, color="#8c969e", alpha=0.6, label="Annual Growth Rate (ppm/yr)")
    ax.plot(rolling_5yr.index, rolling_5yr.values, color="#d62728", lw=2.0, label="5-Year Rolling Mean")
    ax.set_title("Annual Atmospheric CO2 Growth Rate Acceleration (1959–2017)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Growth Rate (ppm / year)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_growth_rate.png")
    plt.close(fig)


if __name__ == "__main__":
    pred_path = sys.argv[1] if len(sys.argv) > 1 else "results/predictions.csv"
    fig_dir = sys.argv[2] if len(sys.argv) > 2 else "results"
    generate_figures(pred_path, fig_dir)
