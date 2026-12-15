import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats


def linear_trend(t, a, b):
    return a + b * t


def quadratic_trend(t, a, b, c):
    return a + b * t + c * (t ** 2)


def harmonic_quadratic_model(t, a, b, c, A1, B1, A2, B2):
    w = 2.0 * np.pi
    return (
        a
        + b * t
        + c * (t ** 2)
        + A1 * np.cos(w * t)
        + B1 * np.sin(w * t)
        + A2 * np.cos(2.0 * w * t)
        + B2 * np.sin(2.0 * w * t)
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> dict:
    residuals = y_true - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    r2 = float(1.0 - ss_res / ss_tot)
    n = len(y_true)
    aic = float(n * np.log(ss_res / n) + 2 * n_params)
    return {"rmse": rmse, "r2": r2, "aic": aic}


def run_analysis(clean_csv: str, summary_json: str, predictions_csv: str) -> dict:
    df = pd.read_csv(clean_csv)
    t = df["Decimal Date"].to_numpy() - df["Decimal Date"].iloc[0]
    y = df["Carbon Dioxide (ppm)"].to_numpy()

    popt_lin, _ = curve_fit(linear_trend, t, y)
    y_lin = linear_trend(t, *popt_lin)

    popt_quad, _ = curve_fit(quadratic_trend, t, y)
    y_quad = quadratic_trend(t, *popt_quad)

    popt_harm, _ = curve_fit(harmonic_quadratic_model, t, y)
    y_harm = harmonic_quadratic_model(t, *popt_harm)

    # FFT on detrended series to verify dominant seasonal period
    detrended = y - y_quad
    dt = 1.0 / 12.0  # monthly sampling in years
    fft_vals = np.fft.rfft(detrended)
    freqs = np.fft.rfftfreq(len(detrended), d=dt)
    power = np.abs(fft_vals) ** 2
    valid = freqs > 0.1
    dom_freq = float(freqs[valid][np.argmax(power[valid])])
    dom_period_years = float(1.0 / dom_freq)

    # Hypothesis test: compare annual growth rates (1959-1987 vs 1988-2017)
    annual = df.groupby("Year")["Seasonally Adjusted CO2 (ppm)"].mean().diff().dropna()
    early_rates = annual.loc[1959:1987].to_numpy()
    late_rates = annual.loc[1988:2017].to_numpy()
    t_stat, p_val = stats.ttest_ind(late_rates, early_rates, equal_var=False)

    # Seasonal amplitude by decade (max - min within each year)
    yearly_amp = df.groupby("Year")["Carbon Dioxide (ppm)"].apply(lambda s: s.max() - s.min())
    early_amp = yearly_amp.loc[1959:1987].to_numpy()
    late_amp = yearly_amp.loc[1988:2017].to_numpy()
    amp_t_stat, amp_p_val = stats.ttest_ind(late_amp, early_amp, equal_var=False)

    results = {
        "linear_params": {"a": float(popt_lin[0]), "b": float(popt_lin[1])},
        "quadratic_params": {"a": float(popt_quad[0]), "b": float(popt_quad[1]), "c": float(popt_quad[2])},
        "harmonic_params": {
            "a": float(popt_harm[0]),
            "b": float(popt_harm[1]),
            "c": float(popt_harm[2]),
            "A1": float(popt_harm[3]),
            "B1": float(popt_harm[4]),
            "A2": float(popt_harm[5]),
            "B2": float(popt_harm[6]),
        },
        "metrics": {
            "linear": compute_metrics(y, y_lin, 2),
            "quadratic": compute_metrics(y, y_quad, 3),
            "harmonic_quadratic": compute_metrics(y, y_harm, 7),
        },
        "fft": {
            "dominant_frequency_per_year": dom_freq,
            "dominant_period_years": dom_period_years,
        },
        "growth_rate_ttest": {
            "early_mean_ppm_per_yr": float(np.mean(early_rates)),
            "late_mean_ppm_per_yr": float(np.mean(late_rates)),
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
        },
        "seasonal_amplitude_ttest": {
            "early_mean_amp_ppm": float(np.mean(early_amp)),
            "late_mean_amp_ppm": float(np.mean(late_amp)),
            "t_statistic": float(amp_t_stat),
            "p_value": float(amp_p_val),
        },
    }

    Path(summary_json).parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json, "w") as f:
        json.dump(results, f, indent=2)

    out_df = df.copy()
    out_df["t_years"] = t
    out_df["pred_linear"] = y_lin
    out_df["pred_quadratic"] = y_quad
    out_df["pred_harmonic_quadratic"] = y_harm
    out_df["residual_harmonic"] = y - y_harm
    out_df.to_csv(predictions_csv, index=False)

    return results


if __name__ == "__main__":
    in_csv = sys.argv[1] if len(sys.argv) > 1 else "results/clean_co2.csv"
    out_json = sys.argv[2] if len(sys.argv) > 2 else "results/summary_metrics.json"
    out_csv = sys.argv[3] if len(sys.argv) > 3 else "results/predictions.csv"
    run_analysis(in_csv, out_json, out_csv)
