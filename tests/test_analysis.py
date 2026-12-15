import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import clean_co2_data
from modeling import run_analysis


def test_clean_co2_data_removes_nans(tmp_path):
    out_csv = tmp_path / "clean.csv"
    df = clean_co2_data("data/archive.csv", str(out_csv))
    assert out_csv.exists()
    assert df["Carbon Dioxide (ppm)"].isnull().sum() == 0
    assert len(df) == 720


def test_modeling_metrics_and_dominant_period(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    summary_json = tmp_path / "summary.json"
    pred_csv = tmp_path / "pred.csv"

    clean_co2_data("data/archive.csv", str(clean_csv))
    res = run_analysis(str(clean_csv), str(summary_json), str(pred_csv))

    assert res["metrics"]["quadratic"]["rmse"] < res["metrics"]["linear"]["rmse"]
    assert res["metrics"]["harmonic_quadratic"]["rmse"] < res["metrics"]["quadratic"]["rmse"]
    assert abs(res["fft"]["dominant_period_years"] - 1.0) < 0.05
    assert res["growth_rate_ttest"]["p_value"] < 0.001
