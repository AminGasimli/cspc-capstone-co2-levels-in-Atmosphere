import sys
from pathlib import Path
import pandas as pd


def clean_co2_data(input_csv: str, output_csv: str) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    df = df.sort_values("Decimal Date").reset_index(drop=True)
    # Linear interpolation on time-ordered CO2 series for small isolated gaps
    numeric_cols = [
        "Carbon Dioxide (ppm)",
        "Seasonally Adjusted CO2 (ppm)",
        "Carbon Dioxide Fit (ppm)",
        "Seasonally Adjusted CO2 Fit (ppm)",
    ]
    df_clean = df.copy()
    df_clean[numeric_cols] = df_clean[numeric_cols].interpolate(method="linear", limit_direction="both")
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_csv, index=False)
    return df_clean


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "data/archive.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "results/clean_co2.csv"
    clean_co2_data(in_path, out_path)
