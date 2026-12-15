# Mauna Loa Atmospheric CO2 Secular Acceleration and Seasonal Harmonic Analysis

## Overview
This repository implements an end-to-end reproducible computational analysis of monthly atmospheric $\text{CO}_2$ concentrations measured at the Mauna Loa Observatory (1958–2017) for the **CSPC Capstone Group Project (UFAZ)**.

## Research Question
1. Does atmospheric $\text{CO}_2$ concentration exhibit statistically significant non-linear (quadratic) acceleration compared to a constant linear growth rate?
2. Can a 2-harmonic seasonal model accurately capture the annual biological oscillation, and how does the seasonal amplitude evolve across decades?

## Repository Structure
```text
├── README.md
├── environment.yml
├── Snakefile
├── LICENSE
├── .gitignore
├── data/
│   └── archive.csv
├── src/
│   ├── preprocess.py
│   ├── modeling.py
│   └── plots.py
├── tests/
│   └── test_analysis.py
└── results/
```

## Setup & Reproduction
```bash
conda env create -f environment.yml
conda activate cspc-co2-capstone
pytest
snakemake --cores 1
```

## Team Contribution Statement
| Member | Role & Tasks |
| :--- | :--- |
| Member 1 | Data preprocessing, interpolation, and repository setup |
| Member 2 | Curve fitting (`scipy.optimize`) and FFT spectral analysis |
| Member 3 | Hypothesis testing, visualization (`matplotlib`), and `pytest` suite |
| Member 4 | LaTeX paper writing, literature review, and results interpretation |
