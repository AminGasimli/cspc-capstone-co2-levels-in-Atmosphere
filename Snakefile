rule all:
    input:
        "results/summary_metrics.json",
        "results/fig1_trend_fits.png",
        "results/fig2_harmonic_residuals.png",
        "results/fig3_fft_spectrum.png",
        "results/fig4_growth_rate.png"

rule preprocess:
    input:
        "data/archive.csv"
    output:
        "results/clean_co2.csv"
    shell:
        "python src/preprocess.py {input} {output}"

rule analyze:
    input:
        "results/clean_co2.csv"
    output:
        summary="results/summary_metrics.json",
        preds="results/predictions.csv"
    shell:
        "python src/modeling.py {input} {output.summary} {output.preds}"

rule plot:
    input:
        "results/predictions.csv"
    output:
        "results/fig1_trend_fits.png",
        "results/fig2_harmonic_residuals.png",
        "results/fig3_fft_spectrum.png",
        "results/fig4_growth_rate.png"
    shell:
        "python src/plots.py {input} results"
