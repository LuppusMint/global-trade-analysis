# Global Trade Analysis: Macroeconomic Decomposition, Tariff Econometrics, and Log-Scale Forecasting

**[Interactive Macroeconomic Atlas (GitHub Pages)](https://luppusmint.github.io/global-trade-analysis/)**

A reproducible quantitative macroeconomic pipeline built on **World Bank Open Data (API v2, CC BY 4.0)** covering `217` sovereign/territory economies and `79` World Bank aggregates from `1990` to `2025`. The repository combines bounded **DuckDB SQL** analytics over canonical Parquet, strict dimensional unit contracts, non-parametric trend and structural break inference, **Two-Way Fixed Effects (TWFE)** panel econometrics with Arellano clustered standard errors, and **expanding-window rolling-origin forecasting** in log space.

---

## Key Empirical Findings (Verified from `reports/metrics/`)

| Analytical Domain | Metric / Test | Verified Result | Source Artifact |
|---|---|---|---|
| **Nominal vs. Real Trade** | World exports (`WLD`, `1990–2024`) | Nominal `7.50x` (`$4.33T -> $32.47T`); Real 2015 US$ `4.36x` (`$6.19T -> $27.01T`); Deflator `69.88 -> 120.21` | `reports/metrics/verified_summary.json` |
| **Multipolarity & Cohort Control** | Balanced cohort (`N=149`, `1995–2024`) | $N_{\text{eff}} = 19.65 \to 22.68$ (`+3.03`, 95% CI `[-5.30, +14.13]`); Gini `0.827 -> 0.788` (`-0.040`, CI `[-0.075, +0.005]`) | `reports/metrics/concentration_bootstrap_ci.csv` |
| **Non-Parametric Trends** | Theil-Sen + Hamed-Rao MK + BH FDR | `139 / 162` sovereign economies (`85.8%`) significant at $q < 0.05$ after autocorrelation adjustment | `reports/metrics/trends_theil_sen_hamed_rao.csv` |
| **Shocks & Structural Breaks** | MAD Shocks & QLR Sup-Wald (`1991–2024`) | `2009` (`-9.60%`, $M=-5.16$) and `2020` (`-8.52%`, $M=-4.73$); QLR $\sup F = 1.242$ (`2008`, bootstrap $p=0.929$) | `reports/metrics/structural_breaks.json` |
| **Tariffs & Panel TWFE** | Applied weighted tariffs (`1990–2022`) | Mean fell `12.46% -> 5.64%` (`2022`); 2022 Spearman $\rho = -0.517$ ($p=2.9\times 10^{-10}$); TWFE attenuates to $-0.0634$ ($p=0.161$) | `reports/metrics/panel_twfe_results.json` |
| **Rolling-Origin Backtest** | `405` forecasts/model (`h=1..3`, `15` series) | `DampedHolt` leads (`MASE=2.016`, `sMAPE=8.66%`); `Ensemble` leads `Winkler=0.564` (`92.8%` cov); **`11/11` unseen `2025`** in 95% PI | `reports/metrics/forecast_summary_by_model.csv` |

---

## Interactive Web Atlas & Technical Documentation

- **Live Web Application (GitHub Pages):** [https://luppusmint.github.io/global-trade-analysis/](https://luppusmint.github.io/global-trade-analysis/) — static Plotly.js + KaTeX workbench with zero cold-start latency, covering global choropleths, cohort-controlled concentration, TWFE tables, country explorer, inspectable DuckDB SQL, and interactive 2025–2029 forecasts.
- **[01_MATHEMATICAL_AND_STATISTICAL_METHODOLOGY.md](docs/01_MATHEMATICAL_AND_STATISTICAL_METHODOLOGY.md):** Formal definitions of dimensional invariance, HHI/entropy/Gini, Hamed-Rao variance inflation, QLR wild bootstrap, TWFE Arellano clustered SEs, log-scale Jensen retransformation, and Winkler/HLN Diebold-Mariano scoring.
- **[02_DATA_PIPELINE_AND_VALIDATION.md](docs/02_DATA_PIPELINE_AND_VALIDATION.md):** World Bank API v2 ingestion schema, reporting maturity cutoffs (`2024` complete trade, `2025` provisional, `2022` tariff cutoff), CPU-only DuckDB resource limits, and SHA-256 provenance verification.
- **[03_EMPIRICAL_FINDINGS_AND_FORECAST_EVALUATION.md](docs/03_EMPIRICAL_FINDINGS_AND_FORECAST_EVALUATION.md):** Full empirical findings, identification caveats, rolling-origin CV tables, and unseen `2025` provisional out-of-sample audit.

---

## Reproducible Quickstart (`uv` + Python 3.12)

```bash
git clone https://github.com/LuppusMint/global-trade-analysis.git
cd global-trade-analysis

# 1. Create Python 3.12 environment and install pinned dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt

# 2. Run the full analytical pipeline over verified Parquet data (or re-fetch from World Bank API v2)
.venv/bin/python scripts/run_analysis_pipeline.py
# Optional full re-ingestion from API:
# .venv/bin/python scripts/fetch_world_bank_data.py
```

### Verification & Local Atlas Preview

```bash
# Lint, unit/contract/anti-leakage tests, and local HTTP preview of GitHub Pages bundle
.venv/bin/ruff check src scripts tests
.venv/bin/pytest -q
.venv/bin/python -m http.server 8080 -d site
```

---

## Repository Structure

```text
global-trade-analysis/
├── .github/workflows/                 # CI (ruff + pytest) and GitHub Pages deployment
├── data/processed/
│   ├── world_bank_trade.parquet       # Canonical tidy dataset (68,408 rows)
│   ├── economies.parquet              # Official economy catalog (217 sovereigns, 79 aggregates)
│   ├── coverage_audit.parquet         # Annual sovereign coverage & maturity flags
│   └── PROVENANCE.json                # API endpoints, CC BY 4.0 license, SHA-256 digests
├── docs/                              # Formal mathematical, pipeline, and empirical reports
├── notebooks/                         # Three executed narrative Jupyter notebooks
├── reports/
│   ├── figures/                       # Five 300-DPI editorial PNG figures
│   └── metrics/                       # Reproducible CSV/JSON outputs and verified_summary.json
├── scripts/
│   ├── fetch_world_bank_data.py       # World Bank Open Data API v2 client with backoff retries
│   └── run_analysis_pipeline.py       # End-to-end analytics, forecasting, figures, and JSON export
├── site/                              # Static GitHub Pages atlas (HTML/CSS/JS + strict JSONs)
├── src/
│   ├── core/                          # Bounded DuckDB helper and dimensional unit contracts
│   ├── data/                          # Parquet/provenance loaders, coverage, DuckDB SQL catalog
│   ├── analytics/                     # Country-year panel, concentration, breaks, TWFE econometrics
│   ├── models/                        # Log-scale ARIMA, Damped Holt, Ensemble, rolling-origin CV
│   └── reporting/                     # Matplotlib editorial charts and RFC-8259 JSON exporter
└── tests/                             # Schema, dimensional, mathematical, anti-leakage, SQL tests
```

---

## Data Attribution & License

- **Data Source:** World Bank Open Data — World Development Indicators (WDI), API v2 (`https://data.worldbank.org/`), distributed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Code License:** MIT.
