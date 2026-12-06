# Data Pipeline, Provenance, and Validation Architecture

**Reproducible World Bank Open Data API v2 ingestion, dimensional integrity checks, and CPU-only DuckDB analytical architecture.**

---

## 1. End-to-End Pipeline Workflow

```text
World Bank Open Data API v2 (CC BY 4.0)
  /v2/country (economies & aggregates)
  /v2/country/all/indicator/<CODE> (11 indicators, 1990-2025)
          |
          v
scripts/fetch_world_bank_data.py
  Session + backoff retries, schema normalization, coverage maturity audit
  Atomic writes: data/processed/world_bank_trade.parquet
                 data/processed/economies.parquet
                 data/processed/coverage_audit.parquet
                 data/processed/PROVENANCE.json (SHA-256, relative paths)
          |
          v
src/data/sql_queries.py + src/core/duckdb_helper.py
  Bounded CPU DuckDB queries directly over Parquet (3GB limit, 4 threads, local spill)
          |
          v
scripts/run_analysis_pipeline.py
  src/analytics/*  -> Panel, HHI/Entropy/Gini + bootstrap, Theil-Sen/HR-MK, QLR, TWFE
  src/models/*     -> ADF/KPSS/LB diagnostics, Log-ARIMA/ETS/Ensemble, rolling-origin CV
  src/reporting/*  -> Editorial 300-DPI figures + strict RFC-8259 JSON export
          |
          +--> reports/metrics/*.csv, *.json & reports/figures/*.png
          +--> site/data/*.json (consumed by GitHub Pages atlas)
```

---

## 2. Canonical Schema and Indicator Registry

All observations are stored in a normalized tidy table (`data/processed/world_bank_trade.parquet`, `68,408` rows, `602,263` bytes):

| Column | Type | Description |
|---|---|---|
| `iso3` | `string` | Official ISO-3 or World Bank aggregate code (`296` catalog entries: `217` sovereign/territory economies, `79` aggregates) |
| `country` | `string` | Official World Bank economy/aggregate name |
| `region` | `string` | Official World Bank region (`Aggregates` for non-sovereign entries) |
| `income_level` | `string` | World Bank income classification |
| `is_aggregate` | `bool` | `True` iff `region_id == 'NA'`; strictly excluded from sovereign rankings and concentration |
| `year` | `int16` | Calendar year (`1990` to `2025`) |
| `indicator_code` | `string` | World Bank WDI indicator code (11 canonical indicators) |
| `indicator_name` | `string` | Standardized indicator description |
| `unit` | `string` | Dimensional tag (`usd_current`, `usd_constant_2015`, `pct_gdp`, `pct_tariff`) |
| `agg_method` | `string` | Permitted cross-country aggregation (`sum` vs. `mean`) |
| `value` | `float64` | Verified finite numeric observation |

### Indicator Coverage and Maturity Rules

Reporting maturity is audited deterministically in `src/data/coverage.py` (`compute_coverage_matrix`). For each indicator and year, sovereign reporting count $n_{c,t}$ is compared against $0.85 \times \mathrm{median}_{2015\le s\le 2022}(n_{c,s})$:

| Indicator Code | Unit | Agg. Method | Max Complete Year | Last Year With Data | WDI Last Updated |
|---|---|---|---|---|---|
| `NE.EXP.GNFS.CD` | `usd_current` | `sum` | `2024` | `2025` (`provisional`) | `2026-11-11` |
| `NE.IMP.GNFS.CD` | `usd_current` | `sum` | `2024` | `2025` (`provisional`) | `2026-11-11` |
| `NE.EXP.GNFS.KD` | `usd_constant_2015` | `sum` | `2024` | `2025` (`provisional`) | `2026-11-11` |
| `NE.IMP.GNFS.KD` | `usd_constant_2015` | `sum` | `2024` | `2025` (`provisional`) | `2026-11-11` |
| `NY.GDP.MKTP.CD` | `usd_current` | `sum` | `2025` | `2025` | `2026-11-11` |
| `NY.GDP.MKTP.KD` | `usd_constant_2015` | `sum` | `2025` | `2025` | `2026-11-11` |
| `NE.TRD.GNFS.ZS` | `pct_gdp` | `mean` | `2024` | `2025` (`provisional`) | `2026-11-11` |
| `TM.TAX.MRCH.WM.AR.ZS` | `pct_tariff` | `mean` | `2022` | `2022` | `2026-11-11` |
| `TM.TAX.MRCH.SM.AR.ZS` | `pct_tariff` | `mean` | `2022` | `2022` | `2026-11-11` |
| `TM.TAX.MRCH.WM.FN.ZS` | `pct_tariff` | `mean` | `2022` | `2022` | `2026-11-11` |
| `TM.TAX.MRCH.SM.FN.ZS` | `pct_tariff` | `mean` | `2022` | `2022` | `2026-11-11` |

Two structural constraints observed directly in the live API response govern all downstream modeling:
1. **2025 Trade Reporting Lag:** Sovereign trade reporting falls below complete threshold in `2025` (`138` sovereigns vs. `171` in `2024` for nominal exports). Summing sovereign totals in `2025` would manufacture a spurious contraction; accordingly, all sovereign cross-sections, concentration indices, and forecasting training windows end at `2024`, while the official `WLD` 2025 value is retained strictly as an unseen provisional audit point.
2. **2022 Tariff Reporting Cutoff:** All four WDI tariff indicators terminate in `2022` (`0` observations in `2023–2025`). Tariff trends and TWFE panel econometrics are bounded to `1990–2022`.

---

## 3. CPU-Only Resource Engineering & Integrity Guards

- **Bounded DuckDB Execution (`src/core/duckdb_helper.py`):** Explicitly bounds `memory_limit` (`3GB` default), `threads` (`4` default), `preserve_insertion_order=false`, and directs temporary spill files to `.duckdb_tmp` inside the workspace rather than `/tmp`.
- **Dimensional Contract (`src/core/units.py`):** `validate_single_unit` and `safe_aggregate` enforce single-unit homogeneity and reject `sum` over intensive rates (`pct_gdp`, `pct_tariff`).
- **Cryptographic Provenance (`data/processed/PROVENANCE.json`):** Stores relative paths only, download timestamp (`2026-12-06T18:42:42Z`), API endpoints, CC BY 4.0 attribution, row counts (`58,694` sovereign rows; `9,714` aggregate rows), and SHA-256 digests (`world_bank_trade.parquet`: `4f2ecc0d85fef90f68ef6f566b4aa98f5d7da1b66492ee1905409d3288f799a0`), verified by `verify_parquet_checksum()` prior to pipeline execution and in `pytest`.
- **Strict RFC-8259 JSON Serialization (`src/reporting/site_export.py`):** Replaces non-finite floats with `null` and passes `allow_nan=False` plus round-trip validation so browser `JSON.parse()` never encounters invalid `NaN`/`Infinity` tokens.
