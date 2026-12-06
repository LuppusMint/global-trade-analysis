"""End-to-end quantitative pipeline runner.

Executes DuckDB SQL queries, constructs the country-year panel, computes
concentration indices with bootstrap CIs, runs Theil-Sen + Hamed-Rao + BH FDR
trends and Chow/Sup-Wald break tests, estimates TWFE clustered regressions,
runs rolling-origin log-scale forecasting + HLN Diebold-Mariano tests, renders
editorial figures, and exports strict JSON artifacts for the GitHub Pages atlas.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.concentration import compute_annual_concentration  # noqa: E402
from src.analytics.panel import build_country_year_panel  # noqa: E402
from src.analytics.panel_econometrics import run_tariff_openness_econometrics  # noqa: E402
from src.analytics.trends_and_breaks import (  # noqa: E402
    analyze_group_trends,
    chow_test_log_growth,
    detect_robust_shocks,
    quandt_likelihood_ratio_test,
)
from src.data.loader import (  # noqa: E402
    DEFAULT_COVERAGE_PARQUET,
    DEFAULT_TRADE_PARQUET,
    load_coverage_audit,
    load_provenance,
    load_trade_data,
    verify_parquet_checksum,
)
from src.data.sql_queries import (  # noqa: E402
    SQL_CATALOG,
    global_nominal_vs_real_series,
    indicator_coverage_summary,
    regional_trade_evolution,
    run_sql_query,
)
from src.models.forecasting import run_forecasting_suite  # noqa: E402
from src.reporting.figures import generate_all_figures  # noqa: E402
from src.reporting.site_export import export_site_data, strict_json_dump  # noqa: E402


def _atomic_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def main() -> None:
    if not verify_parquet_checksum():
        raise RuntimeError("world_bank_trade.parquet failed SHA-256 verification against PROVENANCE.json")

    provenance = load_provenance()
    raw_all = load_trade_data(DEFAULT_TRADE_PARQUET, exclude_aggregates=False)
    coverage_audit = load_coverage_audit(DEFAULT_COVERAGE_PARQUET)

    metrics_dir = PROJECT_ROOT / "reports" / "metrics"
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    site_data_dir = PROJECT_ROOT / "site" / "data"

    print("1/6 Running DuckDB analytical SQL layer...")
    global_df = global_nominal_vs_real_series(1990, 2025)
    regional_df = regional_trade_evolution(1990, 2024)
    coverage_summary_df = indicator_coverage_summary()
    _atomic_csv(coverage_summary_df, metrics_dir / "coverage_summary.csv")

    sql_samples: dict[str, dict] = {}
    sample_params = {
        "top_exporters_by_year": {"indicator_code": "NE.EXP.GNFS.CD", "year": 2024, "limit": 15},
        "top_importers_by_year": {"indicator_code": "NE.IMP.GNFS.CD", "year": 2024, "limit": 15},
        "regional_trade_evolution": {"start_year": 1990, "end_year": 2024},
        "global_nominal_vs_real_series": {"start_year": 1990, "end_year": 2025},
        "tariff_regime_by_region_and_income": {"start_year": 1990, "end_year": 2022},
        "indicator_coverage_summary": {},
    }
    for qname, meta in SQL_CATALOG.items():
        qdf, rendered = run_sql_query(qname, **sample_params[qname])
        sql_samples[qname] = {
            "title": meta["title"],
            "description": meta["description"],
            "sql": rendered,
            "rows": qdf.head(20).round(4).to_dict(orient="records"),
        }

    print("2/6 Building country-year panel and computing concentration + bootstrap CIs...")
    panel_df = build_country_year_panel(raw_all, include_aggregates=True)
    conc_df, boot_df, balanced_isos = compute_annual_concentration(
        panel_df,
        value_col="exports_usd",
        start_year=1990,
        end_year=2024,
        balanced_start=1995,
        n_boot=1000,
        seed=42,
    )
    _atomic_csv(conc_df, metrics_dir / "concentration_annual.csv")
    _atomic_csv(boot_df, metrics_dir / "concentration_bootstrap_ci.csv")

    print("3/6 Running Theil-Sen + Hamed-Rao + BH FDR trends and structural break tests...")
    trends_df = analyze_group_trends(
        panel_df,
        group_col="iso3",
        value_col="exports_real_usd",
        start_year=1990,
        end_year=2024,
        min_obs=15,
        log_transform=True,
    )
    _atomic_csv(trends_df, metrics_dir / "trends_theil_sen_hamed_rao.csv")

    wld_complete = global_df[global_df["year"] <= 2024].sort_values("year").copy()
    wld_complete["log_growth"] = np.log(wld_complete["wld_exports_real_usd"]).diff()
    wld_growth = wld_complete.dropna(subset=["log_growth"])[["year", "log_growth"]].copy()

    chow_2001 = chow_test_log_growth(wld_growth["year"], wld_growth["log_growth"], 2001)
    chow_2009 = chow_test_log_growth(wld_growth["year"], wld_growth["log_growth"], 2009)
    chow_2020 = chow_test_log_growth(wld_growth["year"], wld_growth["log_growth"], 2020)
    qlr_res = quandt_likelihood_ratio_test(
        wld_growth["year"], wld_growth["log_growth"], trim=0.15, n_boot=2000, seed=42
    )
    shocks = detect_robust_shocks(wld_growth["year"], wld_growth["log_growth"], threshold=2.0)

    breaks_payload = {
        "series": "World (WLD) Real Exports Log-Growth (1991-2024)",
        "chow_tests": [chow_2001, chow_2009, chow_2020],
        "quandt_likelihood_ratio": qlr_res,
        "mad_shocks": shocks,
    }
    strict_json_dump(breaks_payload, metrics_dir / "structural_breaks.json")

    print("4/6 Estimating rank correlations and TWFE clustered panel regressions...")
    econometrics = run_tariff_openness_econometrics(panel_df, start_year=1990, end_year=2022)
    strict_json_dump(econometrics, metrics_dir / "panel_twfe_results.json")

    print("5/6 Running time-series diagnostics, rolling-origin CV, and 2025-2029 forecasts...")
    forecast_suite = run_forecasting_suite(raw_all, max_complete_year=2024, horizon=5)
    _atomic_csv(forecast_suite["diagnostics"], metrics_dir / "time_series_diagnostics.csv")
    _atomic_csv(forecast_suite["backtest"], metrics_dir / "forecast_backtest.csv")
    _atomic_csv(forecast_suite["summary_by_horizon"], metrics_dir / "forecast_summary_by_model.csv")
    _atomic_csv(forecast_suite["diebold_mariano"], metrics_dir / "diebold_mariano_tests.csv")
    _atomic_csv(forecast_suite["production"], metrics_dir / "production_forecasts_2025_2029.csv")

    # Compile single source of truth verified_summary.json
    row_1990 = global_df[global_df["year"] == 1990].iloc[0]
    row_2015 = global_df[global_df["year"] == 2015].iloc[0]
    row_2024 = global_df[global_df["year"] == 2024].iloc[0]
    row_2025 = global_df[global_df["year"] == 2025].iloc[0]

    bal_1995 = conc_df[(conc_df["panel"] == "balanced_cohort") & (conc_df["year"] == 1995)].iloc[0]
    bal_2024 = conc_df[(conc_df["panel"] == "balanced_cohort") & (conc_df["year"] == 2024)].iloc[0]
    full_2024 = conc_df[(conc_df["panel"] == "full_sovereign") & (conc_df["year"] == 2024)].iloc[0]
    delta_rows = boot_df[boot_df["target"] == "delta_2024_minus_1995"].set_index("metric")

    tar_sov = panel_df[
        panel_df["is_aggregate"].eq(False) & panel_df["tariff_applied_weighted_pct"].notna()
    ]
    tar_1995_mean = float(tar_sov[tar_sov["year"] == 1995]["tariff_applied_weighted_pct"].mean())
    tar_2022_mean = float(tar_sov[tar_sov["year"] == 2022]["tariff_applied_weighted_pct"].mean())
    tar_2022_med = float(tar_sov[tar_sov["year"] == 2022]["tariff_applied_weighted_pct"].median())
    mfn_2022_mean = float(tar_sov[tar_sov["year"] == 2022]["tariff_mfn_weighted_pct"].mean())

    cov_2024 = int(
        coverage_audit[
            (coverage_audit["indicator_code"] == "NE.EXP.GNFS.CD")
            & (coverage_audit["year"] == 2024)
        ]["sovereign_count"].iloc[0]
    )
    cov_2025 = int(
        coverage_audit[
            (coverage_audit["indicator_code"] == "NE.EXP.GNFS.CD")
            & (coverage_audit["year"] == 2025)
        ]["sovereign_count"].iloc[0]
    )
    cov_tar_2022 = int(
        coverage_audit[
            (coverage_audit["indicator_code"] == "TM.TAX.MRCH.WM.AR.ZS")
            & (coverage_audit["year"] == 2022)
        ]["sovereign_count"].iloc[0]
    )

    verified_summary = {
        "data_scope": {
            "total_rows": provenance["row_counts"]["world_bank_trade"],
            "sovereign_economies": provenance["economy_counts"]["sovereign_and_territories"],
            "world_bank_aggregates": provenance["economy_counts"]["world_bank_aggregates"],
            "max_complete_trade_year": 2024,
            "provisional_trade_year": 2025,
            "max_tariff_year": 2022,
            "sovereign_reporting_exports_2024": cov_2024,
            "sovereign_reporting_exports_2025_provisional": cov_2025,
            "sovereign_reporting_tariffs_2022": cov_tar_2022,
        },
        "global_trade": {
            "wld_exports_nominal_1990_usd": float(row_1990["wld_exports_usd"]),
            "wld_exports_nominal_2024_usd": float(row_2024["wld_exports_usd"]),
            "wld_exports_nominal_2025_provisional_usd": float(row_2025["wld_exports_usd"]),
            "wld_exports_real_1990_usd": float(row_1990["wld_exports_real_usd"]),
            "wld_exports_real_2015_usd": float(row_2015["wld_exports_real_usd"]),
            "wld_exports_real_2024_usd": float(row_2024["wld_exports_real_usd"]),
            "nominal_ratio_2024_over_1990": float(row_2024["wld_exports_usd"] / row_1990["wld_exports_usd"]),
            "real_ratio_2024_over_1990": float(row_2024["wld_exports_real_usd"] / row_1990["wld_exports_real_usd"]),
            "deflator_1990": float(row_1990["wld_export_deflator_2015_100"]),
            "deflator_2024": float(row_2024["wld_export_deflator_2015_100"]),
        },
        "concentration": {
            "balanced_cohort_count": int(len(balanced_isos)),
            "full_2024_n": int(full_2024["n_economies"]),
            "full_2024_hhi": float(full_2024["hhi"]),
            "full_2024_effective_n": float(full_2024["effective_n"]),
            "full_2024_gini": float(full_2024["gini"]),
            "full_2024_cr5_pct": float(full_2024["cr5_pct"]),
            "balanced_1995_effective_n": float(bal_1995["effective_n"]),
            "balanced_2024_effective_n": float(bal_2024["effective_n"]),
            "balanced_1995_gini": float(bal_1995["gini"]),
            "balanced_2024_gini": float(bal_2024["gini"]),
            "delta_effective_n_1995_2024": delta_rows.loc["effective_n"].to_dict() if "effective_n" in delta_rows.index else None,
            "delta_gini_1995_2024": delta_rows.loc["gini"].to_dict() if "gini" in delta_rows.index else None,
        },
        "tariffs": {
            "applied_weighted_mean_1995_pct": tar_1995_mean,
            "applied_weighted_mean_2022_pct": tar_2022_mean,
            "applied_weighted_median_2022_pct": tar_2022_med,
            "mfn_weighted_mean_2022_pct": mfn_2022_mean,
            "preferential_margin_2022_pp": mfn_2022_mean - tar_2022_mean,
        },
        "trends": {
            "n_economies_tested": int(len(trends_df)),
            "n_significant_fdr_05": int(trends_df["significant_fdr_05"].sum()),
        },
        "structural_breaks": breaks_payload,
        "econometrics": econometrics,
        "forecasting_overall": forecast_suite["summary_overall"].round(4).to_dict(orient="records"),
        "diebold_mariano": forecast_suite["diebold_mariano"].round(4).to_dict(orient="records"),
    }
    strict_json_dump(verified_summary, metrics_dir / "verified_summary.json")

    print("6/6 Rendering editorial figures and exporting site/data JSONs...")
    fig_paths = generate_all_figures(
        global_df=global_df,
        conc_df=conc_df,
        panel_df=panel_df,
        wld_growth_df=wld_growth,
        qlr_result=qlr_res,
        shocks=shocks,
        forecast_suite=forecast_suite,
        figures_dir=figures_dir,
    )
    json_paths = export_site_data(
        site_data_dir=site_data_dir,
        provenance=provenance,
        verified_summary=verified_summary,
        global_df=global_df,
        panel_df=panel_df,
        regional_df=regional_df,
        conc_df=conc_df,
        boot_df=boot_df,
        trends_df=trends_df,
        econometrics=econometrics,
        forecast_suite=forecast_suite,
        sql_outputs=sql_samples,
    )
    print(f"Pipeline complete: {len(fig_paths)} figures, {len(json_paths)} JSON datasets.")


if __name__ == "__main__":
    main()
