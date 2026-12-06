"""DuckDB SQL smoke tests, strict JSON validation, and published artifact checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.duckdb_helper import connect, settings
from src.data.sql_queries import (
    global_nominal_vs_real_series,
    indicator_coverage_summary,
    regional_trade_evolution,
    tariff_regime_by_region_and_income,
    top_exporters_by_year,
    top_importers_by_year,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _reject_nan_inf(constant: str) -> None:
    raise ValueError(f"Illegal non-standard JSON constant: {constant}")


def test_duckdb_helper_applies_limits() -> None:
    con = connect(memory_limit="2GB", threads=2)
    try:
        cfg = settings(con)
        assert cfg["threads"] == "2"
        assert cfg["preserve_insertion_order"] == "false"
    finally:
        con.close()


def test_sql_queries_smoke() -> None:
    exp24 = top_exporters_by_year(2024, n=10)
    imp24 = top_importers_by_year(2024, n=10)
    assert len(exp24) == 10
    assert len(imp24) == 10
    assert exp24["sovereign_share_pct"].sum() <= 100.0

    reg = regional_trade_evolution(1990, 2024)
    assert not reg.empty

    glob = global_nominal_vs_real_series(1990, 2025)
    assert 2024 in set(glob["year"])

    tar = tariff_regime_by_region_and_income(1990, 2022)
    assert not tar.empty
    assert tar["year"].max() <= 2022

    cov = indicator_coverage_summary()
    assert len(cov) == 11


@pytest.mark.parametrize(
    "json_name",
    [
        "overview.json",
        "concentration.json",
        "tariffs_econometrics.json",
        "countries.json",
        "forecasting.json",
        "sql_catalog.json",
    ],
)
def test_site_json_strict_rfc8259(json_name: str) -> None:
    p = PROJECT_ROOT / "site" / "data" / json_name
    assert p.exists(), f"Missing exported JSON: {p}"
    raw = p.read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=_reject_nan_inf)
    assert isinstance(parsed, dict)


def test_site_static_assets_and_reports_exist() -> None:
    for rel in [
        "site/index.html",
        "site/styles.css",
        "site/app.js",
        "site/.nojekyll",
        "reports/metrics/verified_summary.json",
        "reports/metrics/forecast_backtest.csv",
        "reports/metrics/panel_twfe_results.json",
        "reports/figures/01_global_trade_nominal_vs_real.png",
        "reports/figures/02_concentration_multipolarity.png",
        "reports/figures/03_tariff_architecture_and_openness.png",
        "reports/figures/04_structural_breaks_log_growth.png",
        "reports/figures/05_forecast_backtest_and_outlook.png",
    ]:
        assert (PROJECT_ROOT / rel).exists(), f"Expected artifact missing: {rel}"
