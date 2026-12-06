"""DuckDB analytical SQL layer operating directly on canonical Parquet files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.core.duckdb_helper import connect
from src.data.loader import DEFAULT_COVERAGE_PARQUET, DEFAULT_TRADE_PARQUET

SQL_CATALOG: dict[str, dict[str, str]] = {
    "top_exporters_by_year": {
        "title": "Top Sovereign Exporters by Year (Window Ranking & Share)",
        "description": (
            "Ranks sovereign economies (is_aggregate = FALSE) by exports in a target year "
            "using RANK() OVER and total sovereign share percentage."
        ),
        "sql": """
WITH sovereign_exports AS (
    SELECT
        iso3,
        country,
        region,
        income_level,
        year,
        value AS exports_usd
    FROM read_parquet('{trade_path}')
    WHERE is_aggregate = FALSE
      AND indicator_code = '{indicator_code}'
      AND year = {year}
)
SELECT
    RANK() OVER (ORDER BY exports_usd DESC) AS rank,
    iso3,
    country,
    region,
    income_level,
    year,
    exports_usd,
    ROUND(100.0 * exports_usd / SUM(exports_usd) OVER (), 3) AS sovereign_share_pct
FROM sovereign_exports
ORDER BY exports_usd DESC
LIMIT {limit}
""".strip(),
    },
    "top_importers_by_year": {
        "title": "Top Sovereign Importers by Year (Window Ranking & Share)",
        "description": (
            "Ranks sovereign economies (is_aggregate = FALSE) by imports in a target year "
            "using RANK() OVER and total sovereign share percentage."
        ),
        "sql": """
WITH sovereign_imports AS (
    SELECT
        iso3,
        country,
        region,
        income_level,
        year,
        value AS imports_usd
    FROM read_parquet('{trade_path}')
    WHERE is_aggregate = FALSE
      AND indicator_code = '{indicator_code}'
      AND year = {year}
)
SELECT
    RANK() OVER (ORDER BY imports_usd DESC) AS rank,
    iso3,
    country,
    region,
    income_level,
    year,
    imports_usd,
    ROUND(100.0 * imports_usd / SUM(imports_usd) OVER (), 3) AS sovereign_share_pct
FROM sovereign_imports
ORDER BY imports_usd DESC
LIMIT {limit}
""".strip(),
    },
    "regional_trade_evolution": {
        "title": "Annual Regional Trade Balance (Nominal & Constant 2015 US$)",
        "description": (
            "Aggregates exports, imports, and net trade balance across official World Bank "
            "regions over sovereign economies only (is_aggregate = FALSE)."
        ),
        "sql": """
SELECT
    region,
    year,
    COUNT(DISTINCT iso3) AS reporting_economies,
    SUM(CASE WHEN indicator_code = 'NE.EXP.GNFS.CD' THEN value ELSE 0.0 END) AS exports_usd,
    SUM(CASE WHEN indicator_code = 'NE.IMP.GNFS.CD' THEN value ELSE 0.0 END) AS imports_usd,
    SUM(CASE WHEN indicator_code = 'NE.EXP.GNFS.CD' THEN value ELSE 0.0 END)
      - SUM(CASE WHEN indicator_code = 'NE.IMP.GNFS.CD' THEN value ELSE 0.0 END) AS trade_balance_usd,
    SUM(CASE WHEN indicator_code = 'NE.EXP.GNFS.KD' THEN value ELSE 0.0 END) AS exports_real_usd,
    SUM(CASE WHEN indicator_code = 'NE.IMP.GNFS.KD' THEN value ELSE 0.0 END) AS imports_real_usd
FROM read_parquet('{trade_path}')
WHERE is_aggregate = FALSE
  AND indicator_code IN ('NE.EXP.GNFS.CD', 'NE.IMP.GNFS.CD', 'NE.EXP.GNFS.KD', 'NE.IMP.GNFS.KD')
  AND year BETWEEN {start_year} AND {end_year}
GROUP BY region, year
ORDER BY year ASC, exports_usd DESC
""".strip(),
    },
    "global_nominal_vs_real_series": {
        "title": "Global Nominal vs. Constant-2015 Trade Series and Implicit Deflator",
        "description": (
            "Compares official World Bank WLD aggregate exports/imports with sovereign-sum "
            "aggregates and computes the implicit trade price deflator (2015 = 100)."
        ),
        "sql": """
WITH wld AS (
    SELECT
        year,
        MAX(CASE WHEN indicator_code = 'NE.EXP.GNFS.CD' THEN value END) AS wld_exports_usd,
        MAX(CASE WHEN indicator_code = 'NE.IMP.GNFS.CD' THEN value END) AS wld_imports_usd,
        MAX(CASE WHEN indicator_code = 'NE.EXP.GNFS.KD' THEN value END) AS wld_exports_real_usd,
        MAX(CASE WHEN indicator_code = 'NE.IMP.GNFS.KD' THEN value END) AS wld_imports_real_usd,
        MAX(CASE WHEN indicator_code = 'NY.GDP.MKTP.CD' THEN value END) AS wld_gdp_usd
    FROM read_parquet('{trade_path}')
    WHERE iso3 = 'WLD'
      AND year BETWEEN {start_year} AND {end_year}
    GROUP BY year
),
sov AS (
    SELECT
        year,
        COUNT(DISTINCT CASE WHEN indicator_code = 'NE.EXP.GNFS.CD' THEN iso3 END) AS sov_exp_n,
        SUM(CASE WHEN indicator_code = 'NE.EXP.GNFS.CD' THEN value ELSE 0.0 END) AS sov_exports_usd,
        SUM(CASE WHEN indicator_code = 'NE.IMP.GNFS.CD' THEN value ELSE 0.0 END) AS sov_imports_usd,
        SUM(CASE WHEN indicator_code = 'NE.EXP.GNFS.KD' THEN value ELSE 0.0 END) AS sov_exports_real_usd
    FROM read_parquet('{trade_path}')
    WHERE is_aggregate = FALSE
      AND year BETWEEN {start_year} AND {end_year}
    GROUP BY year
),
cov AS (
    SELECT year, maturity
    FROM read_parquet('{coverage_path}')
    WHERE indicator_code = 'NE.EXP.GNFS.CD'
)
SELECT
    wld.year,
    COALESCE(cov.maturity, 'unknown') AS maturity,
    sov.sov_exp_n,
    wld.wld_exports_usd,
    wld.wld_imports_usd,
    wld.wld_exports_real_usd,
    wld.wld_imports_real_usd,
    wld.wld_gdp_usd,
    ROUND(100.0 * wld.wld_exports_usd / NULLIF(wld.wld_exports_real_usd, 0), 3) AS wld_export_deflator_2015_100,
    sov.sov_exports_usd,
    sov.sov_imports_usd,
    sov.sov_exports_real_usd
FROM wld
LEFT JOIN sov ON wld.year = sov.year
LEFT JOIN cov ON wld.year = cov.year
ORDER BY wld.year ASC
""".strip(),
    },
    "tariff_regime_by_region_and_income": {
        "title": "Tariff Structure by Region (Mean & Median, Never Summed)",
        "description": (
            "Summarizes applied and MFN tariff rates (weighted & simple averages) across regions "
            "using mean and median operators strictly compliant with pct_tariff units."
        ),
        "sql": """
WITH wide_tariffs AS (
    SELECT
        iso3,
        region,
        income_level,
        year,
        MAX(CASE WHEN indicator_code = 'TM.TAX.MRCH.WM.AR.ZS' THEN value END) AS applied_weighted_pct,
        MAX(CASE WHEN indicator_code = 'TM.TAX.MRCH.SM.AR.ZS' THEN value END) AS applied_simple_pct,
        MAX(CASE WHEN indicator_code = 'TM.TAX.MRCH.WM.FN.ZS' THEN value END) AS mfn_weighted_pct,
        MAX(CASE WHEN indicator_code = 'TM.TAX.MRCH.SM.FN.ZS' THEN value END) AS mfn_simple_pct
    FROM read_parquet('{trade_path}')
    WHERE is_aggregate = FALSE
      AND indicator_code IN (
          'TM.TAX.MRCH.WM.AR.ZS',
          'TM.TAX.MRCH.SM.AR.ZS',
          'TM.TAX.MRCH.WM.FN.ZS',
          'TM.TAX.MRCH.SM.FN.ZS'
      )
      AND year BETWEEN {start_year} AND {end_year}
    GROUP BY iso3, region, income_level, year
)
SELECT
    region,
    year,
    COUNT(applied_weighted_pct) AS n_economies,
    ROUND(AVG(applied_weighted_pct), 3) AS mean_applied_weighted_pct,
    ROUND(MEDIAN(applied_weighted_pct), 3) AS median_applied_weighted_pct,
    ROUND(AVG(mfn_weighted_pct), 3) AS mean_mfn_weighted_pct,
    ROUND(AVG(applied_simple_pct), 3) AS mean_applied_simple_pct,
    ROUND(AVG(mfn_weighted_pct - applied_weighted_pct), 3) AS mean_preferential_margin_pp,
    ROUND(AVG(applied_simple_pct - applied_weighted_pct), 3) AS mean_composition_gap_pp
FROM wide_tariffs
WHERE applied_weighted_pct IS NOT NULL
GROUP BY region, year
ORDER BY year ASC, mean_applied_weighted_pct DESC
""".strip(),
    },
    "indicator_coverage_summary": {
        "title": "Sovereign Reporting Coverage & Temporal Span by Indicator",
        "description": (
            "Audits first/last reporting year, peak sovereign coverage, and latest complete year "
            "per WDI indicator."
        ),
        "sql": """
SELECT
    indicator_code,
    MIN(CASE WHEN sovereign_count > 0 THEN year END) AS first_year,
    MAX(CASE WHEN sovereign_count > 0 THEN year END) AS last_year_with_data,
    MAX(CASE WHEN maturity = 'complete' THEN year END) AS max_complete_year,
    MAX(sovereign_count) AS peak_sovereign_count,
    ROUND(AVG(CASE WHEN maturity = 'complete' THEN coverage_pct END), 2) AS mean_complete_coverage_pct
FROM read_parquet('{coverage_path}')
GROUP BY indicator_code
ORDER BY indicator_code
""".strip(),
    },
}


def run_sql_query(
    query_name: str,
    *,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
    coverage_parquet: str | Path = DEFAULT_COVERAGE_PARQUET,
    **params: Any,
) -> tuple[pd.DataFrame, str]:
    """Execute a named DuckDB SQL query from ``SQL_CATALOG`` and return ``(df, rendered_sql)``."""
    if query_name not in SQL_CATALOG:
        raise KeyError(f"Unknown SQL catalog query '{query_name}'.")
    template = SQL_CATALOG[query_name]["sql"]
    format_args = {
        "trade_path": Path(trade_parquet).as_posix(),
        "coverage_path": Path(coverage_parquet).as_posix(),
        **params,
    }
    rendered_sql = template.format(**format_args)
    con = connect()
    try:
        df = con.execute(rendered_sql).fetchdf()
    finally:
        con.close()
    return df, rendered_sql


def top_exporters_by_year(
    year: int = 2024,
    n: int = 15,
    real: bool = False,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
) -> pd.DataFrame:
    """Return top ``n`` sovereign exporters for ``year``."""
    code = "NE.EXP.GNFS.KD" if real else "NE.EXP.GNFS.CD"
    df, _ = run_sql_query(
        "top_exporters_by_year",
        trade_parquet=trade_parquet,
        indicator_code=code,
        year=int(year),
        limit=int(n),
    )
    return df


def top_importers_by_year(
    year: int = 2024,
    n: int = 15,
    real: bool = False,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
) -> pd.DataFrame:
    """Return top ``n`` sovereign importers for ``year``."""
    code = "NE.IMP.GNFS.KD" if real else "NE.IMP.GNFS.CD"
    df, _ = run_sql_query(
        "top_importers_by_year",
        trade_parquet=trade_parquet,
        indicator_code=code,
        year=int(year),
        limit=int(n),
    )
    return df


def regional_trade_evolution(
    start_year: int = 1990,
    end_year: int = 2024,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
) -> pd.DataFrame:
    """Return annual regional trade balance (nominal and constant 2015 USD)."""
    df, _ = run_sql_query(
        "regional_trade_evolution",
        trade_parquet=trade_parquet,
        start_year=int(start_year),
        end_year=int(end_year),
    )
    return df


def global_nominal_vs_real_series(
    start_year: int = 1990,
    end_year: int = 2025,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
    coverage_parquet: str | Path = DEFAULT_COVERAGE_PARQUET,
) -> pd.DataFrame:
    """Return global nominal vs. constant-2015 trade series with maturity status."""
    df, _ = run_sql_query(
        "global_nominal_vs_real_series",
        trade_parquet=trade_parquet,
        coverage_parquet=coverage_parquet,
        start_year=int(start_year),
        end_year=int(end_year),
    )
    return df


def tariff_regime_by_region_and_income(
    start_year: int = 1990,
    end_year: int = 2022,
    trade_parquet: str | Path = DEFAULT_TRADE_PARQUET,
) -> pd.DataFrame:
    """Return regional mean and median tariff metrics (1990-2022)."""
    df, _ = run_sql_query(
        "tariff_regime_by_region_and_income",
        trade_parquet=trade_parquet,
        start_year=int(start_year),
        end_year=int(end_year),
    )
    return df


def indicator_coverage_summary(
    coverage_parquet: str | Path = DEFAULT_COVERAGE_PARQUET,
) -> pd.DataFrame:
    """Return indicator reporting coverage summary from DuckDB."""
    df, _ = run_sql_query("indicator_coverage_summary", coverage_parquet=coverage_parquet)
    return df


__all__ = [
    "SQL_CATALOG",
    "global_nominal_vs_real_series",
    "indicator_coverage_summary",
    "regional_trade_evolution",
    "run_sql_query",
    "tariff_regime_by_region_and_income",
    "top_exporters_by_year",
    "top_importers_by_year",
]
