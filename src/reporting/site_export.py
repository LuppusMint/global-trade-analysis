"""Strict JSON serializer and GitHub Pages artifact exporter."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and replace NaN/Inf with None."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if pd.isna(obj):
        return None
    return str(obj)


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-standard JSON constant detected: {constant}")


def strict_json_dump(data: Any, path: Path) -> Path:
    """Atomically write strict RFC-8259 JSON (no NaN/Infinity allowed)."""
    cleaned = sanitize_for_json(data)
    text = json.dumps(cleaned, allow_nan=False, separators=(",", ":"))
    # Round-trip check guarantees browser JSON.parse compatibility.
    json.loads(text, parse_constant=_reject_nonfinite)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def _df_to_records(df: pd.DataFrame, round_digits: int = 4) -> list[dict]:
    work = df.copy()
    for col in work.select_dtypes(include=[np.floating]).columns:
        work[col] = work[col].round(round_digits)
    return sanitize_for_json(work.to_dict(orient="records"))


def export_site_data(
    *,
    site_data_dir: Path,
    provenance: dict,
    verified_summary: dict,
    global_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    regional_df: pd.DataFrame,
    conc_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    trends_df: pd.DataFrame,
    econometrics: dict,
    forecast_suite: dict,
    sql_outputs: dict[str, dict],
) -> list[Path]:
    """Export compact strict JSON datasets consumed by ``site/app.js``."""
    sov_panel = panel_df[panel_df["is_aggregate"].eq(False)].copy()

    # 1. overview.json
    choropleth_years = [1995, 2001, 2008, 2015, 2019, 2022, 2024]
    choro_map: dict[str, list[dict]] = {}
    for yr in choropleth_years:
        sub = sov_panel[
            (sov_panel["year"] == yr) & sov_panel["exports_usd"].notna()
        ][
            [
                "iso3",
                "country",
                "region",
                "income_level",
                "exports_usd",
                "imports_usd",
                "trade_balance_usd",
                "trade_balance_pct_gdp",
                "global_export_share_pct",
            ]
        ].sort_values("exports_usd", ascending=False)
        choro_map[str(yr)] = _df_to_records(sub, round_digits=3)

    top_years = [2000, 2010, 2019, 2024]
    top_exp_by_yr: dict[str, list[dict]] = {}
    top_imp_by_yr: dict[str, list[dict]] = {}
    for yr in top_years:
        sub_e = sov_panel[(sov_panel["year"] == yr) & sov_panel["exports_usd"].notna()].nlargest(
            15, "exports_usd"
        )[["iso3", "country", "region", "exports_usd", "exports_real_usd", "global_export_share_pct"]]
        sub_i = sov_panel[(sov_panel["year"] == yr) & sov_panel["imports_usd"].notna()].nlargest(
            15, "imports_usd"
        )[["iso3", "country", "region", "imports_usd", "imports_real_usd", "trade_balance_usd"]]
        top_exp_by_yr[str(yr)] = _df_to_records(sub_e, round_digits=3)
        top_imp_by_yr[str(yr)] = _df_to_records(sub_i, round_digits=3)

    overview_payload = {
        "headline": verified_summary,
        "global_series": _df_to_records(global_df, round_digits=3),
        "choropleth_years": choropleth_years,
        "choropleth_by_year": choro_map,
        "top_years": top_years,
        "top_exporters_by_year": top_exp_by_yr,
        "top_importers_by_year": top_imp_by_yr,
    }

    # 2. concentration.json
    concentration_payload = {
        "annual": _df_to_records(conc_df, round_digits=5),
        "bootstrap_ci": _df_to_records(boot_df, round_digits=5),
        "regional_evolution": _df_to_records(regional_df, round_digits=3),
        "balanced_cohort_count": verified_summary["concentration"]["balanced_cohort_count"],
        "structural_breaks": verified_summary["structural_breaks"],
    }

    # 3. tariffs_econometrics.json
    tar_sub = sov_panel[(sov_panel["year"] >= 1990) & (sov_panel["year"] <= 2022)]
    tar_global = (
        tar_sub.groupby("year", as_index=False)
        .agg(
            n_economies=("tariff_applied_weighted_pct", "count"),
            mean_applied_weighted_pct=("tariff_applied_weighted_pct", "mean"),
            median_applied_weighted_pct=("tariff_applied_weighted_pct", "median"),
            mean_mfn_weighted_pct=("tariff_mfn_weighted_pct", "mean"),
            mean_applied_simple_pct=("tariff_applied_simple_pct", "mean"),
            mean_preferential_margin_pp=("preferential_tariff_margin_pp", "mean"),
            mean_composition_gap_pp=("tariff_composition_gap_pp", "mean"),
        )
        .sort_values("year")
    )
    tar_by_income = (
        tar_sub[tar_sub["tariff_applied_weighted_pct"].notna()]
        .groupby(["income_level", "year"], as_index=False)
        .agg(
            n_economies=("iso3", "nunique"),
            mean_applied_weighted_pct=("tariff_applied_weighted_pct", "mean"),
            mean_mfn_weighted_pct=("tariff_mfn_weighted_pct", "mean"),
            mean_trade_pct_gdp=("trade_pct_gdp", "mean"),
        )
        .sort_values(["income_level", "year"])
    )
    scatter_2022 = tar_sub[
        (tar_sub["year"] == 2022)
        & tar_sub["tariff_applied_weighted_pct"].notna()
        & tar_sub["trade_pct_gdp"].notna()
    ][
        [
            "iso3",
            "country",
            "region",
            "income_level",
            "tariff_applied_weighted_pct",
            "tariff_mfn_weighted_pct",
            "trade_pct_gdp",
            "gdp_real_usd",
        ]
    ].sort_values("tariff_applied_weighted_pct", ascending=False)

    tariffs_payload = {
        "max_tariff_year": 2022,
        "global_annual_tariffs": _df_to_records(tar_global, round_digits=4),
        "by_income_annual": _df_to_records(tar_by_income, round_digits=4),
        "scatter_2022": _df_to_records(scatter_2022, round_digits=3),
        "econometrics": econometrics,
    }

    # 4. countries.json
    trends_map = {
        str(r["iso3"]): sanitize_for_json(r)
        for r in trends_df.to_dict(orient="records")
    }
    country_dict: dict[str, dict] = {}
    for iso3, grp in sov_panel.groupby("iso3"):
        g = grp.sort_values("year")
        g_complete = g[g["year"] <= 2024]
        if g_complete.empty:
            continue
        meta_row = g.iloc[-1]
        ts_cols = [
            "year",
            "exports_usd",
            "imports_usd",
            "exports_real_usd",
            "imports_real_usd",
            "trade_balance_usd",
            "trade_balance_pct_gdp",
            "trade_pct_gdp",
            "tariff_applied_weighted_pct",
            "tariff_mfn_weighted_pct",
        ]
        country_dict[str(iso3)] = {
            "iso3": str(iso3),
            "country": str(meta_row["country"]),
            "region": str(meta_row["region"]),
            "income_level": str(meta_row["income_level"]),
            "trend_exports_real": trends_map.get(str(iso3)),
            "series": _df_to_records(g[ts_cols], round_digits=3),
        }

    # Index sorted by 2024 exports descending
    rank_order = (
        sov_panel[(sov_panel["year"] == 2024) & sov_panel["exports_usd"].notna()]
        .sort_values("exports_usd", ascending=False)["iso3"]
        .tolist()
    )
    ordered_isos = rank_order + sorted(set(country_dict.keys()) - set(rank_order))
    country_index = [
        {
            "iso3": iso,
            "country": country_dict[iso]["country"],
            "region": country_dict[iso]["region"],
            "income_level": country_dict[iso]["income_level"],
        }
        for iso in ordered_isos
        if iso in country_dict
    ]
    countries_payload = {"index": country_index, "economies": country_dict}

    # 5. forecasting.json
    series_payload: dict[str, dict] = {}
    prod_df = forecast_suite["production"]
    bt_df = forecast_suite["backtest"]
    for sid, info in forecast_suite["catalog"].items():
        s = info["series"]
        hist = [{"year": int(y), "value": float(v)} for y, v in s.items()]
        p_sub = prod_df[prod_df["series_id"] == sid]
        by_model = {}
        for model_name, m_grp in p_sub.groupby("model"):
            by_model[str(model_name)] = _df_to_records(
                m_grp[
                    [
                        "year",
                        "model_spec",
                        "forecast_median",
                        "forecast_mean_jensen",
                        "lower_95",
                        "upper_95",
                        "provisional_2025_actual",
                        "pct_diff_vs_prov_2025",
                    ]
                ].sort_values("year"),
                round_digits=3,
            )
        bt_sub = (
            bt_df[bt_df["series_id"] == sid]
            .groupby(["horizon", "model"], as_index=False)
            .agg(
                mase=("ape_scaled_mase", "mean"),
                smape_pct=("smape_pct", "mean"),
                coverage_95_pct=("covered_95", lambda x: float(100.0 * np.mean(x))),
                winkler_95_log=("winkler_95_log", "mean"),
            )
        )
        series_payload[sid] = {
            "series_id": sid,
            "iso3": info["iso3"],
            "label": info["label"],
            "unit": info["unit"],
            "provisional_2025": info["provisional_2025"],
            "history": sanitize_for_json(hist),
            "forecasts": by_model,
            "backtest_summary": _df_to_records(bt_sub, round_digits=4),
        }

    forecasting_payload = {
        "diagnostics": _df_to_records(forecast_suite["diagnostics"], round_digits=4),
        "summary_by_horizon": _df_to_records(forecast_suite["summary_by_horizon"], round_digits=4),
        "summary_overall": _df_to_records(forecast_suite["summary_overall"], round_digits=4),
        "diebold_mariano": _df_to_records(forecast_suite["diebold_mariano"], round_digits=4),
        "series": series_payload,
    }

    # 6. sql_catalog.json
    sql_payload = {
        "provenance": provenance,
        "queries": sql_outputs,
    }

    written = [
        strict_json_dump(overview_payload, site_data_dir / "overview.json"),
        strict_json_dump(concentration_payload, site_data_dir / "concentration.json"),
        strict_json_dump(tariffs_payload, site_data_dir / "tariffs_econometrics.json"),
        strict_json_dump(countries_payload, site_data_dir / "countries.json"),
        strict_json_dump(forecasting_payload, site_data_dir / "forecasting.json"),
        strict_json_dump(sql_payload, site_data_dir / "sql_catalog.json"),
    ]
    return written


__all__ = ["export_site_data", "sanitize_for_json", "strict_json_dump"]
