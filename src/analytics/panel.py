"""Wide country-year panel construction with dimensional and gap-safe derived identities."""

from __future__ import annotations

import numpy as np
import pandas as pd

INDICATOR_COLUMN_MAP: dict[str, str] = {
    "NE.EXP.GNFS.CD": "exports_usd",
    "NE.IMP.GNFS.CD": "imports_usd",
    "NE.EXP.GNFS.KD": "exports_real_usd",
    "NE.IMP.GNFS.KD": "imports_real_usd",
    "NY.GDP.MKTP.CD": "gdp_usd",
    "NY.GDP.MKTP.KD": "gdp_real_usd",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
    "TM.TAX.MRCH.WM.AR.ZS": "tariff_applied_weighted_pct",
    "TM.TAX.MRCH.SM.AR.ZS": "tariff_applied_simple_pct",
    "TM.TAX.MRCH.WM.FN.ZS": "tariff_mfn_weighted_pct",
    "TM.TAX.MRCH.SM.FN.ZS": "tariff_mfn_simple_pct",
}


def _consecutive_yoy_and_log(
    df: pd.DataFrame,
    value_col: str,
    yoy_col: str,
    log_col: str,
) -> None:
    """Compute YoY % and log-growth strictly on consecutive years (year_diff == 1) > 0."""
    prev_year = df.groupby("iso3")["year"].shift(1)
    prev_val = df.groupby("iso3")[value_col].shift(1)
    curr_val = df[value_col]

    valid = (df["year"] - prev_year == 1) & (prev_val > 0) & (curr_val > 0)
    yoy = pd.Series(np.nan, index=df.index, dtype=np.float64)
    log_g = pd.Series(np.nan, index=df.index, dtype=np.float64)

    yoy.loc[valid] = ((curr_val.loc[valid] / prev_val.loc[valid]) - 1.0) * 100.0
    log_g.loc[valid] = np.log(curr_val.loc[valid]) - np.log(prev_val.loc[valid])

    df[yoy_col] = yoy
    df[log_col] = log_g


def build_country_year_panel(
    df: pd.DataFrame,
    *,
    include_aggregates: bool = False,
) -> pd.DataFrame:
    """Pivot canonical tidy World Bank trade records into an analysis-ready panel.

    All derived macroeconomic ratios and growth rates enforce strict dimensional
    compatibility, strictly positive denominators, and consecutive-year guards.
    """
    work = df if include_aggregates else df[df["is_aggregate"].eq(False)]
    if work.empty:
        return pd.DataFrame()

    work = work[work["indicator_code"].isin(INDICATOR_COLUMN_MAP)].copy()
    index_cols = ["iso3", "country", "region", "income_level", "is_aggregate", "year"]

    wide = (
        work.pivot_table(
            index=index_cols,
            columns="indicator_code",
            values="value",
            aggfunc="first",
        )
        .rename(columns=INDICATOR_COLUMN_MAP)
        .reset_index()
    )
    wide.columns.name = None

    for col in INDICATOR_COLUMN_MAP.values():
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide.sort_values(["iso3", "year"]).reset_index(drop=True)

    wide["trade_balance_usd"] = wide["exports_usd"] - wide["imports_usd"]
    wide["total_trade_usd"] = wide["exports_usd"] + wide["imports_usd"]
    wide["trade_balance_real_usd"] = wide["exports_real_usd"] - wide["imports_real_usd"]
    wide["total_trade_real_usd"] = wide["exports_real_usd"] + wide["imports_real_usd"]

    wide["trade_balance_pct_gdp"] = np.where(
        wide["gdp_usd"] > 0,
        100.0 * wide["trade_balance_usd"] / wide["gdp_usd"],
        np.nan,
    )

    wide["export_deflator_idx"] = np.where(
        (wide["exports_usd"] > 0) & (wide["exports_real_usd"] > 0),
        100.0 * wide["exports_usd"] / wide["exports_real_usd"],
        np.nan,
    )
    wide["import_deflator_idx"] = np.where(
        (wide["imports_usd"] > 0) & (wide["imports_real_usd"] > 0),
        100.0 * wide["imports_usd"] / wide["imports_real_usd"],
        np.nan,
    )
    wide["terms_of_trade_proxy"] = np.where(
        (wide["export_deflator_idx"] > 0) & (wide["import_deflator_idx"] > 0),
        100.0 * wide["export_deflator_idx"] / wide["import_deflator_idx"],
        np.nan,
    )

    _consecutive_yoy_and_log(wide, "exports_usd", "exports_yoy_pct", "exports_log_growth")
    _consecutive_yoy_and_log(
        wide, "exports_real_usd", "exports_real_yoy_pct", "exports_real_log_growth"
    )
    _consecutive_yoy_and_log(wide, "imports_usd", "imports_yoy_pct", "imports_log_growth")

    wide["preferential_tariff_margin_pp"] = (
        wide["tariff_mfn_weighted_pct"] - wide["tariff_applied_weighted_pct"]
    )
    wide["tariff_composition_gap_pp"] = (
        wide["tariff_applied_simple_pct"] - wide["tariff_applied_weighted_pct"]
    )

    # Sovereign share is computed strictly across non-aggregate economies per year.
    sov_mask = wide["is_aggregate"].eq(False) & wide["exports_usd"].notna() & (wide["exports_usd"] > 0)
    yearly_sov_exports = wide.loc[sov_mask].groupby("year")["exports_usd"].transform("sum")
    wide["global_export_share_pct"] = np.nan
    wide.loc[sov_mask, "global_export_share_pct"] = (
        100.0 * wide.loc[sov_mask, "exports_usd"] / yearly_sov_exports
    )

    return wide


__all__ = ["INDICATOR_COLUMN_MAP", "build_country_year_panel"]
