"""Dimensional integrity registry and aggregation guards for World Bank indicators."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class UnitMismatchError(ValueError):
    """Raised when an operation attempts to combine observations with incompatible units."""


class InvalidAggregationError(ValueError):
    """Raised when a non-extensive intensive ratio/rate is aggregated by summation."""


@dataclass(frozen=True)
class IndicatorSpec:
    """Canonical dimensional specification for a World Bank WDI indicator."""

    code: str
    canonical_name: str
    unit: str
    agg_method: str
    indicator_group: str


INDICATOR_SPECS: dict[str, IndicatorSpec] = {
    "NE.EXP.GNFS.CD": IndicatorSpec(
        code="NE.EXP.GNFS.CD",
        canonical_name="Exports of goods and services (current US$)",
        unit="usd_current",
        agg_method="sum",
        indicator_group="trade_nominal",
    ),
    "NE.IMP.GNFS.CD": IndicatorSpec(
        code="NE.IMP.GNFS.CD",
        canonical_name="Imports of goods and services (current US$)",
        unit="usd_current",
        agg_method="sum",
        indicator_group="trade_nominal",
    ),
    "NE.EXP.GNFS.KD": IndicatorSpec(
        code="NE.EXP.GNFS.KD",
        canonical_name="Exports of goods and services (constant 2015 US$)",
        unit="usd_constant_2015",
        agg_method="sum",
        indicator_group="trade_real",
    ),
    "NE.IMP.GNFS.KD": IndicatorSpec(
        code="NE.IMP.GNFS.KD",
        canonical_name="Imports of goods and services (constant 2015 US$)",
        unit="usd_constant_2015",
        agg_method="sum",
        indicator_group="trade_real",
    ),
    "NY.GDP.MKTP.CD": IndicatorSpec(
        code="NY.GDP.MKTP.CD",
        canonical_name="GDP (current US$)",
        unit="usd_current",
        agg_method="sum",
        indicator_group="macro_nominal",
    ),
    "NY.GDP.MKTP.KD": IndicatorSpec(
        code="NY.GDP.MKTP.KD",
        canonical_name="GDP (constant 2015 US$)",
        unit="usd_constant_2015",
        agg_method="sum",
        indicator_group="macro_real",
    ),
    "NE.TRD.GNFS.ZS": IndicatorSpec(
        code="NE.TRD.GNFS.ZS",
        canonical_name="Trade (% of GDP)",
        unit="pct_gdp",
        agg_method="mean",
        indicator_group="openness",
    ),
    "TM.TAX.MRCH.WM.AR.ZS": IndicatorSpec(
        code="TM.TAX.MRCH.WM.AR.ZS",
        canonical_name="Tariff rate, applied, weighted mean, all products (%)",
        unit="pct_tariff",
        agg_method="mean",
        indicator_group="tariff",
    ),
    "TM.TAX.MRCH.SM.AR.ZS": IndicatorSpec(
        code="TM.TAX.MRCH.SM.AR.ZS",
        canonical_name="Tariff rate, applied, simple mean, all products (%)",
        unit="pct_tariff",
        agg_method="mean",
        indicator_group="tariff",
    ),
    "TM.TAX.MRCH.WM.FN.ZS": IndicatorSpec(
        code="TM.TAX.MRCH.WM.FN.ZS",
        canonical_name="Tariff rate, MFN, weighted mean, all products (%)",
        unit="pct_tariff",
        agg_method="mean",
        indicator_group="tariff",
    ),
    "TM.TAX.MRCH.SM.FN.ZS": IndicatorSpec(
        code="TM.TAX.MRCH.SM.FN.ZS",
        canonical_name="Tariff rate, MFN, simple mean, all products (%)",
        unit="pct_tariff",
        agg_method="mean",
        indicator_group="tariff",
    ),
}

EXTENSIVE_UNITS: frozenset[str] = frozenset({"usd_current", "usd_constant_2015"})
INTENSIVE_UNITS: frozenset[str] = frozenset({"pct_gdp", "pct_tariff"})


def validate_single_unit(df: pd.DataFrame, unit_col: str = "unit") -> str:
    """Ensure a tidy trade DataFrame contains exactly one non-null dimensional unit."""
    if df.empty:
        raise UnitMismatchError("Cannot validate unit on an empty DataFrame.")
    if unit_col not in df.columns:
        raise UnitMismatchError(f"Missing dimensional column '{unit_col}'.")
    units = df[unit_col].dropna().unique().tolist()
    if len(units) != 1:
        raise UnitMismatchError(
            f"Expected exactly one dimensional unit before aggregation, got {units}."
        )
    return str(units[0])


def safe_aggregate(
    df: pd.DataFrame,
    group_cols: list[str],
    op: str = "sum",
    value_col: str = "value",
    unit_col: str = "unit",
) -> pd.DataFrame:
    """Aggregate a tidy indicator slice while enforcing dimensional invariance.

    Summation is forbidden on intensive percentage/ratio quantities (``pct_gdp``,
    ``pct_tariff``) and across heterogeneous units.
    """
    unit = validate_single_unit(df, unit_col=unit_col)
    if op == "sum" and unit not in EXTENSIVE_UNITS:
        raise InvalidAggregationError(
            f"Summation is invalid for intensive unit '{unit}'. Use 'mean' or 'median'."
        )
    allowed_ops = {"sum", "mean", "median", "min", "max", "count"}
    if op not in allowed_ops:
        raise InvalidAggregationError(f"Unsupported aggregation operator '{op}'.")

    grouped = df.groupby(group_cols, as_index=False)[value_col].agg(op)
    grouped[unit_col] = unit
    return grouped


__all__ = [
    "EXTENSIVE_UNITS",
    "INDICATOR_SPECS",
    "INTENSIVE_UNITS",
    "IndicatorSpec",
    "InvalidAggregationError",
    "UnitMismatchError",
    "safe_aggregate",
    "validate_single_unit",
]
