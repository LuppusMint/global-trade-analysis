"""Dimensional integrity and forbidden-aggregation tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.units import (
    InvalidAggregationError,
    UnitMismatchError,
    safe_aggregate,
    validate_single_unit,
)


def test_rejects_mixed_units() -> None:
    df = pd.DataFrame(
        {
            "iso3": ["USA", "USA"],
            "year": [2022, 2022],
            "unit": ["usd_current", "pct_tariff"],
            "value": [3.0e12, 1.5],
        }
    )
    with pytest.raises(UnitMismatchError):
        validate_single_unit(df)
    with pytest.raises(UnitMismatchError):
        safe_aggregate(df, ["year"], op="sum")


def test_rejects_summation_of_intensive_percentages() -> None:
    df = pd.DataFrame(
        {
            "iso3": ["USA", "DEU", "JPN"],
            "year": [2022, 2022, 2022],
            "unit": ["pct_tariff", "pct_tariff", "pct_tariff"],
            "value": [1.5, 1.8, 2.1],
        }
    )
    with pytest.raises(InvalidAggregationError):
        safe_aggregate(df, ["year"], op="sum")

    agg = safe_aggregate(df, ["year"], op="mean")
    assert len(agg) == 1
    assert agg["value"].iloc[0] == pytest.approx(1.8)
    assert agg["unit"].iloc[0] == "pct_tariff"


def test_allows_summation_of_extensive_usd() -> None:
    df = pd.DataFrame(
        {
            "iso3": ["USA", "DEU"],
            "year": [2022, 2022],
            "unit": ["usd_constant_2015", "usd_constant_2015"],
            "value": [2.5e12, 1.5e12],
        }
    )
    agg = safe_aggregate(df, ["year"], op="sum")
    assert agg["value"].iloc[0] == pytest.approx(4.0e12)
