"""Schema, provenance, checksum, and temporal maturity tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.units import INDICATOR_SPECS
from src.data.loader import (
    DEFAULT_COVERAGE_PARQUET,
    DEFAULT_ECONOMIES_PARQUET,
    DEFAULT_PROVENANCE_PATH,
    DEFAULT_TRADE_PARQUET,
    load_coverage_audit,
    load_economies,
    load_provenance,
    load_trade_data,
    verify_parquet_checksum,
)


def test_provenance_checksum_and_relative_paths() -> None:
    assert DEFAULT_PROVENANCE_PATH.exists()
    prov = load_provenance()
    assert prov["license"] == "CC BY 4.0"
    assert verify_parquet_checksum() is True

    # Ensure zero local absolute paths leaked into PROVENANCE.json
    raw_text = DEFAULT_PROVENANCE_PATH.read_text(encoding="utf-8")
    assert "/home/" not in raw_text
    assert "/Users/" not in raw_text
    assert Path(prov["files"]["world_bank_trade"]["path"]).as_posix() == "data/processed/world_bank_trade.parquet"


def test_canonical_parquet_schema_and_uniqueness() -> None:
    df = pd.read_parquet(DEFAULT_TRADE_PARQUET)
    expected_cols = [
        "iso3",
        "country",
        "region",
        "income_level",
        "is_aggregate",
        "year",
        "indicator_code",
        "indicator_name",
        "unit",
        "agg_method",
        "value",
    ]
    assert list(df.columns) == expected_cols
    assert df["value"].notna().all()
    assert set(df["indicator_code"].unique()) == set(INDICATOR_SPECS.keys())
    assert df.duplicated(subset=["iso3", "year", "indicator_code"]).sum() == 0


def test_sovereign_exclusion_and_maturity_bounds() -> None:
    economies = load_economies(DEFAULT_ECONOMIES_PARQUET)
    assert economies["is_aggregate"].any()
    assert (~economies["is_aggregate"]).any()

    sov_only = load_trade_data(DEFAULT_TRADE_PARQUET, exclude_aggregates=True)
    assert sov_only["is_aggregate"].eq(False).all()
    assert "WLD" not in set(sov_only["iso3"].unique())

    cov = load_coverage_audit(DEFAULT_COVERAGE_PARQUET)
    exp_2024 = cov[(cov["indicator_code"] == "NE.EXP.GNFS.CD") & (cov["year"] == 2024)].iloc[0]
    exp_2025 = cov[(cov["indicator_code"] == "NE.EXP.GNFS.CD") & (cov["year"] == 2025)].iloc[0]
    tar_2022 = cov[(cov["indicator_code"] == "TM.TAX.MRCH.WM.AR.ZS") & (cov["year"] == 2022)].iloc[0]
    tar_2023 = cov[(cov["indicator_code"] == "TM.TAX.MRCH.WM.AR.ZS") & (cov["year"] == 2023)].iloc[0]

    assert exp_2024["maturity"] == "complete"
    assert exp_2025["maturity"] == "provisional"
    assert tar_2022["maturity"] == "complete"
    assert tar_2023["maturity"] == "no_data"
