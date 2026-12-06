"""Reporting-coverage and temporal-maturity auditing for sovereign economies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_coverage_matrix(
    df: pd.DataFrame,
    total_sovereigns: int | None = None,
    baseline_years: tuple[int, int] = (2015, 2022),
    complete_ratio: float = 0.85,
) -> pd.DataFrame:
    """Compute annual sovereign reporting counts and maturity tags per indicator.

    A year ``t`` is tagged:
    - ``no_data`` when 0 sovereign economies report finite observations;
    - ``complete`` when reporting sovereign count ``n >= complete_ratio * baseline_median``,
      where ``baseline_median`` is the median sovereign count over ``baseline_years``
      (years with ``n > 0``);
    - ``provisional`` otherwise (e.g., partial-reporting latest year ``2025``).
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "indicator_code",
                "year",
                "sovereign_count",
                "total_sovereigns",
                "coverage_pct",
                "baseline_median",
                "maturity",
            ]
        )

    sovereigns = df[df["is_aggregate"].eq(False)].copy()
    if total_sovereigns is None:
        total_sovereigns = int(sovereigns["iso3"].nunique())

    years_all = sorted(df["year"].astype(int).unique().tolist())
    indicators = sorted(df["indicator_code"].unique().tolist())

    counts = (
        sovereigns.groupby(["indicator_code", "year"], as_index=False)["iso3"]
        .nunique()
        .rename(columns={"iso3": "sovereign_count"})
    )

    grid = pd.MultiIndex.from_product(
        [indicators, years_all], names=["indicator_code", "year"]
    ).to_frame(index=False)
    matrix = grid.merge(counts, on=["indicator_code", "year"], how="left")
    matrix["sovereign_count"] = matrix["sovereign_count"].fillna(0).astype(int)
    matrix["total_sovereigns"] = int(total_sovereigns)
    matrix["coverage_pct"] = (
        (matrix["sovereign_count"] / max(1, total_sovereigns)) * 100.0
    ).round(2)

    b_start, b_end = baseline_years
    base_rows = matrix[
        (matrix["year"] >= b_start)
        & (matrix["year"] <= b_end)
        & (matrix["sovereign_count"] > 0)
    ]
    medians = (
        base_rows.groupby("indicator_code")["sovereign_count"]
        .median()
        .rename("baseline_median")
        .reset_index()
    )
    matrix = matrix.merge(medians, on="indicator_code", how="left")
    matrix["baseline_median"] = matrix["baseline_median"].fillna(0.0)

    def _tag_row(row: pd.Series) -> str:
        n = int(row["sovereign_count"])
        med = float(row["baseline_median"])
        if n == 0:
            return "no_data"
        if med > 0.0 and n >= complete_ratio * med:
            return "complete"
        if med == 0.0 and n > 0:
            return "complete"
        return "provisional"

    matrix["maturity"] = matrix.apply(_tag_row, axis=1)
    matrix["year"] = matrix["year"].astype(np.int16)
    return matrix.sort_values(["indicator_code", "year"]).reset_index(drop=True)


def get_effective_complete_year(
    coverage_df: pd.DataFrame,
    indicator_code: str,
) -> int | None:
    """Return the latest year marked ``complete`` for ``indicator_code``."""
    sub = coverage_df[
        (coverage_df["indicator_code"] == indicator_code)
        & (coverage_df["maturity"] == "complete")
    ]
    if sub.empty:
        return None
    return int(sub["year"].max())


__all__ = ["compute_coverage_matrix", "get_effective_complete_year"]
