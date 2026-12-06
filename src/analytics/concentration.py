"""Market concentration, multipolarity, and inequality metrics with bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _clean_positive(values: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return arr


def compute_hhi(values: np.ndarray | pd.Series | list[float]) -> tuple[float, float, float]:
    """Return ``(hhi, hhi_normalized, effective_n)`` on positive values.

    - ``hhi = sum(s_i^2)`` in ``[1/N, 1]`` where ``s_i = x_i / sum(x)``
    - ``hhi_normalized = (hhi - 1/N) / (1 - 1/N)`` in ``[0, 1]`` for ``N > 1``
    - ``effective_n = 1 / hhi`` (effective number of equal-sized exporters)
    """
    arr = _clean_positive(values)
    n = len(arr)
    if n == 0:
        return np.nan, np.nan, np.nan
    total = float(arr.sum())
    if total <= 0.0:
        return np.nan, np.nan, np.nan
    shares = arr / total
    hhi = float(np.sum(shares * shares))
    if n == 1:
        return 1.0, 1.0, 1.0
    inv_n = 1.0 / n
    hhi_norm = (hhi - inv_n) / (1.0 - inv_n)
    effective_n = 1.0 / hhi
    return hhi, float(max(0.0, min(1.0, hhi_norm))), float(effective_n)


def compute_shannon_entropy(
    values: np.ndarray | pd.Series | list[float],
) -> tuple[float, float, float]:
    """Return ``(entropy_nats, perplexity, normalized_entropy)``.

    - ``H = -sum(s_i * ln(s_i))``
    - ``perplexity = exp(H)``
    - ``normalized_entropy = H / ln(N)`` in ``[0, 1]`` for ``N > 1``
    """
    arr = _clean_positive(values)
    n = len(arr)
    if n == 0:
        return np.nan, np.nan, np.nan
    if n == 1:
        return 0.0, 1.0, 0.0
    shares = arr / float(arr.sum())
    entropy = float(-np.sum(shares * np.log(shares)))
    perplexity = float(np.exp(entropy))
    norm_entropy = float(entropy / np.log(n))
    return entropy, perplexity, float(max(0.0, min(1.0, norm_entropy)))


def compute_gini(values: np.ndarray | pd.Series | list[float]) -> float:
    """Compute exact Gini coefficient over non-negative observations."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0.0)]
    n = len(arr)
    if n == 0:
        return np.nan
    total = float(arr.sum())
    if total == 0.0:
        return 0.0
    if n == 1:
        return 0.0
    sorted_vals = np.sort(arr)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * np.sum(ranks * sorted_vals)) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def compute_top_k_share(values: np.ndarray | pd.Series | list[float], k: int) -> float:
    """Compute share (%) captured by the top ``k`` positive entries."""
    arr = _clean_positive(values)
    if len(arr) == 0:
        return np.nan
    total = float(arr.sum())
    top_sum = float(np.sort(arr)[-min(k, len(arr)) :].sum())
    return float(100.0 * top_sum / total)


def _metrics_for_vector(arr: np.ndarray) -> dict[str, float]:
    hhi, hhi_norm, eff_n = compute_hhi(arr)
    ent, perp, norm_ent = compute_shannon_entropy(arr)
    gini = compute_gini(arr)
    cr5 = compute_top_k_share(arr, 5)
    cr10 = compute_top_k_share(arr, 10)
    return {
        "n_economies": float(len(arr)),
        "hhi": hhi,
        "hhi_normalized": hhi_norm,
        "effective_n": eff_n,
        "shannon_entropy": ent,
        "perplexity": perp,
        "normalized_entropy": norm_ent,
        "gini": gini,
        "cr5_pct": cr5,
        "cr10_pct": cr10,
    }


def compute_annual_concentration(
    panel_df: pd.DataFrame,
    *,
    value_col: str = "exports_usd",
    start_year: int = 1990,
    end_year: int = 2024,
    balanced_start: int = 1995,
    benchmark_years: tuple[int, ...] = (1995, 2001, 2008, 2019, 2024),
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Compute annual concentration metrics on full and balanced sovereign cohorts.

    Returns
    -------
    annual_df:
        Annual time series for both ``full_sovereign`` and ``balanced_cohort`` panels.
    bootstrap_df:
        Non-parametric bootstrap 95% percentile intervals at ``benchmark_years`` plus the
        paired change ``delta_<end>_minus_<balanced_start>`` on the balanced cohort.
    balanced_isos:
        Sorted list of ISO3 codes present with positive ``value_col`` in every year
        from ``balanced_start`` to ``end_year``.
    """
    sov = panel_df[
        panel_df["is_aggregate"].eq(False)
        & (panel_df["year"] >= start_year)
        & (panel_df["year"] <= end_year)
        & panel_df[value_col].notna()
        & (panel_df[value_col] > 0.0)
    ].copy()

    bal_years = list(range(balanced_start, end_year + 1))
    bal_sub = sov[sov["year"].isin(bal_years)]
    counts_per_iso = bal_sub.groupby("iso3")["year"].nunique()
    balanced_isos = sorted(counts_per_iso[counts_per_iso == len(bal_years)].index.tolist())

    records: list[dict] = []
    for panel_name, sub_df, yr_min in [
        ("full_sovereign", sov, start_year),
        ("balanced_cohort", sov[sov["iso3"].isin(balanced_isos)], balanced_start),
    ]:
        for yr in range(yr_min, end_year + 1):
            vals = sub_df.loc[sub_df["year"] == yr, value_col].to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            m = _metrics_for_vector(vals)
            records.append({"panel": panel_name, "year": int(yr), **m})

    annual_df = pd.DataFrame(records).sort_values(["panel", "year"]).reset_index(drop=True)

    # Bootstrap 95% CIs on benchmark years (cross-sectional) and paired balanced delta.
    rng = np.random.default_rng(seed)
    boot_records: list[dict] = []
    metrics_to_boot = ["hhi", "effective_n", "normalized_entropy", "gini", "cr5_pct"]

    for panel_name, sub_df in [
        ("full_sovereign", sov),
        ("balanced_cohort", sov[sov["iso3"].isin(balanced_isos)]),
    ]:
        for yr in benchmark_years:
            vals = sub_df.loc[sub_df["year"] == yr, value_col].to_numpy(dtype=np.float64)
            n = len(vals)
            if n < 5:
                continue
            point = _metrics_for_vector(vals)
            draws: dict[str, list[float]] = {k: [] for k in metrics_to_boot}
            for _ in range(n_boot):
                sample = vals[rng.integers(0, n, size=n)]
                sm = _metrics_for_vector(sample)
                for k in metrics_to_boot:
                    draws[k].append(sm[k])
            for k in metrics_to_boot:
                arr_d = np.asarray(draws[k], dtype=np.float64)
                boot_records.append(
                    {
                        "panel": panel_name,
                        "target": str(yr),
                        "metric": k,
                        "point_estimate": point[k],
                        "ci_low_95": float(np.percentile(arr_d, 2.5)),
                        "ci_high_95": float(np.percentile(arr_d, 97.5)),
                        "n_economies": int(n),
                        "n_boot": int(n_boot),
                    }
                )

    # Paired bootstrap over the constant balanced cohort for (end_year - balanced_start).
    bal_wide = (
        sov[sov["iso3"].isin(balanced_isos) & sov["year"].isin([balanced_start, end_year])]
        .pivot(index="iso3", columns="year", values=value_col)
        .dropna()
    )
    if len(bal_wide) >= 5 and balanced_start in bal_wide.columns and end_year in bal_wide.columns:
        v0 = bal_wide[balanced_start].to_numpy(dtype=np.float64)
        v1 = bal_wide[end_year].to_numpy(dtype=np.float64)
        n_b = len(v0)
        p0 = _metrics_for_vector(v0)
        p1 = _metrics_for_vector(v1)
        paired_draws: dict[str, list[float]] = {k: [] for k in metrics_to_boot}
        for _ in range(n_boot):
            idx = rng.integers(0, n_b, size=n_b)
            m0 = _metrics_for_vector(v0[idx])
            m1 = _metrics_for_vector(v1[idx])
            for k in metrics_to_boot:
                paired_draws[k].append(m1[k] - m0[k])
        for k in metrics_to_boot:
            arr_d = np.asarray(paired_draws[k], dtype=np.float64)
            boot_records.append(
                {
                    "panel": "balanced_cohort",
                    "target": f"delta_{end_year}_minus_{balanced_start}",
                    "metric": k,
                    "point_estimate": float(p1[k] - p0[k]),
                    "ci_low_95": float(np.percentile(arr_d, 2.5)),
                    "ci_high_95": float(np.percentile(arr_d, 97.5)),
                    "n_economies": int(n_b),
                    "n_boot": int(n_boot),
                }
            )

    bootstrap_df = pd.DataFrame(boot_records)
    return annual_df, bootstrap_df, balanced_isos


__all__ = [
    "compute_annual_concentration",
    "compute_gini",
    "compute_hhi",
    "compute_shannon_entropy",
    "compute_top_k_share",
]
