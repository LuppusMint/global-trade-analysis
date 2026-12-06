"""Panel econometrics: rank correlations and Two-Way Fixed Effects (TWFE) with Arellano clustered SEs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def compute_tariff_openness_correlations(
    panel_df: pd.DataFrame,
    *,
    start_year: int = 1990,
    end_year: int = 2022,
) -> list[dict]:
    """Compute Spearman rho and Kendall tau between applied weighted tariffs and trade openness."""
    sub = panel_df[
        panel_df["is_aggregate"].eq(False)
        & (panel_df["year"] >= start_year)
        & (panel_df["year"] <= end_year)
        & panel_df["tariff_applied_weighted_pct"].notna()
        & panel_df["trade_pct_gdp"].notna()
    ].copy()

    specs = [
        (f"Pooled Sovereign Panel ({start_year}-{end_year})", sub),
        ("Cross-Section Year 2000", sub[sub["year"] == 2000]),
        (f"Cross-Section Year {end_year}", sub[sub["year"] == end_year]),
    ]

    results: list[dict] = []
    for label, frame in specs:
        if len(frame) < 10:
            continue
        x = frame["tariff_applied_weighted_pct"].to_numpy(dtype=np.float64)
        y = frame["trade_pct_gdp"].to_numpy(dtype=np.float64)
        sp_r, sp_p = stats.spearmanr(x, y)
        kd_t, kd_p = stats.kendalltau(x, y)
        results.append(
            {
                "sample": label,
                "n_obs": int(len(frame)),
                "n_economies": int(frame["iso3"].nunique()),
                "spearman_rho": float(sp_r),
                "spearman_p": float(sp_p),
                "kendall_tau": float(kd_t),
                "kendall_p": float(kd_p),
            }
        )
    return results


def _within_two_way_demean(
    arr: np.ndarray,
    entity_codes: np.ndarray,
    time_codes: np.ndarray,
    n_entities: int,
    n_times: int,
    tol: float = 1e-12,
    max_iter: int = 1000,
) -> np.ndarray:
    """Project out entity and time fixed effects via alternating projections (unbalanced-safe)."""
    resid = arr.astype(np.float64, copy=True)
    for _ in range(max_iter):
        prev = resid.copy()
        # Entity demean
        for g in range(n_entities):
            mask = entity_codes == g
            resid[mask] -= resid[mask].mean(axis=0)
        # Time demean
        for t in range(n_times):
            mask = time_codes == t
            resid[mask] -= resid[mask].mean(axis=0)
        if np.max(np.abs(resid - prev)) < tol:
            break
    return resid


def estimate_twfe_clustered(
    df: pd.DataFrame,
    *,
    y_col: str,
    x_cols: list[str],
    entity_col: str = "iso3",
    time_col: str = "year",
) -> dict:
    """Estimate Two-Way Fixed Effects OLS with Arellano entity-clustered standard errors.

    Uses alternating two-way projections for unbalanced panels and drops singleton
    entities (with ``< 2`` observations) that are perfectly absorbed by entity FEs.
    """
    needed = [entity_col, time_col, y_col, *x_cols]
    clean = df[needed].replace([np.inf, -np.inf], np.nan).dropna().copy()

    # Drop singleton entity/time cells recursively so absorbed singletons do not distort DoF.
    changed = True
    while changed and not clean.empty:
        before = len(clean)
        e_counts = clean[entity_col].value_counts()
        clean = clean[clean[entity_col].isin(e_counts[e_counts >= 2].index)]
        t_counts = clean[time_col].value_counts()
        clean = clean[clean[time_col].isin(t_counts[t_counts >= 2].index)]
        changed = len(clean) != before

    n_obs = len(clean)
    if n_obs < len(x_cols) + 10:
        raise ValueError(f"Insufficient observations ({n_obs}) after TWFE singleton filtering.")

    entity_cat = pd.Categorical(clean[entity_col])
    time_cat = pd.Categorical(clean[time_col])
    e_codes = np.asarray(entity_cat.codes)
    t_codes = np.asarray(time_cat.codes)
    n_entities = int(len(entity_cat.categories))
    n_times = int(len(time_cat.categories))
    p = len(x_cols)

    y_raw = clean[y_col].to_numpy(dtype=np.float64).reshape(-1, 1)
    x_raw = clean[x_cols].to_numpy(dtype=np.float64)

    stacked = np.hstack([y_raw, x_raw])
    demeaned = _within_two_way_demean(stacked, e_codes, t_codes, n_entities, n_times)
    y_w = demeaned[:, 0]
    x_w = demeaned[:, 1:]

    # Exact least squares on two-way demeaned variables.
    beta, _, _, _ = np.linalg.lstsq(x_w, y_w, rcond=None)
    e_hat = y_w - x_w @ beta

    tss_w = float(np.sum((y_w - np.mean(y_w)) ** 2))
    rss_w = float(np.sum(e_hat**2))
    within_r2 = float(1.0 - rss_w / tss_w) if tss_w > 0.0 else np.nan

    # Arellano country-clustered sandwich variance with finite-sample DoF correction.
    k_total = p + (n_entities - 1) + (n_times - 1) + 1
    df_resid = max(1, n_obs - k_total)
    dof_scale = (n_entities / max(1, n_entities - 1)) * ((n_obs - 1) / df_resid)

    xtx_inv = np.linalg.pinv(x_w.T @ x_w)
    meat = np.zeros((p, p), dtype=np.float64)
    for g in range(n_entities):
        mask = e_codes == g
        xg = x_w[mask]
        eg = e_hat[mask].reshape(-1, 1)
        score_g = xg.T @ eg
        meat += score_g @ score_g.T

    v_cluster = dof_scale * (xtx_inv @ meat @ xtx_inv)
    se_cluster = np.sqrt(np.maximum(np.diag(v_cluster), 0.0))

    df_t = max(1, n_entities - 1)
    t_crit = float(stats.t.ppf(0.975, df=df_t))

    coef_rows = []
    for idx, col in enumerate(x_cols):
        b_val = float(beta[idx])
        se_val = float(se_cluster[idx])
        t_val = float(b_val / se_val) if se_val > 0.0 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_t)) if np.isfinite(t_val) else np.nan
        coef_rows.append(
            {
                "term": col,
                "estimate": b_val,
                "clustered_se": se_val,
                "t_stat": t_val,
                "p_value": p_val,
                "ci_low_95": float(b_val - t_crit * se_val),
                "ci_high_95": float(b_val + t_crit * se_val),
            }
        )

    return {
        "dependent_var": y_col,
        "regressors": x_cols,
        "n_obs": int(n_obs),
        "n_entities": int(n_entities),
        "n_periods": int(n_times),
        "df_cluster": int(df_t),
        "within_r2": within_r2,
        "coefficients": coef_rows,
    }


def run_tariff_openness_econometrics(
    panel_df: pd.DataFrame,
    *,
    start_year: int = 1990,
    end_year: int = 2022,
) -> dict:
    """Run rank correlations and two TWFE clustered specifications over 1990-2022."""
    correlations = compute_tariff_openness_correlations(
        panel_df, start_year=start_year, end_year=end_year
    )

    work = panel_df[
        panel_df["is_aggregate"].eq(False)
        & (panel_df["year"] >= start_year)
        & (panel_df["year"] <= end_year)
    ].copy()
    work["ln_gdp_real"] = np.where(
        work["gdp_real_usd"] > 0.0, np.log(work["gdp_real_usd"]), np.nan
    )
    work["ln_total_trade_real"] = np.where(
        work["total_trade_real_usd"] > 0.0, np.log(work["total_trade_real_usd"]), np.nan
    )
    work["ln_one_plus_tariff"] = np.where(
        work["tariff_applied_weighted_pct"] > -99.0,
        np.log1p(np.maximum(work["tariff_applied_weighted_pct"], 0.0) / 100.0),
        np.nan,
    )

    spec_baseline = estimate_twfe_clustered(
        work,
        y_col="trade_pct_gdp",
        x_cols=["tariff_applied_weighted_pct", "ln_gdp_real"],
    )
    spec_baseline["specification"] = "Baseline TWFE: Trade (% GDP) ~ Applied Weighted Tariff (%) + ln(Real GDP)"

    spec_log = estimate_twfe_clustered(
        work,
        y_col="ln_total_trade_real",
        x_cols=["ln_one_plus_tariff", "ln_gdp_real"],
    )
    spec_log["specification"] = "Log-Log Robustness TWFE: ln(Real Trade) ~ ln(1 + Tariff) + ln(Real GDP)"

    return {
        "sample_window": [int(start_year), int(end_year)],
        "rank_correlations": correlations,
        "twfe_specifications": [spec_baseline, spec_log],
        "identification_caveat": (
            "Two-way fixed effects absorb time-invariant country heterogeneity and common "
            "global shocks, yet residual endogeneity remains possible because tariff "
            "liberalization often coincides with multilateral accessions, exchange-rate "
            "realignments, and broader domestic industrial reforms. Estimates represent "
            "conditional within-country associations rather than structural causal effects."
        ),
    }


__all__ = [
    "compute_tariff_openness_correlations",
    "estimate_twfe_clustered",
    "run_tariff_openness_econometrics",
]
