"""Non-parametric trend inference (Theil-Sen, Hamed-Rao MK, BH FDR) and structural breaks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p.copy()
    valid = np.isfinite(p)
    q = np.full(m, np.nan, dtype=np.float64)
    if not np.any(valid):
        return q

    pv = np.clip(p[valid], 0.0, 1.0)
    k = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    raw_q = ranked * k / np.arange(1, k + 1, dtype=np.float64)
    # Enforce monotonicity from largest to smallest rank.
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out = np.empty(k, dtype=np.float64)
    out[order] = monotone_q
    q[valid] = out
    return q


def theil_sen_hamed_rao(
    years: np.ndarray | pd.Series | list[int],
    values: np.ndarray | pd.Series | list[float],
    *,
    log_transform: bool = False,
) -> dict[str, float]:
    """Compute Theil-Sen slope and Hamed-Rao (1998) autocorrelation-corrected Mann-Kendall test.

    When ``log_transform=True``, values are transformed via ``ln(y)`` prior to trend
    estimation so the Theil-Sen slope represents annual logarithmic growth and
    ``implied_cagr_pct = 100 * (exp(slope) - 1)``.
    """
    x_arr = np.asarray(years, dtype=np.float64)
    y_arr = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if log_transform:
        mask = mask & (y_arr > 0.0)
    x = x_arr[mask]
    y = y_arr[mask]

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if log_transform:
        y = np.log(y)

    n = len(x)
    if n < 5:
        return {
            "n_obs": float(n),
            "theil_sen_slope": np.nan,
            "theil_sen_intercept": np.nan,
            "implied_cagr_pct": np.nan,
            "mk_s": np.nan,
            "mk_tau": np.nan,
            "ess_ratio": np.nan,
            "z_mk_original": np.nan,
            "p_mk_original": np.nan,
            "z_hamed_rao": np.nan,
            "p_hamed_rao": np.nan,
        }

    # Exact pairwise Theil-Sen slopes and Mann-Kendall S statistic.
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    tri_i, tri_j = np.triu_indices(n, k=1)
    dx_pairs = dx[tri_i, tri_j]
    dy_pairs = dy[tri_i, tri_j]
    valid_dx = dx_pairs != 0.0
    slopes = dy_pairs[valid_dx] / dx_pairs[valid_dx]
    sen_slope = float(np.median(slopes)) if len(slopes) > 0 else 0.0
    sen_intercept = float(np.median(y - sen_slope * x))

    signs = np.sign(dy_pairs)
    mk_s = float(np.sum(signs))
    denom_tau = n * (n - 1) / 2.0
    mk_tau = mk_s / denom_tau if denom_tau > 0 else 0.0

    # Classical Mann-Kendall variance with tie correction.
    _, tie_counts = np.unique(y, return_counts=True)
    tie_term = np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    var_s = max(var_s, 1e-12)

    if mk_s > 0:
        z_orig = (mk_s - 1.0) / np.sqrt(var_s)
    elif mk_s < 0:
        z_orig = (mk_s + 1.0) / np.sqrt(var_s)
    else:
        z_orig = 0.0
    p_orig = float(2.0 * stats.norm.sf(abs(z_orig)))

    # Hamed & Rao (1998) variance inflation using detrended ranks.
    detrended = y - sen_slope * x
    ranks = stats.rankdata(detrended)
    r_centered = ranks - np.mean(ranks)
    denom_acf = float(np.sum(r_centered * r_centered))

    ess_correction = 0.0
    if denom_acf > 0.0 and n >= 8:
        z_crit = stats.norm.ppf(0.975)  # alpha = 0.05 two-sided
        max_lag = min(n - 3, max(1, n // 3))
        for k in range(1, max_lag + 1):
            acf_k = float(np.sum(r_centered[:-k] * r_centered[k:]) / denom_acf)
            # Significance threshold under white noise: +/- z_crit / sqrt(n)
            if abs(acf_k) > z_crit / np.sqrt(n):
                ess_correction += (n - k) * (n - k - 1) * (n - k - 2) * acf_k

    n_star_ratio = 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * ess_correction
    n_star_ratio = float(max(0.25, n_star_ratio))
    var_s_mod = var_s * n_star_ratio

    if mk_s > 0:
        z_hr = (mk_s - 1.0) / np.sqrt(var_s_mod)
    elif mk_s < 0:
        z_hr = (mk_s + 1.0) / np.sqrt(var_s_mod)
    else:
        z_hr = 0.0
    p_hr = float(2.0 * stats.norm.sf(abs(z_hr)))

    implied_cagr_pct = float(100.0 * (np.exp(sen_slope) - 1.0)) if log_transform else np.nan
    return {
        "n_obs": float(n),
        "theil_sen_slope": sen_slope,
        "theil_sen_intercept": sen_intercept,
        "implied_cagr_pct": implied_cagr_pct,
        "mk_s": mk_s,
        "mk_tau": float(mk_tau),
        "ess_ratio": n_star_ratio,
        "z_mk_original": float(z_orig),
        "p_mk_original": p_orig,
        "z_hamed_rao": float(z_hr),
        "p_hamed_rao": p_hr,
    }


def analyze_group_trends(
    panel_df: pd.DataFrame,
    *,
    group_col: str = "iso3",
    value_col: str = "exports_real_usd",
    start_year: int = 1990,
    end_year: int = 2024,
    min_obs: int = 15,
    log_transform: bool = True,
) -> pd.DataFrame:
    """Estimate Theil-Sen + Hamed-Rao trends across entities with BH FDR q-values."""
    sub = panel_df[
        panel_df["is_aggregate"].eq(False)
        & (panel_df["year"] >= start_year)
        & (panel_df["year"] <= end_year)
        & panel_df[value_col].notna()
    ].copy()
    if log_transform:
        sub = sub[sub[value_col] > 0.0]

    rows: list[dict] = []
    for key, grp in sub.groupby(group_col):
        grp_sorted = grp.sort_values("year")
        if len(grp_sorted) < min_obs:
            continue
        res = theil_sen_hamed_rao(
            grp_sorted["year"].to_numpy(),
            grp_sorted[value_col].to_numpy(),
            log_transform=log_transform,
        )
        first_row = grp_sorted.iloc[0]
        last_row = grp_sorted.iloc[-1]
        rows.append(
            {
                group_col: key,
                "country": first_row["country"] if "country" in grp_sorted.columns else str(key),
                "region": first_row["region"] if "region" in grp_sorted.columns else "",
                "value_col": value_col,
                "first_year": int(first_row["year"]),
                "last_year": int(last_row["year"]),
                "last_value": float(last_row[value_col]),
                **res,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_bh_hamed_rao"] = benjamini_hochberg_fdr(out["p_hamed_rao"].to_numpy())
    out["significant_fdr_05"] = out["q_bh_hamed_rao"] < 0.05
    return out.sort_values("q_bh_hamed_rao", ascending=True).reset_index(drop=True)


def _chow_f_for_split(y: np.ndarray, x: np.ndarray, split_idx: int) -> tuple[float, float]:
    """Compute exact Chow F-statistic for mean/slope shift at ``split_idx``."""
    n = len(y)
    # Model: y = b0 + b1 * t (p = 2 parameters per regime)
    design = np.column_stack([np.ones(n), x])
    beta_pool, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    rss_pool = float(np.sum((y - design @ beta_pool) ** 2))

    y1, d1 = y[:split_idx], design[:split_idx]
    y2, d2 = y[split_idx:], design[split_idx:]
    p = design.shape[1]
    if len(y1) <= p or len(y2) <= p:
        return np.nan, np.nan

    b1, _, _, _ = np.linalg.lstsq(d1, y1, rcond=None)
    b2, _, _, _ = np.linalg.lstsq(d2, y2, rcond=None)
    rss_unrestricted = float(np.sum((y1 - d1 @ b1) ** 2) + np.sum((y2 - d2 @ b2) ** 2))
    df2 = n - 2 * p
    if df2 <= 0 or rss_unrestricted <= 0.0:
        return np.nan, np.nan
    f_stat = ((rss_pool - rss_unrestricted) / p) / (rss_unrestricted / df2)
    f_stat = float(max(0.0, f_stat))
    p_val = float(stats.f.sf(f_stat, p, df2))
    return f_stat, p_val


def chow_test_log_growth(
    years: np.ndarray | pd.Series | list[int],
    log_growth: np.ndarray | pd.Series | list[float],
    break_year: int,
) -> dict[str, float | int]:
    """Perform exact Chow F-test at ``break_year`` on annual log-growth series."""
    y_idx = np.asarray(years, dtype=int)
    g = np.asarray(log_growth, dtype=np.float64)
    mask = np.isfinite(g)
    y_idx = y_idx[mask]
    g = g[mask]
    order = np.argsort(y_idx)
    y_idx = y_idx[order]
    g = g[order]

    split_positions = np.where(y_idx >= int(break_year))[0]
    if len(split_positions) == 0:
        raise ValueError(f"Break year {break_year} exceeds sample range {y_idx.min()}..{y_idx.max()}.")
    split_idx = int(split_positions[0])
    x = (y_idx - y_idx[0]).astype(np.float64)
    f_stat, p_val = _chow_f_for_split(g, x, split_idx)
    return {
        "break_year": int(break_year),
        "f_stat": f_stat,
        "p_value": p_val,
        "mean_before": float(np.mean(g[:split_idx])) if split_idx > 0 else np.nan,
        "mean_after": float(np.mean(g[split_idx:])) if split_idx < len(g) else np.nan,
        "n_before": int(split_idx),
        "n_after": int(len(g) - split_idx),
    }


def quandt_likelihood_ratio_test(
    years: np.ndarray | pd.Series | list[int],
    log_growth: np.ndarray | pd.Series | list[float],
    *,
    trim: float = 0.15,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Sup-Wald (Quandt Likelihood Ratio) test for an unknown structural break date.

    Uses wild/residual bootstrap under the null of constant linear trend across
    interior candidate break dates ``[ceil(trim*T), floor((1-trim)*T)]``.
    """
    y_idx = np.asarray(years, dtype=int)
    g = np.asarray(log_growth, dtype=np.float64)
    mask = np.isfinite(g)
    y_idx = y_idx[mask]
    g = g[mask]
    order = np.argsort(y_idx)
    y_idx = y_idx[order]
    g = g[order]

    n = len(g)
    x = (y_idx - y_idx[0]).astype(np.float64)
    lo = max(4, int(np.ceil(trim * n)))
    hi = min(n - 4, int(np.floor((1.0 - trim) * n)))
    if hi <= lo:
        raise ValueError(f"Time series too short (n={n}) for trimmed QLR break scan.")

    f_profile: list[dict[str, float | int]] = []
    for k in range(lo, hi + 1):
        f_val, p_pt = _chow_f_for_split(g, x, k)
        if np.isfinite(f_val):
            f_profile.append({"year": int(y_idx[k]), "f_stat": f_val, "pointwise_p": p_pt})

    best = max(f_profile, key=lambda r: float(r["f_stat"]))
    sup_f = float(best["f_stat"])
    est_year = int(best["year"])

    # Residual bootstrap under H0: y = b0 + b1*x + eps.
    design = np.column_stack([np.ones(n), x])
    beta_null, _, _, _ = np.linalg.lstsq(design, g, rcond=None)
    fitted = design @ beta_null
    resid = g - fitted
    resid = resid - np.mean(resid)

    rng = np.random.default_rng(seed)
    boot_sup_f = np.empty(n_boot, dtype=np.float64)
    candidate_k = [k for k in range(lo, hi + 1)]
    for b in range(n_boot):
        # Wild bootstrap (Rademacher weights) preserves potential heteroscedasticity.
        signs = rng.choice([-1.0, 1.0], size=n)
        y_star = fitted + resid * signs
        max_f = 0.0
        for k in candidate_k:
            fb, _ = _chow_f_for_split(y_star, x, k)
            if np.isfinite(fb) and fb > max_f:
                max_f = fb
        boot_sup_f[b] = max_f

    p_sup = float((1.0 + np.sum(boot_sup_f >= sup_f)) / (n_boot + 1.0))
    return {
        "sup_f": sup_f,
        "estimated_break_year": est_year,
        "bootstrap_p_value": p_sup,
        "trim": float(trim),
        "n_obs": int(n),
        "n_boot": int(n_boot),
        "f_profile": f_profile,
    }


def detect_robust_shocks(
    years: np.ndarray | pd.Series | list[int],
    log_growth: np.ndarray | pd.Series | list[float],
    *,
    threshold: float = 2.5,
) -> list[dict[str, float | int]]:
    """Detect single-year outlier shocks using Modified Z-score based on MAD.

    Explicitly guards against ``MAD == 0`` (constant series or majority ties) by
    falling back to sample standard deviation or returning no shocks instead of
    raising ``ZeroDivisionError``.
    """
    y_idx = np.asarray(years, dtype=int)
    g = np.asarray(log_growth, dtype=np.float64)
    mask = np.isfinite(g)
    y_idx = y_idx[mask]
    g = g[mask]
    if len(g) < 4:
        return []

    med = float(np.median(g))
    mad = float(np.median(np.abs(g - med)))
    if mad > 1e-12:
        mod_z = 0.67448975 * (g - med) / mad
    else:
        std = float(np.std(g, ddof=1))
        if std <= 1e-12:
            return []
        mod_z = (g - np.mean(g)) / std

    shocks = []
    for yr, val, z_val in zip(y_idx, g, mod_z, strict=True):
        if abs(z_val) >= threshold:
            shocks.append(
                {
                    "year": int(yr),
                    "log_growth": float(val),
                    "yoy_pct": float(100.0 * (np.exp(val) - 1.0)),
                    "modified_z": float(z_val),
                    "direction": "contraction" if z_val < 0 else "expansion",
                }
            )
    return sorted(shocks, key=lambda r: abs(float(r["modified_z"])), reverse=True)


__all__ = [
    "analyze_group_trends",
    "benjamini_hochberg_fdr",
    "chow_test_log_growth",
    "detect_robust_shocks",
    "quandt_likelihood_ratio_test",
    "theil_sen_hamed_rao",
]
