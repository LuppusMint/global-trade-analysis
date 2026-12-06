"""Mathematical accuracy tests for concentration, trends, breaks, and TWFE econometrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.concentration import compute_gini, compute_hhi, compute_shannon_entropy
from src.analytics.panel import build_country_year_panel
from src.analytics.panel_econometrics import estimate_twfe_clustered
from src.analytics.trends_and_breaks import (
    benjamini_hochberg_fdr,
    chow_test_log_growth,
    detect_robust_shocks,
    theil_sen_hamed_rao,
)


def test_concentration_analytical_bounds() -> None:
    # Equal shares over 4 agents: HHI = 1/4, normalized = 0, effective_n = 4, Gini = 0
    equal = np.array([25.0, 25.0, 25.0, 25.0])
    hhi, hhi_norm, eff_n = compute_hhi(equal)
    assert hhi == pytest.approx(0.25)
    assert hhi_norm == pytest.approx(0.0)
    assert eff_n == pytest.approx(4.0)
    assert compute_gini(equal) == pytest.approx(0.0)

    ent, perp, norm_ent = compute_shannon_entropy(equal)
    assert ent == pytest.approx(np.log(4.0))
    assert perp == pytest.approx(4.0)
    assert norm_ent == pytest.approx(1.0)

    # Near-monopoly check
    skewed = np.array([1000.0, 1.0, 1.0, 1.0])
    _, hhi_norm_s, _ = compute_hhi(skewed)
    assert hhi_norm_s > 0.98
    assert compute_gini(skewed) > 0.70


def test_panel_yoy_gap_guard() -> None:
    df = pd.DataFrame(
        {
            "iso3": ["AAA", "AAA", "AAA"],
            "country": ["Country A", "Country A", "Country A"],
            "region": ["Reg", "Reg", "Reg"],
            "income_level": ["High", "High", "High"],
            "is_aggregate": [False, False, False],
            "year": [2000, 2002, 2003],  # Gap between 2000 and 2002
            "indicator_code": ["NE.EXP.GNFS.CD", "NE.EXP.GNFS.CD", "NE.EXP.GNFS.CD"],
            "value": [100.0, 200.0, 220.0],
        }
    )
    panel = build_country_year_panel(df, include_aggregates=False).sort_values("year")
    assert pd.isna(panel.iloc[0]["exports_yoy_pct"])
    assert pd.isna(panel.iloc[1]["exports_yoy_pct"])  # Guarded against 2-year jump
    assert panel.iloc[2]["exports_yoy_pct"] == pytest.approx(10.0)


def test_theil_sen_chow_and_zero_mad_guard() -> None:
    years = np.arange(2000, 2020)
    vals = 100.0 * np.exp(0.05 * (years - 2000))
    ts_res = theil_sen_hamed_rao(years, vals, log_transform=True)
    assert ts_res["theil_sen_slope"] == pytest.approx(0.05, abs=1e-6)
    assert ts_res["implied_cagr_pct"] == pytest.approx(100.0 * (np.exp(0.05) - 1.0), abs=1e-4)

    # Constant growth series has zero MAD -> must return empty without ZeroDivisionError
    const_growth = np.full(15, 0.04)
    assert detect_robust_shocks(np.arange(2000, 2015), const_growth) == []

    # Synthetic structural regime shift at 2010
    rng = np.random.default_rng(7)
    g = np.concatenate([0.08 + rng.normal(0, 0.005, 10), -0.02 + rng.normal(0, 0.005, 10)])
    chow = chow_test_log_growth(years, g, break_year=2010)
    assert chow["f_stat"] > 50.0
    assert chow["p_value"] < 1e-6

    q = benjamini_hochberg_fdr([0.001, 0.04, 0.50])
    assert q[0] <= q[1] <= q[2]


def test_twfe_clustered_recovers_exact_synthetic_slope() -> None:
    rng = np.random.default_rng(123)
    n_e, n_t = 25, 12
    alpha = rng.normal(0, 2.0, size=n_e)
    gamma = rng.normal(0, 1.5, size=n_t)

    rows = []
    for i in range(n_e):
        for t in range(n_t):
            x1 = rng.normal(5.0, 1.0) + 0.5 * alpha[i]
            x2 = rng.normal(10.0, 1.0) + 0.3 * gamma[t]
            y = alpha[i] + gamma[t] - 1.75 * x1 + 0.85 * x2 + rng.normal(0, 0.02)
            rows.append({"iso3": f"C{i:02d}", "year": 2000 + t, "y": y, "x1": x1, "x2": x2})
    df = pd.DataFrame(rows)

    res = estimate_twfe_clustered(df, y_col="y", x_cols=["x1", "x2"])
    coefs = {c["term"]: c for c in res["coefficients"]}
    assert coefs["x1"]["estimate"] == pytest.approx(-1.75, abs=0.02)
    assert coefs["x2"]["estimate"] == pytest.approx(0.85, abs=0.02)
    assert res["within_r2"] > 0.99
