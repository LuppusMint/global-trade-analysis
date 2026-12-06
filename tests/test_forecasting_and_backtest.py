"""Forecasting interval invariants and strict anti-leakage verification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.forecasting import (
    forecast_arima_log,
    forecast_damped_holt_log,
    forecast_drift_log,
    forecast_ensemble_holt_arima,
    forecast_naive_log,
    run_rolling_origin_backtest,
)


def _synthetic_positive_series(n: int = 35, seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    years = np.arange(1990, 1990 + n)
    log_y = 10.0 + 0.045 * np.arange(n) + np.cumsum(rng.normal(0.0, 0.03, n))
    return pd.Series(np.exp(log_y), index=years)


def test_forecast_interval_ordering_and_jensen_inequality() -> None:
    s = _synthetic_positive_series()
    horizon = 5
    naive = forecast_naive_log(s, horizon=horizon)
    drift = forecast_drift_log(s, horizon=horizon)
    holt = forecast_damped_holt_log(s, horizon=horizon)
    arima = forecast_arima_log(s, horizon=horizon)
    ens = forecast_ensemble_holt_arima(holt, arima)

    for fc in (naive, drift, holt, arima, ens):
        assert len(fc.years) == horizon
        assert np.all(fc.lower_95 > 0.0)
        assert np.all(fc.lower_95 <= fc.median)
        assert np.all(fc.median <= fc.upper_95)
        assert np.all(fc.mean_jensen >= fc.median)


def test_rolling_origin_backtest_is_leakage_free() -> None:
    s1 = _synthetic_positive_series()
    s2 = s1.copy()
    # Corrupt future values strictly after origin 2018.
    s2.loc[s2.index > 2018] *= 50.0

    bt1 = run_rolling_origin_backtest(
        s1, series_id="SYN", label="Synthetic", origins=(2018,), horizons=(1, 2), max_eval_year=2020
    )
    bt2 = run_rolling_origin_backtest(
        s2, series_id="SYN", label="Synthetic", origins=(2018,), horizons=(1, 2), max_eval_year=2020
    )

    m1 = bt1.sort_values(["model", "horizon"])["forecast_median"].to_numpy()
    m2 = bt2.sort_values(["model", "horizon"])["forecast_median"].to_numpy()
    assert np.allclose(m1, m2, rtol=0.0, atol=1e-12)
    assert np.all(bt1["ape_scaled_mase"] >= 0.0)
    assert np.all(bt1["winkler_95_log"] >= 0.0)
