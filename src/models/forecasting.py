"""Log-scale macroeconomic time-series diagnostics, forecasting, and rolling-origin CV.

All models operate strictly in log-level space ``z_t = ln(Y_t)`` on strictly positive
annual series to stabilize exponential growth variance, guarantee strictly positive
prediction intervals upon exponentiation, and enable direct comparison of median
(``exp(mu_z)``) vs. Jensen-corrected mean (``exp(mu_z + 0.5 * sigma_z^2)``) forecasts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.stattools import adfuller, kpss

Z_975 = float(stats.norm.ppf(0.975))

BENCHMARK_SERIES: list[dict[str, str]] = [
    {
        "series_id": "WLD_EXP_NOM",
        "iso3": "WLD",
        "label": "World (WLD) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "WLD_EXP_REAL",
        "iso3": "WLD",
        "label": "World (WLD) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "WLD_IMP_NOM",
        "iso3": "WLD",
        "label": "World (WLD) - Nominal Imports",
        "indicator_code": "NE.IMP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "WLD_IMP_REAL",
        "iso3": "WLD",
        "label": "World (WLD) - Real Imports (2015 US$)",
        "indicator_code": "NE.IMP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "USA_EXP_NOM",
        "iso3": "USA",
        "label": "United States (USA) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "USA_EXP_REAL",
        "iso3": "USA",
        "label": "United States (USA) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "CHN_EXP_NOM",
        "iso3": "CHN",
        "label": "China (CHN) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "DEU_EXP_NOM",
        "iso3": "DEU",
        "label": "Germany (DEU) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "DEU_EXP_REAL",
        "iso3": "DEU",
        "label": "Germany (DEU) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "JPN_EXP_NOM",
        "iso3": "JPN",
        "label": "Japan (JPN) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "JPN_EXP_REAL",
        "iso3": "JPN",
        "label": "Japan (JPN) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "IND_EXP_NOM",
        "iso3": "IND",
        "label": "India (IND) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "IND_EXP_REAL",
        "iso3": "IND",
        "label": "India (IND) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
    {
        "series_id": "BRA_EXP_NOM",
        "iso3": "BRA",
        "label": "Brazil (BRA) - Nominal Exports",
        "indicator_code": "NE.EXP.GNFS.CD",
        "unit": "usd_current",
    },
    {
        "series_id": "BRA_EXP_REAL",
        "iso3": "BRA",
        "label": "Brazil (BRA) - Real Exports (2015 US$)",
        "indicator_code": "NE.EXP.GNFS.KD",
        "unit": "usd_constant_2015",
    },
]


@dataclass(frozen=True)
class ForecastResult:
    """Structured log-scale and level-scale forecast output."""

    years: np.ndarray
    median: np.ndarray
    mean_jensen: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    log_mean: np.ndarray
    log_se: np.ndarray
    model_name: str
    model_spec: str


def _validate_positive_series(y_train: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    if y_train.empty:
        raise ValueError("Training series is empty.")
    s = y_train.dropna().sort_index()
    years = s.index.to_numpy(dtype=int)
    vals = s.to_numpy(dtype=np.float64)
    if np.any(vals <= 0.0) or not np.all(np.isfinite(vals)):
        raise ValueError("Log-scale forecasting requires strictly positive finite values.")
    if len(vals) < 6:
        raise ValueError(f"Training series too short ({len(vals)} observations; minimum 6).")
    return years, vals


def _from_log_moments(
    future_years: np.ndarray,
    log_mean: np.ndarray,
    log_se: np.ndarray,
    model_name: str,
    model_spec: str,
) -> ForecastResult:
    se_safe = np.maximum(np.asarray(log_se, dtype=np.float64), 1e-8)
    mu = np.asarray(log_mean, dtype=np.float64)
    median = np.exp(mu)
    mean_jensen = np.exp(mu + 0.5 * se_safe**2)
    lower_95 = np.exp(mu - Z_975 * se_safe)
    upper_95 = np.exp(mu + Z_975 * se_safe)
    return ForecastResult(
        years=future_years.astype(int),
        median=median,
        mean_jensen=mean_jensen,
        lower_95=lower_95,
        upper_95=upper_95,
        log_mean=mu,
        log_se=se_safe,
        model_name=model_name,
        model_spec=model_spec,
    )


def forecast_naive_log(y_train: pd.Series, horizon: int = 5) -> ForecastResult:
    """Random walk without drift in log space: z_{T+h} = z_T."""
    years, vals = _validate_positive_series(y_train)
    z = np.log(vals)
    diffs = np.diff(z)
    sigma = float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 0 else 0.05
    h = np.arange(1, horizon + 1, dtype=np.float64)
    future_years = years[-1] + np.arange(1, horizon + 1, dtype=int)
    log_mean = np.full(horizon, float(z[-1]), dtype=np.float64)
    log_se = sigma * np.sqrt(h)
    return _from_log_moments(future_years, log_mean, log_se, "Naive", "RW(0) on ln(Y)")


def forecast_drift_log(y_train: pd.Series, horizon: int = 5) -> ForecastResult:
    """Random walk with drift in log space (equivalent to historical CAGR baseline)."""
    years, vals = _validate_positive_series(y_train)
    z = np.log(vals)
    t_len = len(z)
    mu = float((z[-1] - z[0]) / max(1, t_len - 1))
    diffs = np.diff(z) - mu
    dof = max(1, len(diffs) - 1)
    sigma = float(np.sqrt(np.sum(diffs**2) / dof))
    h = np.arange(1, horizon + 1, dtype=np.float64)
    future_years = years[-1] + np.arange(1, horizon + 1, dtype=int)
    log_mean = float(z[-1]) + h * mu
    log_se = sigma * np.sqrt(h * (1.0 + h / max(1, t_len - 1)))
    return _from_log_moments(
        future_years, log_mean, log_se, "Drift", f"RW(drift={mu:.4f}) on ln(Y)"
    )


def forecast_damped_holt_log(y_train: pd.Series, horizon: int = 5) -> ForecastResult:
    """ETS(A,Ad,N) damped-trend state-space model in log space."""
    years, vals = _validate_positive_series(y_train)
    z = np.log(vals)
    future_years = years[-1] + np.arange(1, horizon + 1, dtype=int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        try:
            ets = ETSModel(z, error="add", trend="add", damped_trend=True)
            res = ets.fit(disp=False)
            pred = res.get_prediction(start=len(z), end=len(z) + horizon - 1)
            frame = pred.summary_frame(alpha=0.05)
            log_mean = frame["mean"].to_numpy(dtype=np.float64)
            log_se = frame["mean_se"].to_numpy(dtype=np.float64)
            if np.all(np.isfinite(log_mean)) and np.all(np.isfinite(log_se)):
                phi = float(res.params.get("damping_trend", np.nan))
                spec = f"ETS(A,Ad,N) phi={phi:.3f}" if np.isfinite(phi) else "ETS(A,Ad,N)"
                return _from_log_moments(future_years, log_mean, log_se, "DampedHolt", spec)
        except Exception:
            pass

        # Fallback: Holt damped fit with empirical innovation std scaled by sqrt(h).
        holt_fit = Holt(z, damped_trend=True, initialization_method="estimated").fit(
            optimized=True
        )
        log_mean = np.asarray(holt_fit.forecast(horizon), dtype=np.float64)
        resid = z - np.asarray(holt_fit.fittedvalues, dtype=np.float64)
        sigma = float(np.std(resid[1:], ddof=2)) if len(resid) > 3 else 0.05
        log_se = sigma * np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
        return _from_log_moments(
            future_years, log_mean, log_se, "DampedHolt", "Holt(damped, fallback)"
        )


def forecast_arima_log(
    y_train: pd.Series,
    horizon: int = 5,
    *,
    p_range: tuple[int, ...] = (0, 1, 2),
    d_range: tuple[int, ...] = (1, 2),
    q_range: tuple[int, ...] = (0, 1, 2),
) -> ForecastResult:
    """AICc-selected ARIMA(p,d,q) in log space using ``get_forecast`` prediction intervals."""
    years, vals = _validate_positive_series(y_train)
    z = np.log(vals)
    future_years = years[-1] + np.arange(1, horizon + 1, dtype=int)

    best_aicc = np.inf
    best_res = None
    best_order = (0, 1, 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        for d in d_range:
            for p in p_range:
                for q in q_range:
                    if len(z) <= p + d + q + 4:
                        continue
                    try:
                        trend = "t" if d == 1 else "n"
                        model = ARIMA(
                            z,
                            order=(p, d, q),
                            trend=trend,
                            enforce_stationarity=True,
                            enforce_invertibility=True,
                        )
                        res = model.fit()
                        converged = bool(res.mle_retvals.get("converged", True))
                        aicc = float(res.aicc)
                        if converged and np.isfinite(aicc) and aicc < best_aicc:
                            best_aicc = aicc
                            best_res = res
                            best_order = (p, d, q)
                    except Exception:
                        continue

        if best_res is None:
            best_order = (0, 1, 0)
            best_res = ARIMA(z, order=best_order, trend="t").fit()

        fc = best_res.get_forecast(steps=horizon)
        frame = fc.summary_frame(alpha=0.05)
        log_mean = frame["mean"].to_numpy(dtype=np.float64)
        log_se = frame["mean_se"].to_numpy(dtype=np.float64)

    return _from_log_moments(
        future_years,
        log_mean,
        log_se,
        "LogARIMA",
        f"ARIMA{best_order} on ln(Y)",
    )


def forecast_ensemble_holt_arima(
    holt_res: ForecastResult, arima_res: ForecastResult
) -> ForecastResult:
    """Equal-weight log-space mixture of DampedHolt and LogARIMA using law of total variance."""
    if not np.array_equal(holt_res.years, arima_res.years):
        raise ValueError("Ensemble components must share identical forecast years.")
    mu_ens = 0.5 * (holt_res.log_mean + arima_res.log_mean)
    var_within = 0.5 * (holt_res.log_se**2 + arima_res.log_se**2)
    var_between = 0.25 * (holt_res.log_mean - arima_res.log_mean) ** 2
    se_ens = np.sqrt(var_within + var_between)
    return _from_log_moments(
        holt_res.years,
        mu_ens,
        se_ens,
        "Ensemble",
        f"0.5*{holt_res.model_spec} + 0.5*{arima_res.model_spec}",
    )


def diagnose_time_series(series: pd.Series, series_id: str, label: str) -> dict:
    """Run ADF, KPSS, and ARIMA(1,1,0) residual Ljung-Box and Jarque-Bera diagnostics."""
    _, vals = _validate_positive_series(series)
    z = np.log(vals)
    dz = np.diff(z)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        adf_lvl = adfuller(z, regression="ct", autolag="AIC")
        adf_diff = adfuller(dz, regression="c", autolag="AIC")
        kpss_lvl = kpss(z, regression="ct", nlags="auto")
        kpss_diff = kpss(dz, regression="c", nlags="auto")

        # Fit AICc-selected LogARIMA to inspect residual autocorrelation and normality.
        arima_fc = ARIMA(z, order=(1, 1, 0), trend="t").fit()
        resid = np.asarray(arima_fc.resid[1:], dtype=np.float64)
        lb = acorr_ljungbox(resid, lags=[1, 3, 5], return_df=True)
        jb_stat, jb_p = stats.jarque_bera(resid)

    return {
        "series_id": series_id,
        "label": label,
        "n_years": int(len(z)),
        "adf_log_level_stat": float(adf_lvl[0]),
        "adf_log_level_p": float(adf_lvl[1]),
        "kpss_log_level_stat": float(kpss_lvl[0]),
        "kpss_log_level_p": float(kpss_lvl[1]),
        "adf_log_diff_stat": float(adf_diff[0]),
        "adf_log_diff_p": float(adf_diff[1]),
        "kpss_log_diff_stat": float(kpss_diff[0]),
        "kpss_log_diff_p": float(kpss_diff[1]),
        "ljung_box_lag1_p": float(lb.loc[1, "lb_pvalue"]),
        "ljung_box_lag3_p": float(lb.loc[3, "lb_pvalue"]),
        "ljung_box_lag5_p": float(lb.loc[5, "lb_pvalue"]),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
    }


def _winkler_interval_score(
    y_true: float, lower: float, upper: float, alpha: float = 0.05
) -> float:
    width = upper - lower
    if y_true < lower:
        return float(width + (2.0 / alpha) * (lower - y_true))
    if y_true > upper:
        return float(width + (2.0 / alpha) * (y_true - upper))
    return float(width)


def run_rolling_origin_backtest(
    series: pd.Series,
    *,
    series_id: str,
    label: str,
    origins: tuple[int, ...] = tuple(range(2014, 2024)),
    horizons: tuple[int, ...] = (1, 2, 3),
    max_eval_year: int = 2024,
) -> pd.DataFrame:
    """Expanding-window rolling-origin cross-validation strictly free of future leakage."""
    s = series.dropna().sort_index()
    max_h = max(horizons)
    rows: list[dict] = []

    for origin in origins:
        y_train = s[s.index <= origin]
        if len(y_train) < 12:
            continue

        # Naive in-sample 1-step scale denominator for MASE computed strictly on y_train.
        train_vals = y_train.to_numpy(dtype=np.float64)
        mase_denom = float(np.mean(np.abs(np.diff(train_vals))))
        mase_denom = max(mase_denom, 1e-12)

        fc_naive = forecast_naive_log(y_train, horizon=max_h)
        fc_drift = forecast_drift_log(y_train, horizon=max_h)
        fc_holt = forecast_damped_holt_log(y_train, horizon=max_h)
        fc_arima = forecast_arima_log(y_train, horizon=max_h)
        fc_ens = forecast_ensemble_holt_arima(fc_holt, fc_arima)

        for fc in (fc_naive, fc_drift, fc_holt, fc_arima, fc_ens):
            for h in horizons:
                target_year = int(origin + h)
                if target_year > max_eval_year or target_year not in s.index:
                    continue
                idx = h - 1
                actual = float(s.loc[target_year])
                pred = float(fc.median[idx])
                lo = float(fc.lower_95[idx])
                hi = float(fc.upper_95[idx])
                log_act = float(np.log(actual))
                log_pred = float(fc.log_mean[idx])
                log_lo = float(fc.log_mean[idx] - Z_975 * fc.log_se[idx])
                log_hi = float(fc.log_mean[idx] + Z_975 * fc.log_se[idx])

                abs_err = abs(actual - pred)
                smape = 200.0 * abs_err / max(abs(actual) + abs(pred), 1e-12)
                rows.append(
                    {
                        "series_id": series_id,
                        "label": label,
                        "origin_year": int(origin),
                        "target_year": target_year,
                        "horizon": int(h),
                        "model": fc.model_name,
                        "model_spec": fc.model_spec,
                        "actual": actual,
                        "forecast_median": pred,
                        "forecast_mean_jensen": float(fc.mean_jensen[idx]),
                        "lower_95": lo,
                        "upper_95": hi,
                        "abs_error": abs_err,
                        "sq_error": (actual - pred) ** 2,
                        "smape_pct": smape,
                        "ape_scaled_mase": abs_err / mase_denom,
                        "log_sq_error": (log_act - log_pred) ** 2,
                        "log_abs_error": abs(log_act - log_pred),
                        "covered_95": int(lo <= actual <= hi),
                        "winkler_95_log": _winkler_interval_score(log_act, log_lo, log_hi, 0.05),
                    }
                )

    return pd.DataFrame(rows)


def diebold_mariano_hln(
    loss_model: np.ndarray | pd.Series,
    loss_benchmark: np.ndarray | pd.Series,
    *,
    h: int = 1,
) -> dict[str, float]:
    """Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) finite-sample adjustment.

    Loss differential ``d_t = L(model)_t - L(benchmark)_t``. Negative ``dm_stat``
    indicates ``model`` has lower loss than ``benchmark``.
    """
    d = np.asarray(loss_model, dtype=np.float64) - np.asarray(loss_benchmark, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return {"n_pairs": float(n), "mean_loss_diff": np.nan, "dm_hln_stat": np.nan, "p_value": np.nan}

    d_mean = float(np.mean(d))
    d_c = d - d_mean
    gamma0 = float(np.mean(d_c**2))
    lrv = gamma0
    for lag in range(1, min(h, n)):
        cov_k = float(np.mean(d_c[lag:] * d_c[:-lag]))
        lrv += 2.0 * cov_k
    var_mean = lrv / n
    if var_mean <= 1e-18:
        return {"n_pairs": float(n), "mean_loss_diff": d_mean, "dm_hln_stat": 0.0, "p_value": 1.0}

    dm_raw = d_mean / np.sqrt(var_mean)
    hln_factor = np.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n)
    dm_hln = float(dm_raw * hln_factor)
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=n - 1))
    return {
        "n_pairs": float(n),
        "mean_loss_diff": d_mean,
        "dm_hln_stat": dm_hln,
        "p_value": p_val,
    }


def prepare_benchmark_series(
    raw_df: pd.DataFrame,
    *,
    max_complete_year: int = 2024,
) -> dict[str, dict]:
    """Extract clean complete (1990..max_complete_year) and optional 2025 provisional values."""
    prepared: dict[str, dict] = {}
    for spec in BENCHMARK_SERIES:
        sub = raw_df[
            (raw_df["iso3"] == spec["iso3"])
            & (raw_df["indicator_code"] == spec["indicator_code"])
        ].sort_values("year")
        train_sub = sub[(sub["year"] >= 1990) & (sub["year"] <= max_complete_year)]
        s = pd.Series(
            train_sub["value"].to_numpy(dtype=np.float64),
            index=train_sub["year"].to_numpy(dtype=int),
            name=spec["series_id"],
        )
        prov_2025_rows = sub[sub["year"] == 2025]
        prov_2025 = (
            float(prov_2025_rows["value"].iloc[0]) if not prov_2025_rows.empty else None
        )
        prepared[spec["series_id"]] = {
            **spec,
            "series": s,
            "provisional_2025": prov_2025,
        }
    return prepared


def run_forecasting_suite(
    raw_df: pd.DataFrame,
    *,
    max_complete_year: int = 2024,
    horizon: int = 5,
) -> dict:
    """Run diagnostics, rolling-origin CV, HLN DM tests, and 2025-2029 production forecasts."""
    catalog = prepare_benchmark_series(raw_df, max_complete_year=max_complete_year)

    diag_rows: list[dict] = []
    backtest_frames: list[pd.DataFrame] = []
    prod_rows: list[dict] = []

    for series_id, info in catalog.items():
        s = info["series"]
        diag_rows.append(diagnose_time_series(s, series_id, info["label"]))

        bt = run_rolling_origin_backtest(
            s,
            series_id=series_id,
            label=info["label"],
            origins=tuple(range(2014, max_complete_year)),
            horizons=(1, 2, 3),
            max_eval_year=max_complete_year,
        )
        backtest_frames.append(bt)

        # Production fit strictly on <= max_complete_year (1990-2024).
        fc_naive = forecast_naive_log(s, horizon=horizon)
        fc_drift = forecast_drift_log(s, horizon=horizon)
        fc_holt = forecast_damped_holt_log(s, horizon=horizon)
        fc_arima = forecast_arima_log(s, horizon=horizon)
        fc_ens = forecast_ensemble_holt_arima(fc_holt, fc_arima)

        prov_2025 = info["provisional_2025"]
        for fc in (fc_naive, fc_drift, fc_holt, fc_arima, fc_ens):
            for idx, yr in enumerate(fc.years):
                actual_2025 = prov_2025 if int(yr) == 2025 else None
                pct_err_2025 = (
                    float(100.0 * (fc.median[idx] - actual_2025) / actual_2025)
                    if actual_2025 is not None and actual_2025 > 0.0
                    else None
                )
                prod_rows.append(
                    {
                        "series_id": series_id,
                        "iso3": info["iso3"],
                        "label": info["label"],
                        "unit": info["unit"],
                        "model": fc.model_name,
                        "model_spec": fc.model_spec,
                        "year": int(yr),
                        "forecast_median": float(fc.median[idx]),
                        "forecast_mean_jensen": float(fc.mean_jensen[idx]),
                        "lower_95": float(fc.lower_95[idx]),
                        "upper_95": float(fc.upper_95[idx]),
                        "provisional_2025_actual": actual_2025,
                        "pct_diff_vs_prov_2025": pct_err_2025,
                    }
                )

    backtest_df = pd.concat(backtest_frames, ignore_index=True)
    diagnostics_df = pd.DataFrame(diag_rows)
    production_df = pd.DataFrame(prod_rows)

    summary_df = (
        backtest_df.groupby(["horizon", "model"], as_index=False)
        .agg(
            n_forecasts=("actual", "count"),
            mae_usd=("abs_error", "mean"),
            rmse_usd=("sq_error", lambda x: float(np.sqrt(np.mean(x)))),
            smape_pct=("smape_pct", "mean"),
            mase=("ape_scaled_mase", "mean"),
            rmsle=("log_sq_error", lambda x: float(np.sqrt(np.mean(x)))),
            coverage_95_pct=("covered_95", lambda x: float(100.0 * np.mean(x))),
            winkler_95_log=("winkler_95_log", "mean"),
        )
        .sort_values(["horizon", "mase"])
        .reset_index(drop=True)
    )

    overall_summary = (
        backtest_df.groupby("model", as_index=False)
        .agg(
            n_forecasts=("actual", "count"),
            mase=("ape_scaled_mase", "mean"),
            smape_pct=("smape_pct", "mean"),
            rmsle=("log_sq_error", lambda x: float(np.sqrt(np.mean(x)))),
            coverage_95_pct=("covered_95", lambda x: float(100.0 * np.mean(x))),
            winkler_95_log=("winkler_95_log", "mean"),
        )
        .assign(horizon="all_1_to_3")
        .sort_values("mase")
    )

    # Pooled HLN Diebold-Mariano tests on h=1 log squared error against Drift and Naive.
    h1 = backtest_df[backtest_df["horizon"] == 1].copy()
    piv_h1 = h1.pivot(index=["series_id", "origin_year"], columns="model", values="log_sq_error")
    dm_rows: list[dict] = []
    for cand in ("DampedHolt", "LogARIMA", "Ensemble"):
        for bench in ("Naive", "Drift"):
            if cand in piv_h1.columns and bench in piv_h1.columns:
                valid = piv_h1[[cand, bench]].dropna()
                dm_res = diebold_mariano_hln(valid[cand], valid[bench], h=1)
                dm_rows.append(
                    {
                        "scope": "Pooled h=1 across 15 benchmark series",
                        "candidate_model": cand,
                        "benchmark_model": bench,
                        "loss_metric": "log_squared_error",
                        **dm_res,
                    }
                )
    dm_df = pd.DataFrame(dm_rows)

    return {
        "catalog": catalog,
        "diagnostics": diagnostics_df,
        "backtest": backtest_df,
        "summary_by_horizon": summary_df,
        "summary_overall": overall_summary,
        "diebold_mariano": dm_df,
        "production": production_df,
    }


__all__ = [
    "BENCHMARK_SERIES",
    "ForecastResult",
    "diagnose_time_series",
    "diebold_mariano_hln",
    "forecast_arima_log",
    "forecast_damped_holt_log",
    "forecast_drift_log",
    "forecast_ensemble_holt_arima",
    "forecast_naive_log",
    "prepare_benchmark_series",
    "run_forecasting_suite",
    "run_rolling_origin_backtest",
]
