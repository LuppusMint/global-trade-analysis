"""Publication-grade 300-DPI Matplotlib figures with cohesive editorial styling."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

PALETTE = {
    "navy": "#0F4C81",
    "brick": "#9F2D20",
    "forest": "#1E6B52",
    "slate": "#475569",
    "amber": "#B45309",
    "ink": "#111827",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "paper": "#FFFFFF",
}


def _apply_editorial_style(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["paper"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="-", linewidth=0.7, alpha=0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=9)


def plot_global_nominal_vs_real(
    global_df: pd.DataFrame, output_path: Path
) -> Path:
    """Figure 1: Global exports (Nominal vs. Constant 2015 US$) and implicit deflator."""
    complete = global_df[global_df["year"] <= 2024].sort_values("year")
    prov = global_df[global_df["year"] == 2025]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor(PALETTE["paper"])

    ax1.plot(
        complete["year"],
        complete["wld_exports_usd"] / 1e12,
        color=PALETTE["navy"],
        linewidth=2.2,
        label="Nominal Exports (current US$)",
    )
    ax1.plot(
        complete["year"],
        complete["wld_exports_real_usd"] / 1e12,
        color=PALETTE["forest"],
        linewidth=2.2,
        linestyle="--",
        label="Real Exports (constant 2015 US$)",
    )
    if not prov.empty:
        ax1.scatter(
            prov["year"],
            prov["wld_exports_usd"] / 1e12,
            color=PALETTE["brick"],
            zorder=5,
            s=42,
            label="2025 Provisional (WLD)",
        )
    for yr_shock, lbl in [(2009, "GFC"), (2020, "COVID-19")]:
        ax1.axvline(yr_shock, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
        ax1.text(
            yr_shock + 0.3,
            ax1.get_ylim()[0] + 2.0,
            lbl,
            fontsize=8,
            color=PALETTE["muted"],
        )

    _apply_editorial_style(ax1)
    ax1.set_title("A. Global Goods & Services Exports (WLD, 1990-2025)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax1.set_ylabel("Trillions of US$", fontsize=9.5, color=PALETTE["slate"])
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax2.plot(
        complete["year"],
        complete["wld_export_deflator_2015_100"],
        color=PALETTE["brick"],
        linewidth=2.2,
        label="Implicit Export Price Deflator (2015 = 100)",
    )
    ax2.axhline(100.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0)
    _apply_editorial_style(ax2)
    ax2.set_title("B. Implicit World Export Price Deflator (2015 = 100)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax2.set_ylabel("Index (2015 = 100)", fontsize=9.5, color=PALETTE["slate"])
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Global Trade Expansion: Nominal Value vs. Real Volume Decomposition",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_concentration_multipolarity(
    conc_df: pd.DataFrame, output_path: Path
) -> Path:
    """Figure 2: Full vs. balanced cohort HHI, Effective N, and Gini (1990-2024)."""
    full = conc_df[conc_df["panel"] == "full_sovereign"].sort_values("year")
    bal = conc_df[conc_df["panel"] == "balanced_cohort"].sort_values("year")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor(PALETTE["paper"])

    ax1.plot(full["year"], full["effective_n"], color=PALETTE["navy"], linewidth=2.2, label="Full Sovereign Panel")
    ax1.plot(bal["year"], bal["effective_n"], color=PALETTE["forest"], linewidth=2.0, linestyle="--", label="Balanced Cohort (1995-2024)")
    _apply_editorial_style(ax1)
    ax1.set_title("A. Effective Number of Equal Exporters (1 / HHI)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax1.set_ylabel("Effective Economies (N_eff)", fontsize=9.5, color=PALETTE["slate"])
    ax1.legend(frameon=False, fontsize=8.5, loc="best")

    ax2.plot(full["year"], full["gini"], color=PALETTE["brick"], linewidth=2.2, label="Gini (Full Sovereign)")
    ax2.plot(bal["year"], bal["gini"], color=PALETTE["amber"], linewidth=2.0, linestyle="--", label="Gini (Balanced Cohort)")
    _apply_editorial_style(ax2)
    ax2.set_title("B. Sovereign Export Inequality (Gini Coefficient)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax2.set_ylabel("Gini Coefficient [0, 1]", fontsize=9.5, color=PALETTE["slate"])
    ax2.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle(
        "Multipolarity and Concentration in Sovereign Exports (1990-2024)",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_tariff_architecture(
    panel_df: pd.DataFrame, output_path: Path
) -> Path:
    """Figure 3: Global Applied vs. MFN mean tariffs (1990-2022) and 2022 openness scatter."""
    tar = panel_df[
        panel_df["is_aggregate"].eq(False)
        & (panel_df["year"] >= 1990)
        & (panel_df["year"] <= 2022)
    ]
    yearly = (
        tar.groupby("year", as_index=False)
        .agg(
            applied_mean=("tariff_applied_weighted_pct", "mean"),
            applied_median=("tariff_applied_weighted_pct", "median"),
            mfn_mean=("tariff_mfn_weighted_pct", "mean"),
        )
        .sort_values("year")
    )

    cs22 = tar[
        (tar["year"] == 2022)
        & tar["tariff_applied_weighted_pct"].notna()
        & tar["trade_pct_gdp"].notna()
    ].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor(PALETTE["paper"])

    ax1.plot(yearly["year"], yearly["mfn_mean"], color=PALETTE["brick"], linewidth=2.0, label="MFN Weighted Mean (%)")
    ax1.plot(yearly["year"], yearly["applied_mean"], color=PALETTE["navy"], linewidth=2.2, label="Applied Weighted Mean (%)")
    ax1.plot(yearly["year"], yearly["applied_median"], color=PALETTE["forest"], linewidth=1.8, linestyle="--", label="Applied Weighted Median (%)")
    ax1.fill_between(
        yearly["year"],
        yearly["applied_mean"],
        yearly["mfn_mean"],
        color=PALETTE["navy"],
        alpha=0.10,
        label="Preferential Margin",
    )
    _apply_editorial_style(ax1)
    ax1.set_title("A. Sovereign Mean & Median Tariff Rates (1990-2022)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Year (WDI tariff reporting ends 2022)", fontsize=9.5, color=PALETTE["slate"])
    ax1.set_ylabel("Tariff Rate (%)", fontsize=9.5, color=PALETTE["slate"])
    ax1.legend(frameon=False, fontsize=8.3, loc="upper right")

    if not cs22.empty:
        ax2.scatter(
            cs22["tariff_applied_weighted_pct"],
            cs22["trade_pct_gdp"],
            color=PALETTE["navy"],
            alpha=0.72,
            s=36,
            edgecolors="white",
            linewidth=0.5,
        )
    _apply_editorial_style(ax2)
    ax2.set_title("B. Applied Tariff vs. Trade Openness (2022 Cross-Section)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Applied Weighted Mean Tariff (%)", fontsize=9.5, color=PALETTE["slate"])
    ax2.set_ylabel("Trade (% of GDP)", fontsize=9.5, color=PALETTE["slate"])

    fig.suptitle(
        "Tariff Liberalization, Preferential Margins, and Trade Openness",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_structural_breaks(
    wld_growth_df: pd.DataFrame, qlr_result: dict, shocks: list[dict], output_path: Path
) -> Path:
    """Figure 4: World real export log-growth and QLR Sup-Wald break-date F-profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor(PALETTE["paper"])

    yrs = wld_growth_df["year"].to_numpy()
    growth_pct = 100.0 * wld_growth_df["log_growth"].to_numpy()
    colors = [PALETTE["brick"] if v < 0 else PALETTE["navy"] for v in growth_pct]
    ax1.bar(yrs, growth_pct, color=colors, width=0.75, alpha=0.88)
    ax1.axhline(0.0, color=PALETTE["ink"], linewidth=0.8)
    for sh in shocks[:3]:
        ax1.annotate(
            f"{sh['year']} (M={sh['modified_z']:.1f})",
            xy=(sh["year"], 100.0 * sh["log_growth"]),
            xytext=(sh["year"] - 2.2, 100.0 * sh["log_growth"] - 2.0),
            fontsize=8,
            color=PALETTE["brick"],
            fontweight="bold",
        )
    _apply_editorial_style(ax1)
    ax1.set_title("A. Annual Log-Growth of World Real Exports (%)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax1.set_ylabel("100 * d ln(Real Exports)", fontsize=9.5, color=PALETTE["slate"])

    prof = pd.DataFrame(qlr_result["f_profile"])
    if not prof.empty:
        ax2.plot(prof["year"], prof["f_stat"], color=PALETTE["navy"], linewidth=2.2, label="Chow F(tau)")
        est_yr = qlr_result["estimated_break_year"]
        sup_f = qlr_result["sup_f"]
        ax2.axvline(est_yr, color=PALETTE["brick"], linestyle="--", linewidth=1.4, label=f"Sup-F={sup_f:.2f} at {est_yr} (p={qlr_result['bootstrap_p_value']:.3f})")
    _apply_editorial_style(ax2)
    ax2.set_title("B. Quandt Likelihood Ratio (Sup-Wald) Break Profile", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Candidate Break Year (tau)", fontsize=9.5, color=PALETTE["slate"])
    ax2.set_ylabel("Chow F-Statistic", fontsize=9.5, color=PALETTE["slate"])
    ax2.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle(
        "Global Trade Growth Volatility, MAD Shocks, and Structural Break Testing",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_forecast_and_backtest(
    suite: dict, output_path: Path
) -> Path:
    """Figure 5: Rolling-origin MASE comparison and World Real Exports 2025-2029 outlook."""
    overall = suite["summary_overall"].sort_values("mase")
    wld_series = suite["catalog"]["WLD_EXP_REAL"]["series"]
    prod = suite["production"]
    wld_ens = prod[(prod["series_id"] == "WLD_EXP_REAL") & (prod["model"] == "Ensemble")].sort_values("year")
    wld_drift = prod[(prod["series_id"] == "WLD_EXP_REAL") & (prod["model"] == "Drift")].sort_values("year")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor(PALETTE["paper"])

    bar_colors = [
        PALETTE["forest"] if m == overall.iloc[0]["model"] else PALETTE["navy"]
        for m in overall["model"]
    ]
    ax1.barh(overall["model"], overall["mase"], color=bar_colors, height=0.58)
    ax1.axvline(1.0, color=PALETTE["brick"], linestyle=":", linewidth=1.2, label="In-sample Naive Scale = 1.0")
    for idx, row in enumerate(overall.itertuples()):
        ax1.text(row.mase + 0.03, idx, f"{row.mase:.3f} (cov {row.coverage_95_pct:.1f}%)", va="center", fontsize=8.2, color=PALETTE["ink"])
    ax1.invert_yaxis()
    _apply_editorial_style(ax1)
    ax1.set_xlim(0, max(overall["mase"]) * 1.42)
    ax1.set_title("A. Rolling-Origin Backtest Mean MASE (h = 1..3)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Mean Absolute Scaled Error (lower is better)", fontsize=9.5, color=PALETTE["slate"])
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")

    hist = wld_series[wld_series.index >= 2005]
    ax2.plot(hist.index, hist.values / 1e12, color=PALETTE["ink"], linewidth=2.2, label="Observed (1990-2024)")
    ax2.plot(wld_ens["year"], wld_ens["forecast_median"] / 1e12, color=PALETTE["navy"], linewidth=2.2, linestyle="-", marker="o", markersize=4, label="Ensemble Median (2025-2029)")
    ax2.fill_between(
        wld_ens["year"],
        wld_ens["lower_95"] / 1e12,
        wld_ens["upper_95"] / 1e12,
        color=PALETTE["navy"],
        alpha=0.16,
        label="Asymmetric 95% Prediction Interval",
    )
    ax2.plot(wld_drift["year"], wld_drift["forecast_median"] / 1e12, color=PALETTE["amber"], linewidth=1.6, linestyle="--", label="Drift Baseline")
    _apply_editorial_style(ax2)
    ax2.set_title("B. World Real Exports Forecast (Constant 2015 US$)", loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Year", fontsize=9.5, color=PALETTE["slate"])
    ax2.set_ylabel("Trillions of Constant 2015 US$", fontsize=9.5, color=PALETTE["slate"])
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Out-of-Sample Forecasting Accuracy and 5-Year Macroeconomic Outlook",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_figures(
    *,
    global_df: pd.DataFrame,
    conc_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    wld_growth_df: pd.DataFrame,
    qlr_result: dict,
    shocks: list[dict],
    forecast_suite: dict,
    figures_dir: Path,
) -> list[Path]:
    """Generate all five editorial figures and return their paths."""
    paths = [
        plot_global_nominal_vs_real(
            global_df, figures_dir / "01_global_trade_nominal_vs_real.png"
        ),
        plot_concentration_multipolarity(
            conc_df, figures_dir / "02_concentration_multipolarity.png"
        ),
        plot_tariff_architecture(
            panel_df, figures_dir / "03_tariff_architecture_and_openness.png"
        ),
        plot_structural_breaks(
            wld_growth_df,
            qlr_result,
            shocks,
            figures_dir / "04_structural_breaks_log_growth.png",
        ),
        plot_forecast_and_backtest(
            forecast_suite, figures_dir / "05_forecast_backtest_and_outlook.png"
        ),
    ]
    return paths


__all__ = ["generate_all_figures"]
