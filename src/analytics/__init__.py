"""Mathematical, statistical, and econometric trade analytics modules."""

from src.analytics.concentration import (
    compute_annual_concentration,
    compute_gini,
    compute_hhi,
    compute_shannon_entropy,
    compute_top_k_share,
)
from src.analytics.panel import build_country_year_panel
from src.analytics.panel_econometrics import (
    compute_tariff_openness_correlations,
    estimate_twfe_clustered,
    run_tariff_openness_econometrics,
)
from src.analytics.trends_and_breaks import (
    analyze_group_trends,
    benjamini_hochberg_fdr,
    chow_test_log_growth,
    detect_robust_shocks,
    quandt_likelihood_ratio_test,
    theil_sen_hamed_rao,
)

__all__ = [
    "analyze_group_trends",
    "benjamini_hochberg_fdr",
    "build_country_year_panel",
    "chow_test_log_growth",
    "compute_annual_concentration",
    "compute_gini",
    "compute_hhi",
    "compute_shannon_entropy",
    "compute_tariff_openness_correlations",
    "compute_top_k_share",
    "detect_robust_shocks",
    "estimate_twfe_clustered",
    "quandt_likelihood_ratio_test",
    "run_tariff_openness_econometrics",
    "theil_sen_hamed_rao",
]
