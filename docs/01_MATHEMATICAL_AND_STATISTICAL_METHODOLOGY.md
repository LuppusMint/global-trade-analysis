# Mathematical and Statistical Methodology

**Quantitative Macroeconomic Analysis of International Trade, Tariff Liberalization, and Log-Scale Time-Series Forecasting (World Bank WDI, 1990–2025).**

Every symbol, operator, and estimator defined in this document maps directly to implemented functions in `src/core/`, `src/analytics/`, and `src/models/`.

---

## 1. Notation, Panel Indexing, and Dimensional Contracts

Let $i \in \mathcal{I}_{\mathrm{sov}}$ denote a sovereign or territory economy (`is_aggregate == False`) and $t \in \{1990, \dots, 2025\}$ denote a calendar year. World Bank regional and income aggregates ($\mathcal{I}_{\mathrm{agg}}$, e.g., `WLD`, `OED`, `HIC`) are partitioned strictly from $\mathcal{I}_{\mathrm{sov}}$ (`src/data/loader.py`, `src/data/sql_queries.py`).

Every observation in `data/processed/world_bank_trade.parquet` carries a formal dimensional tag $u(c) \in \{\text{usd\_current}, \text{usd\_constant\_2015}, \text{pct\_gdp}, \text{pct\_tariff}\}$ (`src/core/units.py`):

1. **Extensive flow variables** ($u \in \{\text{usd\_current}, \text{usd\_constant\_2015}\}$): additive across disjoint sovereign economies $i \in S \subseteq \mathcal{I}_{\mathrm{sov}}$ in a fixed year $t$:
   $$X_{S,t} = \sum_{i \in S} X_{i,t}.$$
2. **Intensive ratios and rates** ($u \in \{\text{pct\_gdp}, \text{pct\_tariff}\}$): non-additive. The dimensional guard `safe_aggregate` (`src/core/units.py`) raises `UnitMismatchError` if $\lvert\{u_k\}\rvert \neq 1$ and raises `InvalidAggregationError` if summation is requested on any intensive unit. Regional or income-group tariff summaries must use central tendency operators (arithmetic mean or median).

---

## 2. Nominal vs. Real Decomposition and Macroeconomic Identities

In `src/analytics/panel.py` (`build_country_year_panel`), each country-year record is pivoted into unit-consistent columns:

- **Trade balance and total trade** (computed separately in current US$ and constant 2015 US$):
  $$B_{i,t} = X_{i,t} - M_{i,t}, \qquad T_{i,t} = X_{i,t} + M_{i,t}.$$
- **Trade balance share of GDP** (guarded on $Y_{i,t}^{\mathrm{GDP}} > 0$):
  $$b_{i,t} = 100 \times \frac{B_{i,t}}{Y_{i,t}^{\mathrm{GDP}}}.$$
- **Implicit export/import price deflator (base $2015 = 100$)** and **terms-of-trade proxy**:
  $$P_{i,t}^{X} = 100 \times \frac{X_{i,t}^{\mathrm{nom}}}{X_{i,t}^{\mathrm{real}}}, \qquad P_{i,t}^{M} = 100 \times \frac{M_{i,t}^{\mathrm{nom}}}{M_{i,t}^{\mathrm{real}}}, \qquad \mathrm{ToT}_{i,t} = 100 \times \frac{P_{i,t}^{X}}{P_{i,t}^{M}}.$$
- **Consecutive-year log-growth and YoY rate** (enforced strictly when $t - t_{\mathrm{prev}} = 1$ and $X_{i,t}, X_{i,t-1} > 0$):
  $$g_{i,t} = \ln X_{i,t} - \ln X_{i,t-1}, \qquad \mathrm{YoY}_{i,t} = 100 \left(\frac{X_{i,t}}{X_{i,t-1}} - 1\right).$$
- **Tariff wedge metrics** (in percentage points):
  $$\Delta^{\mathrm{pref}}_{i,t} = \tau^{\mathrm{MFN,w}}_{i,t} - \tau^{\mathrm{App,w}}_{i,t}, \qquad \Delta^{\mathrm{comp}}_{i,t} = \tau^{\mathrm{App,s}}_{i,t} - \tau^{\mathrm{App,w}}_{i,t},$$
  where $\Delta^{\mathrm{pref}}_{i,t}$ measures the average preferential tariff margin relative to Most-Favored-Nation rates, and $\Delta^{\mathrm{comp}}_{i,t}$ captures the wedge between unweighted product averages and import-weighted applied tariffs.

---

## 3. Global Export Concentration, Multipolarity, and Cohort Control

Let $s_{i,t} = X_{i,t} / \sum_{j \in \mathcal{C}_t} X_{j,t}$ be the sovereign export share within cohort $\mathcal{C}_t$ (`src/analytics/concentration.py`). Four complementary measures evaluate whether international exports became more multipolar or more concentrated:

1. **Herfindahl-Hirschman Index (HHI) and Effective Number of Exporters:**
   $$\mathrm{HHI}_t = \sum_{i \in \mathcal{C}_t} s_{i,t}^2 \in \left[\frac{1}{N_t}, 1\right], \qquad \mathrm{HHI}^*_t = \frac{\mathrm{HHI}_t - 1/N_t}{1 - 1/N_t} \in [0, 1], \qquad N_{\mathrm{eff},t} = \frac{1}{\mathrm{HHI}_t}.$$
   $N_{\mathrm{eff},t}$ equals the number of equal-sized exporting economies that would generate the observed $\mathrm{HHI}_t$.
2. **Shannon Entropy and Normalized Entropy:**
   $$H_t = -\sum_{i \in \mathcal{C}_t} s_{i,t} \ln s_{i,t}, \qquad \mathrm{Perp}_t = e^{H_t}, \qquad \tilde{H}_t = \frac{H_t}{\ln N_t} \in [0, 1].$$
3. **Gini Coefficient** (exact sorted-rank representation on $X_{(1),t} \le \dots \le X_{(N_t),t}$):
   $$G_t = \frac{2 \sum_{k=1}^{N_t} k\, X_{(k),t}}{N_t \sum_{k=1}^{N_t} X_{(k),t}} - \frac{N_t + 1}{N_t}.$$
4. **Top-$k$ Concentration Ratio:** $\mathrm{CR}_{k,t} = 100 \sum_{j=1}^k s_{(N_t - j + 1),t}$.

**Composition-Bias Control:** Reporting counts vary over time as new states or statistical series enter WDI. Therefore, `compute_annual_concentration` evaluates every metric on both:
- the **full sovereign sample** ($\mathcal{C}_t^{\mathrm{full}}$), and
- a **balanced constant cohort** ($\mathcal{C}^{\mathrm{bal}}_{1995\text{--}2024}$) restricted to economies with strictly positive exports in every year from 1995 through 2024.

Uncertainty is quantified via **non-parametric bootstrap** ($B = 1{,}000$ replicates, fixed seed `42`), including a **paired bootstrap** over $\mathcal{C}^{\mathrm{bal}}$ for the long-run shift $\Delta_{2024 - 1995}$.

---

## 4. Non-Parametric Trends, Multiple Testing, and Structural Breaks

Implemented in `src/analytics/trends_and_breaks.py`:

### 4.1 Theil-Sen Estimator and Hamed-Rao (1998) Modified Mann-Kendall Test

For a positive country series $Y_t$, let $z_t = \ln Y_t$. The Theil-Sen slope and implied compound annual growth rate (CAGR) are:
$$\hat{\beta}_{\mathrm{TS}} = \mathrm{median}_{1 \le i < j \le n} \left(\frac{z_j - z_i}{t_j - t_i}\right), \qquad \widehat{\mathrm{CAGR}} = 100 \left(e^{\hat{\beta}_{\mathrm{TS}}} - 1\right).$$

Classical Mann-Kendall variance $V(S) = \frac{1}{18}\left[n(n-1)(2n+5) - \sum_m t_m(t_m-1)(2t_m+5)\right]$ understates uncertainty under positive serial autocorrelation. Following **Hamed and Rao (1998)**, we compute the sample autocorrelation $\hat{\rho}_k$ of the detrended ranks $R(z_t - \hat{\beta}_{\mathrm{TS}} t)$ for lags $k = 1, \dots, \lfloor n/3 \rfloor$, retain lags satisfying $\lvert\hat{\rho}_k\rvert > z_{0.975}/\sqrt{n}$, and inflate the variance by:
$$V^*(S) = V(S)\left[1 + \frac{2}{n(n-1)(n-2)}\sum_{k \in \mathcal{K}_{\mathrm{sig}}} (n-k)(n-k-1)(n-k-2)\hat{\rho}_k\right].$$

Multiplicity across sovereign economies is controlled via **Benjamini-Hochberg False Discovery Rate (FDR)** adjusted $q$-values at $\alpha = 0.05$.

### 4.2 Structural Breaks and Robust Outliers

On annual global real export log-growth $g_t = \Delta \ln X^{\mathrm{real}}_{\mathrm{WLD},t}$:
- **Known-Date Chow $F$-Tests** (`chow_test_log_growth`): compares pooled vs. regime-split OLS $g_t = \alpha + \beta t + \varepsilon_t$ at historically motivated candidates $\tau \in \{2001, 2009, 2020\}$ (WTO accession/globalization acceleration, Global Financial Crisis, COVID-19 shock).
- **Quandt Likelihood Ratio (Sup-Wald) Test** (`quandt_likelihood_ratio_test`): scans trimmed interior dates $\tau \in [\lceil 0.15 T\rceil, \lfloor 0.85 T\rfloor]$ for $\sup_\tau F(\tau)$ and computes a **Rademacher wild bootstrap** $p$-value ($B = 2{,}000$ replicates) to obtain valid critical values under an unknown break date and potential heteroscedasticity.
- **MAD Outlier Shock Detection** (`detect_robust_shocks`): evaluates Modified $Z$-scores $M_t = 0.67449\,(g_t - \tilde{g}) / \mathrm{MAD}(g)$ with an explicit zero-MAD fallback guard.

---

## 5. Tariff-Openness Panel Econometrics (TWFE with Arellano Clustered SEs)

Implemented in `src/analytics/panel_econometrics.py`:

Beyond pooled and cross-sectional rank correlations (Spearman $\rho$, Kendall $\tau$), we estimate **Two-Way Fixed Effects (TWFE)** panel models over sovereign observations in `1990–2022`:

1. **Baseline Specification:**
   $$\mathrm{TradeOpenness}_{i,t} = \beta_1 \,\tau^{\mathrm{App,w}}_{i,t} + \beta_2 \ln(\mathrm{GDP}^{\mathrm{real}}_{i,t}) + \alpha_i + \gamma_t + \varepsilon_{i,t}.$$
2. **Log-Log Robustness Specification:**
   $$\ln(\mathrm{TotalTrade}^{\mathrm{real}}_{i,t}) = \beta_1 \ln\!\left(1 + \frac{\tau^{\mathrm{App,w}}_{i,t}}{100}\right) + \beta_2 \ln(\mathrm{GDP}^{\mathrm{real}}_{i,t}) + \alpha_i + \gamma_t + \varepsilon_{i,t}.$$

Entity fixed effects $\alpha_i$ and year fixed effects $\gamma_t$ are removed on the unbalanced panel via iterative two-way alternating projections (stopping tolerance $10^{-12}$) after recursive singleton removal. Standard errors use the **Arellano entity-clustered sandwich estimator** with finite-sample degrees-of-freedom adjustment:
$$\widehat{V}_{\mathrm{cluster}} = \frac{G}{G - 1}\frac{N - 1}{N - K_{\mathrm{total}}}\, (\tilde{X}'\tilde{X})^{-1}\left(\sum_{g=1}^G \tilde{X}_g'\hat{e}_g\hat{e}_g'\tilde{X}_g\right)(\tilde{X}'\tilde{X})^{-1},$$
where $K_{\mathrm{total}} = p + (G - 1) + (T - 1) + 1$ and $t$-statistics are evaluated against $t_{G-1}$.

---

## 6. Log-Scale Forecasting, Backtesting, and Forecast Combination

Implemented in `src/models/forecasting.py`:

### 6.1 Log-Space Formulation and Asymmetric Retransformation

For every benchmark series $Y_t > 0$, models are fit on $z_t = \ln Y_t$ to stabilize multiplicative variance and enforce strict positivity of prediction intervals. Given predictive normal parameters $(\hat{\mu}_z, \hat{\sigma}_z)$ at horizon $h$:
$$\hat{Y}_{T+h}^{\mathrm{med}} = e^{\hat{\mu}_z}, \qquad \widehat{\mathbb{E}}[Y_{T+h}] = e^{\hat{\mu}_z + \frac{1}{2}\hat{\sigma}_z^2}, \qquad \mathrm{PI}_{95} = \left[e^{\hat{\mu}_z - z_{0.975}\hat{\sigma}_z},\; e^{\hat{\mu}_z + z_{0.975}\hat{\sigma}_z}\right],$$
where $\widehat{\mathbb{E}}[Y_{T+h}] \ge \hat{Y}_{T+h}^{\mathrm{med}}$ reflects Jensen's inequality.

### 6.2 Model Suite

1. **Naive (`RW(0)`):** $\hat{z}_{T+h} = z_T$, $\hat{\sigma}_{T+h} = \hat{\sigma}_{\Delta z}\sqrt{h}$.
2. **Drift (`RW(drift)`):** $\hat{z}_{T+h} = z_T + h\hat{\mu}$, $\hat{\sigma}_{T+h} = \hat{\sigma}_{\mathrm{drift}}\sqrt{h(1 + h/(T-1))}$.
3. **Damped Holt (`ETS(A,Ad,N)`):** state-space additive damped trend via `statsmodels.tsa.exponential_smoothing.ets.ETSModel` using exact `get_prediction().summary_frame()`.
4. **Log-ARIMA (`ARIMA(p,d,q)`):** AICc-selected grid over $p \in \{0,1,2\}$, $d \in \{1,2\}$, $q \in \{0,1,2\}$ using `res.get_forecast(steps=h)` (never parameter `res.conf_int()`).
5. **Equal-Weight Ensemble (`0.5 DampedHolt + 0.5 LogARIMA`):** predictive moments computed via the law of total variance for a two-component Gaussian mixture:
   $$\hat{\mu}_{\mathrm{ens}} = \frac{\hat{\mu}_1 + \hat{\mu}_2}{2}, \qquad \hat{\sigma}_{\mathrm{ens}}^2 = \frac{\hat{\sigma}_1^2 + \hat{\sigma}_2^2}{2} + \frac{(\hat{\mu}_1 - \hat{\mu}_2)^2}{4}.$$

### 6.3 Rolling-Origin Evaluation and Statistical Comparison

Expanding-window cross-validation runs over origins $t_0 \in \{2014, \dots, 2023\}$ and horizons $h \in \{1, 2, 3\}$ restricted to $t_0 + h \le 2024$, guaranteeing zero future leakage. Accuracy is scored by **MASE** (scaled strictly by the training-window naive 1-step MAE), **sMAPE (%)**, **RMSLE**, **empirical 95% PI coverage**, and the scale-free **log-scale Winkler Interval Score** ($\alpha = 0.05$). Paired $h = 1$ log-squared-error differentials against `Naive` and `Drift` are tested via the **Harvey-Leybourne-Newbold (1997) modified Diebold-Mariano statistic**.
