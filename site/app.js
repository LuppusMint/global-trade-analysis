"use strict";

const PALETTE = {
  navy: "#0F4C81",
  brick: "#9F2D20",
  forest: "#1E6B52",
  slate: "#4B5563",
  amber: "#B45309",
  ink: "#111827",
  grid: "#E5E7EB",
  paper: "#FFFFFF",
};

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
};

const state = {
  data: {},
  renderedTabs: new Set(),
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function fmtTrillions(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `$${(val / 1e12).toFixed(2)}T`;
}

function fmtBillions(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const sign = val < 0 ? "-" : "";
  return `${sign}$${(Math.abs(val) / 1e9).toFixed(1)}B`;
}

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

function fmtPval(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  if (val < 0.0001) return "< 1e-4";
  return val.toFixed(4);
}

function baseLayout(title, yTitle, xTitle = "Year") {
  return {
    title: { text: title, font: { family: "IBM Plex Serif, Georgia, serif", size: 14, color: PALETTE.ink }, x: 0 },
    paper_bgcolor: PALETTE.paper,
    plot_bgcolor: PALETTE.paper,
    font: { family: "IBM Plex Sans, sans-serif", size: 12, color: PALETTE.ink },
    margin: { t: 42, r: 22, b: 46, l: 62 },
    xaxis: { title: xTitle, gridcolor: "#F3F4F6", linecolor: "#CBD5E1", zeroline: false },
    yaxis: { title: yTitle, gridcolor: PALETTE.grid, linecolor: "#CBD5E1", zeroline: true, zerolinecolor: "#CBD5E1" },
    legend: { orientation: "h", y: -0.22, x: 0 },
    hovermode: "x unified",
  };
}

function renderKpiStrip(containerId, cards) {
  const host = document.getElementById(containerId);
  clearNode(host);
  for (const card of cards) {
    const cell = el("div", "kpi-cell");
    cell.appendChild(el("div", "kpi-label", card.label));
    cell.appendChild(el("div", "kpi-value", card.value));
    cell.appendChild(el("div", "kpi-sub", card.sub));
    host.appendChild(cell);
  }
}

function fillTable(tbodyId, rows, cellSpecs) {
  const tbody = document.getElementById(tbodyId);
  clearNode(tbody);
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const spec of cellSpecs) {
      const td = document.createElement("td");
      const raw = typeof spec.get === "function" ? spec.get(row) : row[spec.key];
      td.textContent = spec.fmt ? spec.fmt(raw, row) : (raw ?? "—");
      if (spec.cls) {
        const clsName = typeof spec.cls === "function" ? spec.cls(raw, row) : spec.cls;
        if (clsName) td.className = clsName;
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

/* ---------- TAB 1: GLOBAL OVERVIEW ---------- */
function renderOverview() {
  const ov = state.data.overview;
  const h = ov.headline;
  const g = h.global_trade;
  const ds = h.data_scope;

  renderKpiStrip("overview-kpis", [
    {
      label: "World Exports (2024 Complete)",
      value: fmtTrillions(g.wld_exports_nominal_2024_usd),
      sub: `Real (2015 US$): ${fmtTrillions(g.wld_exports_real_2024_usd)} | 2025 Prov.: ${fmtTrillions(g.wld_exports_nominal_2025_provisional_usd)}`,
    },
    {
      label: "Real Trade Multiplier (1990-2024)",
      value: `${fmtNum(g.real_ratio_2024_over_1990, 2)}x`,
      sub: `Nominal expanded ${fmtNum(g.nominal_ratio_2024_over_1990, 2)}x; Deflator ${fmtNum(g.deflator_2024, 1)} (2015=100)`,
    },
    {
      label: "Sovereign Reporting Coverage",
      value: `${ds.sovereign_reporting_exports_2024} / ${ds.sovereign_economies}`,
      sub: `2024 complete vs. ${ds.sovereign_reporting_exports_2025_provisional} in provisional 2025`,
    },
    {
      label: "Effective Exporters (2024)",
      value: fmtNum(h.concentration.full_2024_effective_n, 1),
      sub: `Gini = ${fmtNum(h.concentration.full_2024_gini, 3)} | Top-5 share = ${fmtNum(h.concentration.full_2024_cr5_pct, 1)}%`,
    },
  ]);

  const series = ov.global_series.filter((r) => r.year <= 2024);
  const prov25 = ov.global_series.find((r) => r.year === 2025);
  const tracesGlobal = [
    {
      x: series.map((r) => r.year),
      y: series.map((r) => (r.wld_exports_usd ? r.wld_exports_usd / 1e12 : null)),
      name: "Nominal Exports (current US$)",
      type: "scatter",
      mode: "lines",
      line: { color: PALETTE.navy, width: 2.5 },
    },
    {
      x: series.map((r) => r.year),
      y: series.map((r) => (r.wld_exports_real_usd ? r.wld_exports_real_usd / 1e12 : null)),
      name: "Real Exports (constant 2015 US$)",
      type: "scatter",
      mode: "lines",
      line: { color: PALETTE.forest, width: 2.4, dash: "dash" },
    },
  ];
  if (prov25 && prov25.wld_exports_usd) {
    tracesGlobal.push({
      x: [2025],
      y: [prov25.wld_exports_usd / 1e12],
      name: "2025 Provisional (WLD)",
      type: "scatter",
      mode: "markers",
      marker: { color: PALETTE.brick, size: 9 },
    });
  }
  Plotly.newPlot("chart-global-series", tracesGlobal, baseLayout("World Exports: Nominal vs. Real Volume", "Trillions of US$"), PLOTLY_CONFIG);

  const defTrace = [
    {
      x: series.map((r) => r.year),
      y: series.map((r) => r.wld_export_deflator_2015_100),
      name: "Export Price Deflator (2015 = 100)",
      type: "scatter",
      mode: "lines",
      line: { color: PALETTE.brick, width: 2.4 },
    },
  ];
  Plotly.newPlot("chart-deflator", defTrace, baseLayout("Implicit World Export Price Deflator", "Index (2015 = 100)"), PLOTLY_CONFIG);

  const yearSel = document.getElementById("overview-year-select");
  clearNode(yearSel);
  for (const yr of ov.choropleth_years) {
    const opt = el("option", "", String(yr));
    opt.value = String(yr);
    if (yr === 2024) opt.selected = true;
    yearSel.appendChild(opt);
  }
  yearSel.addEventListener("change", () => updateOverviewSnapshot(Number(yearSel.value)));
  updateOverviewSnapshot(2024);
}

function updateOverviewSnapshot(year) {
  const ov = state.data.overview;
  const rows = ov.choropleth_by_year[String(year)] || [];
  const choroTrace = [
    {
      type: "choropleth",
      locationmode: "ISO-3",
      locations: rows.map((r) => r.iso3),
      z: rows.map((r) => (r.exports_usd ? r.exports_usd / 1e12 : null)),
      text: rows.map((r) => `${r.country} (${r.iso3})<br>Exports: ${fmtTrillions(r.exports_usd)}<br>Share: ${fmtNum(r.global_export_share_pct, 2)}%`),
      hoverinfo: "text",
      colorscale: [
        [0, "#EEF3F8"],
        [0.25, "#93B7D6"],
        [0.6, "#2E6EA3"],
        [1, "#0A3357"],
      ],
      colorbar: { title: "US$ T", thickness: 14 },
      marker: { line: { color: "#FFFFFF", width: 0.4 } },
    },
  ];
  Plotly.newPlot(
    "chart-choropleth",
    choroTrace,
    {
      title: { text: `Sovereign Goods & Services Exports (${year}, Current US$)`, font: { family: "IBM Plex Serif, Georgia, serif", size: 14 }, x: 0 },
      paper_bgcolor: PALETTE.paper,
      margin: { t: 40, r: 10, b: 10, l: 10 },
      geo: { showframe: false, showcoastlines: true, coastlinecolor: "#CBD5E1", projection: { type: "natural earth" } },
    },
    PLOTLY_CONFIG
  );

  const topYear = ov.top_years.includes(year) ? year : 2024;
  const expRows = ov.top_exporters_by_year[String(topYear)] || [];
  const impRows = ov.top_importers_by_year[String(topYear)] || [];
  document.getElementById("cap-top-exp").textContent = `Top 15 Sovereign Exporters (${topYear}, Current US$)`;
  document.getElementById("cap-top-imp").textContent = `Top 15 Sovereign Importers (${topYear}, Current US$)`;

  fillTable(
    "tbody-top-exporters",
    expRows.map((r, i) => ({ ...r, rank: i + 1 })),
    [
      { key: "rank", cls: "num" },
      { key: "iso3", cls: "mono" },
      { key: "country" },
      { key: "exports_usd", cls: "num", fmt: (v) => (v ? (v / 1e12).toFixed(3) : "—") },
      { key: "global_export_share_pct", cls: "num", fmt: (v) => fmtNum(v, 2) },
    ]
  );

  fillTable(
    "tbody-top-importers",
    impRows.map((r, i) => ({ ...r, rank: i + 1 })),
    [
      { key: "rank", cls: "num" },
      { key: "iso3", cls: "mono" },
      { key: "country" },
      { key: "imports_usd", cls: "num", fmt: (v) => (v ? (v / 1e12).toFixed(3) : "—") },
      {
        key: "trade_balance_usd",
        cls: (v) => `num ${v >= 0 ? "pos" : "neg"}`,
        fmt: (v) => fmtBillions(v),
      },
    ]
  );
}

/* ---------- TAB 2: CONCENTRATION & BREAKS ---------- */
function renderConcentration() {
  const c = state.data.concentration;
  const metricSel = document.getElementById("conc-metric-select");
  metricSel.addEventListener("change", () => drawConcentrationChart(metricSel.value));
  drawConcentrationChart(metricSel.value);

  const qlr = c.structural_breaks.quandt_likelihood_ratio;
  const prof = qlr.f_profile || [];
  Plotly.newPlot(
    "chart-qlr-profile",
    [
      {
        x: prof.map((r) => r.year),
        y: prof.map((r) => r.f_stat),
        name: "Chow F(tau)",
        type: "scatter",
        mode: "lines+markers",
        line: { color: PALETTE.navy, width: 2.2 },
        marker: { size: 5 },
      },
    ],
    {
      ...baseLayout(`Sup-Wald (QLR) Break Scan — Peak at ${qlr.estimated_break_year} (p = ${fmtPval(qlr.bootstrap_p_value)})`, "Chow F-Statistic", "Candidate Break Year"),
      shapes: [
        {
          type: "line",
          x0: qlr.estimated_break_year,
          x1: qlr.estimated_break_year,
          y0: 0,
          y1: Math.max(...prof.map((r) => r.f_stat), 1),
          line: { color: PALETTE.brick, width: 1.5, dash: "dash" },
        },
      ],
    },
    PLOTLY_CONFIG
  );

  // Regional trade balance
  const regMap = new Map();
  for (const r of c.regional_evolution) {
    if (!regMap.has(r.region)) regMap.set(r.region, []);
    regMap.get(r.region).push(r);
  }
  const regColors = ["#0F4C81", "#1E6B52", "#9F2D20", "#B45309", "#4B5563", "#0369A1", "#6D28D9"];
  const regTraces = [];
  let idx = 0;
  for (const [region, rows] of regMap.entries()) {
    rows.sort((a, b) => a.year - b.year);
    regTraces.push({
      x: rows.map((r) => r.year),
      y: rows.map((r) => r.trade_balance_usd / 1e9),
      name: region,
      type: "scatter",
      mode: "lines",
      line: { color: regColors[idx % regColors.length], width: 2 },
    });
    idx += 1;
  }
  Plotly.newPlot("chart-regional-balance", regTraces, baseLayout("Net Trade Balance by World Bank Region", "Billions of US$"), PLOTLY_CONFIG);

  const bootRows = c.bootstrap_ci.filter(
    (r) => r.panel === "balanced_cohort" && ["effective_n", "gini", "cr5_pct"].includes(r.metric)
  );
  fillTable("tbody-boot-ci", bootRows, [
    { key: "panel" },
    { key: "target", cls: "mono" },
    { key: "metric", cls: "mono" },
    { key: "point_estimate", cls: "num", fmt: (v) => fmtNum(v, 4) },
    { get: (r) => `[${fmtNum(r.ci_low_95, 3)}, ${fmtNum(r.ci_high_95, 3)}]`, cls: "num" },
  ]);

  fillTable("tbody-chow", c.structural_breaks.chow_tests, [
    { key: "break_year", cls: "mono" },
    { key: "f_stat", cls: "num", fmt: (v) => fmtNum(v, 3) },
    { key: "p_value", cls: "num", fmt: fmtPval },
    { key: "mean_before", cls: "num", fmt: (v) => `${fmtNum(v * 100, 2)}%` },
    { key: "mean_after", cls: "num", fmt: (v) => `${fmtNum(v * 100, 2)}%` },
  ]);
}

function drawConcentrationChart(metricKey) {
  const c = state.data.concentration;
  const full = c.annual.filter((r) => r.panel === "full_sovereign").sort((a, b) => a.year - b.year);
  const bal = c.annual.filter((r) => r.panel === "balanced_cohort").sort((a, b) => a.year - b.year);
  const labels = {
    effective_n: "Effective Number of Equal Exporters (1 / HHI)",
    hhi: "Herfindahl-Hirschman Index (HHI)",
    gini: "Gini Coefficient",
    normalized_entropy: "Normalized Shannon Entropy",
    cr5_pct: "Top-5 Sovereign Share (%)",
  };
  Plotly.newPlot(
    "chart-concentration",
    [
      {
        x: full.map((r) => r.year),
        y: full.map((r) => r[metricKey]),
        name: "Full Sovereign Sample",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.4 },
      },
      {
        x: bal.map((r) => r.year),
        y: bal.map((r) => r[metricKey]),
        name: `Balanced Cohort (n = ${c.balanced_cohort_count})`,
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.forest, width: 2.2, dash: "dash" },
      },
    ],
    baseLayout(labels[metricKey] || metricKey, labels[metricKey] || metricKey),
    PLOTLY_CONFIG
  );
}

/* ---------- TAB 3: TARIFFS & TWFE ---------- */
function renderTariffs() {
  const t = state.data.tariffs;
  const ann = t.global_annual_tariffs;
  Plotly.newPlot(
    "chart-tariff-trends",
    [
      {
        x: ann.map((r) => r.year),
        y: ann.map((r) => r.mean_mfn_weighted_pct),
        name: "MFN Weighted Mean (%)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.brick, width: 2.3 },
      },
      {
        x: ann.map((r) => r.year),
        y: ann.map((r) => r.mean_applied_weighted_pct),
        name: "Applied Weighted Mean (%)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.4 },
      },
      {
        x: ann.map((r) => r.year),
        y: ann.map((r) => r.median_applied_weighted_pct),
        name: "Applied Weighted Median (%)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.forest, width: 2.0, dash: "dash" },
      },
    ],
    baseLayout("Sovereign Tariff Rates (1990-2022)", "Tariff Rate (%)"),
    PLOTLY_CONFIG
  );

  const sc = t.scatter_2022;
  Plotly.newPlot(
    "chart-tariff-scatter",
    [
      {
        x: sc.map((r) => r.tariff_applied_weighted_pct),
        y: sc.map((r) => r.trade_pct_gdp),
        text: sc.map((r) => `${r.country} (${r.iso3})<br>Applied Tariff: ${fmtNum(r.tariff_applied_weighted_pct, 2)}%<br>Trade/GDP: ${fmtNum(r.trade_pct_gdp, 1)}%`),
        hoverinfo: "text",
        type: "scatter",
        mode: "markers",
        marker: { color: PALETTE.navy, size: 8, opacity: 0.78, line: { color: "#FFFFFF", width: 0.8 } },
      },
    ],
    {
      ...baseLayout("Applied Tariff vs. Trade Openness (2022)", "Trade (% of GDP)", "Applied Weighted Mean Tariff (%)"),
      hovermode: "closest",
    },
    PLOTLY_CONFIG
  );

  const twfeFlat = [];
  for (const spec of t.econometrics.twfe_specifications) {
    for (const c of spec.coefficients) {
      twfeFlat.push({
        spec: `${spec.dependent_var} (N=${spec.n_obs}, G=${spec.n_entities}, R2w=${fmtNum(spec.within_r2, 3)})`,
        ...c,
      });
    }
  }
  fillTable("tbody-twfe", twfeFlat, [
    { key: "spec" },
    { key: "term", cls: "mono" },
    { key: "estimate", cls: "num", fmt: (v) => fmtNum(v, 4) },
    { key: "clustered_se", cls: "num", fmt: (v) => fmtNum(v, 4) },
    { key: "t_stat", cls: "num", fmt: (v) => fmtNum(v, 3) },
    { key: "p_value", cls: "num", fmt: fmtPval },
  ]);

  fillTable("tbody-corr", t.econometrics.rank_correlations, [
    { key: "sample" },
    { key: "n_obs", cls: "num" },
    { key: "spearman_rho", cls: "num", fmt: (v) => fmtNum(v, 3) },
    { key: "spearman_p", cls: "num", fmt: fmtPval },
    { key: "kendall_tau", cls: "num", fmt: (v) => fmtNum(v, 3) },
  ]);

  document.getElementById("twfe-caveat").textContent = t.econometrics.identification_caveat;
}

/* ---------- TAB 4: COUNTRY EXPLORER & SQL ---------- */
function renderCountryAndSql() {
  const cData = state.data.countries;
  const sel = document.getElementById("country-select");
  clearNode(sel);
  for (const item of cData.index) {
    const opt = el("option", "", `${item.country} (${item.iso3})`);
    opt.value = item.iso3;
    if (item.iso3 === "USA") opt.selected = true;
    sel.appendChild(opt);
  }
  sel.addEventListener("change", () => updateCountryView(sel.value));
  updateCountryView(sel.value || cData.index[0].iso3);

  const sqlData = state.data.sql;
  const sqlSel = document.getElementById("sql-query-select");
  clearNode(sqlSel);
  for (const [key, q] of Object.entries(sqlData.queries)) {
    const opt = el("option", "", q.title);
    opt.value = key;
    sqlSel.appendChild(opt);
  }
  sqlSel.addEventListener("change", () => updateSqlView(sqlSel.value));
  updateSqlView(Object.keys(sqlData.queries)[0]);
}

function updateCountryView(iso3) {
  const entry = state.data.countries.economies[iso3];
  if (!entry) return;
  const completeSeries = entry.series.filter((r) => r.year <= 2024);
  const last = [...completeSeries].reverse().find((r) => r.exports_usd !== null) || completeSeries[completeSeries.length - 1];
  const tr = entry.trend_exports_real;

  document.getElementById("country-meta-line").textContent =
    `${entry.country} (${entry.iso3}) — Region: ${entry.region} | Income Group: ${entry.income_level}`;

  renderKpiStrip("country-kpis", [
    {
      label: `Latest Nominal Exports (${last ? last.year : "—"})`,
      value: last ? fmtBillions(last.exports_usd) : "—",
      sub: `Real (2015 US$): ${last ? fmtBillions(last.exports_real_usd) : "—"}`,
    },
    {
      label: `Trade Balance (${last ? last.year : "—"})`,
      value: last ? fmtBillions(last.trade_balance_usd) : "—",
      sub: `% of GDP: ${last && last.trade_balance_pct_gdp !== null ? fmtNum(last.trade_balance_pct_gdp, 2) + "%" : "—"}`,
    },
    {
      label: "Theil-Sen Real Export CAGR",
      value: tr && tr.implied_cagr_pct !== null ? `${fmtNum(tr.implied_cagr_pct, 2)}%` : "—",
      sub: tr ? `Hamed-Rao p = ${fmtPval(tr.p_hamed_rao)}, BH q = ${fmtPval(tr.q_bh_hamed_rao)}` : "Insufficient history",
    },
  ]);

  Plotly.newPlot(
    "chart-country-flows",
    [
      {
        x: completeSeries.map((r) => r.year),
        y: completeSeries.map((r) => (r.exports_usd ? r.exports_usd / 1e9 : null)),
        name: "Nominal Exports (US$ B)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.3 },
      },
      {
        x: completeSeries.map((r) => r.year),
        y: completeSeries.map((r) => (r.imports_usd ? r.imports_usd / 1e9 : null)),
        name: "Nominal Imports (US$ B)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.brick, width: 2.1 },
      },
      {
        x: completeSeries.map((r) => r.year),
        y: completeSeries.map((r) => (r.exports_real_usd ? r.exports_real_usd / 1e9 : null)),
        name: "Real Exports (2015 US$ B)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.forest, width: 2.0, dash: "dash" },
      },
    ],
    baseLayout(`${entry.iso3} Goods & Services Flows (1990-2024)`, "Billions of US$"),
    PLOTLY_CONFIG
  );

  Plotly.newPlot(
    "chart-country-ratios",
    [
      {
        x: completeSeries.map((r) => r.year),
        y: completeSeries.map((r) => r.trade_balance_pct_gdp),
        name: "Trade Balance (% GDP)",
        type: "scatter",
        mode: "lines",
        line: { color: PALETTE.navy, width: 2.2 },
      },
      {
        x: completeSeries.map((r) => r.year),
        y: completeSeries.map((r) => r.tariff_applied_weighted_pct),
        name: "Applied Weighted Tariff (%)",
        type: "scatter",
        mode: "lines+markers",
        marker: { size: 4 },
        line: { color: PALETTE.amber, width: 2.0 },
      },
    ],
    baseLayout(`${entry.iso3} Trade Balance (% GDP) & Applied Tariff (%)`, "Percent (%)"),
    PLOTLY_CONFIG
  );
}

function updateSqlView(queryKey) {
  const q = state.data.sql.queries[queryKey];
  if (!q) return;
  document.getElementById("sql-query-desc").textContent = q.description;
  document.getElementById("sql-query-code").textContent = q.sql;

  const thead = document.getElementById("thead-sql");
  const tbody = document.getElementById("tbody-sql");
  clearNode(thead);
  clearNode(tbody);
  if (!q.rows || q.rows.length === 0) return;

  const cols = Object.keys(q.rows[0]);
  const htr = document.createElement("tr");
  for (const col of cols) {
    const th = el("th", "", col);
    th.scope = "col";
    htr.appendChild(th);
  }
  thead.appendChild(htr);

  for (const row of q.rows) {
    const tr = document.createElement("tr");
    for (const col of cols) {
      const val = row[col];
      const isNum = typeof val === "number";
      const text = isNum ? (Math.abs(val) > 1e9 ? fmtBillions(val) : String(val)) : (val ?? "—");
      tr.appendChild(el("td", isNum ? "num" : "", text));
    }
    tbody.appendChild(tr);
  }
}

/* ---------- TAB 5: FORECASTING & BACKTEST ---------- */
function renderForecasting() {
  const f = state.data.forecasting;
  const seriesSel = document.getElementById("forecast-series-select");
  const modelSel = document.getElementById("forecast-model-select");
  clearNode(seriesSel);
  for (const [sid, sObj] of Object.entries(f.series)) {
    const opt = el("option", "", sObj.label);
    opt.value = sid;
    if (sid === "WLD_EXP_REAL") opt.selected = true;
    seriesSel.appendChild(opt);
  }
  const redraw = () => drawForecastChart(seriesSel.value, modelSel.value);
  seriesSel.addEventListener("change", redraw);
  modelSel.addEventListener("change", redraw);
  redraw();

  fillTable("tbody-bt-overall", f.summary_overall, [
    { key: "model", cls: "mono" },
    { key: "n_forecasts", cls: "num" },
    { key: "mase", cls: "num", fmt: (v) => fmtNum(v, 3) },
    { key: "smape_pct", cls: "num", fmt: (v) => fmtNum(v, 2) },
    { key: "rmsle", cls: "num", fmt: (v) => fmtNum(v, 4) },
    { key: "coverage_95_pct", cls: "num", fmt: (v) => `${fmtNum(v, 1)}%` },
    { key: "winkler_95_log", cls: "num", fmt: (v) => fmtNum(v, 3) },
  ]);

  fillTable("tbody-dm", f.diebold_mariano, [
    { key: "candidate_model", cls: "mono" },
    { key: "benchmark_model", cls: "mono" },
    { key: "n_pairs", cls: "num" },
    { key: "dm_hln_stat", cls: "num", fmt: (v) => fmtNum(v, 3) },
    { key: "p_value", cls: "num", fmt: fmtPval },
  ]);

  fillTable("tbody-diag", f.diagnostics, [
    { key: "series_id", cls: "mono" },
    { key: "adf_log_level_p", cls: "num", fmt: fmtPval },
    { key: "adf_log_diff_p", cls: "num", fmt: fmtPval },
    { key: "kpss_log_diff_p", cls: "num", fmt: fmtPval },
    { key: "ljung_box_lag3_p", cls: "num", fmt: fmtPval },
  ]);
}

function drawForecastChart(seriesId, modelName) {
  const sObj = state.data.forecasting.series[seriesId];
  if (!sObj) return;
  const fc = sObj.forecasts[modelName] || [];
  const scale = sObj.iso3 === "WLD" ? 1e12 : 1e9;
  const unitLabel = sObj.iso3 === "WLD" ? "Trillions of US$" : "Billions of US$";

  const traces = [
    {
      x: sObj.history.map((r) => r.year),
      y: sObj.history.map((r) => r.value / scale),
      name: "Observed Complete (1990-2024)",
      type: "scatter",
      mode: "lines",
      line: { color: PALETTE.ink, width: 2.3 },
    },
    {
      x: fc.map((r) => r.year),
      y: fc.map((r) => r.upper_95 / scale),
      name: "Upper 95% PI",
      type: "scatter",
      mode: "lines",
      line: { width: 0 },
      showlegend: false,
      hoverinfo: "skip",
    },
    {
      x: fc.map((r) => r.year),
      y: fc.map((r) => r.lower_95 / scale),
      name: "Asymmetric 95% Prediction Interval",
      type: "scatter",
      mode: "lines",
      fill: "tonexty",
      fillcolor: "rgba(15, 76, 129, 0.16)",
      line: { width: 0 },
    },
    {
      x: fc.map((r) => r.year),
      y: fc.map((r) => r.forecast_median / scale),
      name: `${modelName} Median (${fc[0] ? fc[0].model_spec : ""})`,
      type: "scatter",
      mode: "lines+markers",
      line: { color: PALETTE.navy, width: 2.5 },
      marker: { size: 6 },
    },
    {
      x: fc.map((r) => r.year),
      y: fc.map((r) => r.forecast_mean_jensen / scale),
      name: "Jensen-Corrected Mean",
      type: "scatter",
      mode: "lines",
      line: { color: PALETTE.forest, width: 1.8, dash: "dot" },
    },
  ];
  if (sObj.provisional_2025 !== null && sObj.provisional_2025 !== undefined) {
    traces.push({
      x: [2025],
      y: [sObj.provisional_2025 / scale],
      name: "2025 Provisional Actual (Unseen)",
      type: "scatter",
      mode: "markers",
      marker: { color: PALETTE.brick, size: 9, symbol: "diamond" },
    });
  }
  Plotly.newPlot("chart-forecast", traces, baseLayout(`${sObj.label} — ${modelName} 5-Year Forecast`, unitLabel), PLOTLY_CONFIG);
}

/* ---------- ACCESSIBLE TABS & BOOTSTRAP ---------- */
function setupTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(nextTab, moveFocus = false) {
    for (const t of tabs) {
      const active = t === nextTab;
      t.setAttribute("aria-selected", active ? "true" : "false");
      t.tabIndex = active ? 0 : -1;
    }
    const targetId = nextTab.dataset.panel;
    for (const p of panels) {
      p.hidden = p.id !== targetId;
    }
    if (moveFocus) nextTab.focus();
    ensurePanelRendered(targetId);
    window.dispatchEvent(new Event("resize"));
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => activateTab(tab, false));
  }

  tablist.addEventListener("keydown", (e) => {
    const idx = tabs.indexOf(document.activeElement);
    if (idx === -1) return;
    let nextIdx = null;
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = tabs.length - 1;
    if (nextIdx !== null) {
      e.preventDefault();
      activateTab(tabs[nextIdx], true);
    }
  });
}

function ensurePanelRendered(panelId) {
  if (state.renderedTabs.has(panelId)) return;
  if (!state.data.overview) return;
  state.renderedTabs.add(panelId);

  if (panelId === "panel-overview") renderOverview();
  else if (panelId === "panel-concentration") renderConcentration();
  else if (panelId === "panel-tariffs") renderTariffs();
  else if (panelId === "panel-country") renderCountryAndSql();
  else if (panelId === "panel-forecasting") renderForecasting();
}

async function init() {
  setupTabs();
  const statusEl = document.getElementById("load-status");
  try {
    const [overview, concentration, tariffs, countries, forecasting, sql] = await Promise.all([
      fetch("./data/overview.json").then((r) => r.json()),
      fetch("./data/concentration.json").then((r) => r.json()),
      fetch("./data/tariffs_econometrics.json").then((r) => r.json()),
      fetch("./data/countries.json").then((r) => r.json()),
      fetch("./data/forecasting.json").then((r) => r.json()),
      fetch("./data/sql_catalog.json").then((r) => r.json()),
    ]);
    state.data = { overview, concentration, tariffs, countries, forecasting, sql };

    const prov = sql.provenance;
    document.getElementById("footer-provenance").textContent =
      `Snapshot: ${prov.downloaded_at_utc} | Rows: ${prov.row_counts.world_bank_trade.toLocaleString()} | SHA-256: ${prov.files.world_bank_trade.sha256.slice(0, 12)}...`;

    statusEl.classList.add("hidden");
    ensurePanelRendered("panel-overview");

    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true },
        ],
      });
    }
  } catch (err) {
    statusEl.classList.add("error");
    statusEl.textContent = `Unable to load analytical JSON datasets (${err.message}). If opening locally, serve via HTTP (python -m http.server -d site 8080).`;
  }
}

window.addEventListener("DOMContentLoaded", init);
