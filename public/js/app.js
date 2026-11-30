/**
 * Main Frontend Application Controller for Project TX-MGT-01.
 */

(() => {
  const PAGE_TITLES = {
    overview: "Executive Overview",
    anomalies: "AI Anomaly Detection",
    attribution: "Inventory Loss Attribution",
    "high-risk": "High-Risk Inventory",
    performance: "Model Performance & Benchmark",
    recommendations: "Actionable Recommendations",
  };

  let activePage = "overview";
  let filterCatalog = null;
  let cachedAttribution = null;

  const fmtCurrency = (v) =>
    "$" + Number(v || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const fmtCurrency0 = (v) =>
    "$" + Number(v || 0).toLocaleString("en-US", { maximumFractionDigits: 0 });
  const fmtInt = (v) => Number(v || 0).toLocaleString("en-US");

  function setLoading(isLoading, text = "Loading analytics from JSON store...") {
    const el = document.getElementById("loadingBanner");
    el.textContent = text;
    el.classList.toggle("hidden", !isLoading);
  }

  function showError(msg) {
    const el = document.getElementById("errorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  }

  function renderKpis(containerId, items) {
    const el = document.getElementById(containerId);
    el.innerHTML = items
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        ${k.sub ? `<div class="kpi-sub">${k.sub}</div>` : ""}
      </div>`
      )
      .join("");
  }

  function badgeHtml(val) {
    const cls = String(val || "").replace(/\s+/g, "");
    return `<span class="badge badge-${cls}">${val}</span>`;
  }

  function renderTable(containerId, columns, rows) {
    const el = document.getElementById(containerId);
    if (!rows || !rows.length) {
      el.innerHTML = `<div style="padding:14px;color:#64748b;">No records match the current selection.</div>`;
      return;
    }
    const head = columns.map((c) => `<th>${c.label}</th>`).join("");
    const body = rows
      .map((r) => {
        const tds = columns
          .map((c) => {
            const raw = r[c.key];
            const val = c.fmt ? c.fmt(raw, r) : raw ?? "";
            return `<td>${val}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");
    el.innerHTML = `<table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function updateSidebarMeta(meta) {
    document.getElementById("statusWindow").textContent = `Window: ${meta.date_range[0]} → ${meta.date_range[1]}`;
    document.getElementById("statusMatrix").textContent =
      `Matrix: ${meta.poisson_fit.nStores} × ${meta.poisson_fit.nSkus} | Conv: ${meta.poisson_fit.converged} (${meta.poisson_fit.nIter} iter)`;
  }

  async function loadOverview() {
    const data = await TxApi.getOverview();
    updateSidebarMeta(data.metadata);
    const k = data.kpis;
    renderKpis("overviewKpis", [
      { label: "Total Inventory Value", value: fmtCurrency0(k.total_inventory_value), sub: `Daily avg: ${fmtCurrency0(k.avg_daily_inventory_value)}` },
      { label: "Total Est. Shrinkage", value: fmtCurrency0(k.total_estimated_shrinkage), sub: `Surplus overage: ${fmtCurrency0(k.total_surplus_value)}` },
      { label: "Shrinkage Percentage", value: `${k.shrinkage_pct.toFixed(2)}%`, sub: `${fmtInt(k.missing_units)} missing units` },
      { label: "Affected Products", value: fmtInt(k.affected_products), sub: `Out of ${k.total_products} SKUs` },
      { label: "High-Risk Stores", value: fmtInt(k.high_risk_stores), sub: `Out of ${k.total_stores} (>1.15x median)` },
      { label: "Detected Anomalies", value: fmtInt(k.total_anomalies), sub: `${k.anomaly_rate_pct.toFixed(2)}% of records` },
    ]);
    TxCharts.renderMonthlyTrend("chartMonthlyTrend", data.monthlyTrend);
    TxCharts.renderStoreComparison("chartStoreComparison", data.storeComparison);
    TxCharts.renderCategoryShrinkage("chartCategoryShrinkage", data.categoryShrinkage);
    TxCharts.renderDiscrepancyDist("chartDiscrepancyDist", data.discrepancyHistogram);
  }

  function getAnomalyFilterParams() {
    const risks = Array.from(document.querySelectorAll(".fltRisk:checked")).map((cb) => cb.value);
    return {
      store: document.getElementById("fltStore").value,
      category: document.getElementById("fltCategory").value,
      product: document.getElementById("fltProduct").value,
      startDate: document.getElementById("fltStartDate").value,
      endDate: document.getElementById("fltEndDate").value,
      risk: risks.join(","),
      limit: 250,
    };
  }

  function populateAnomalyDropdowns(opts) {
    if (filterCatalog) return;
    filterCatalog = opts;

    const storeSel = document.getElementById("fltStore");
    opts.stores.forEach((s) => storeSel.insertAdjacentHTML("beforeend", `<option value="${s}">${s}</option>`));

    const catSel = document.getElementById("fltCategory");
    opts.categories.forEach((c) => catSel.insertAdjacentHTML("beforeend", `<option value="${c}">${c}</option>`));

    const updateProductList = () => {
      const cat = catSel.value;
      const prodSel = document.getElementById("fltProduct");
      const list = cat === "All"
        ? Object.values(opts.productsByCategory).flat().sort()
        : (opts.productsByCategory[cat] || []);
      prodSel.innerHTML = `<option value="All">All</option>` + list.map((p) => `<option value="${p}">${p}</option>`).join("");
    };

    catSel.addEventListener("change", updateProductList);
    updateProductList();

    document.getElementById("fltStartDate").value = opts.dateRange[0];
    document.getElementById("fltEndDate").value = opts.dateRange[1];
  }

  async function loadAnomalies(useFilters = false) {
    const params = useFilters ? getAnomalyFilterParams() : {};
    const data = await TxApi.getAnomalies(params);
    populateAnomalyDropdowns(data.filterOptions);

    const s = data.summary;
    renderKpis("anomalyKpis", [
      { label: "Filtered Records", value: fmtInt(s.filteredRecords), sub: "Matching active filters" },
      { label: "Critical + High Records", value: fmtInt(s.critHighRecords), sub: "Elevated Poisson tail" },
      { label: "Filtered Est. Loss", value: fmtCurrency(s.filteredLoss), sub: "Missing stock exposure" },
      { label: "Flagged Store-SKU Cells", value: fmtInt(s.flaggedCells), sub: "Cross-sectional pairs" },
    ]);

    TxCharts.renderCellScatter("chartCellScatter", data.allCellsForPlot);
    TxCharts.renderRecordScatter("chartRecordScatter", data.records);

    renderTable(
      "tblCellMatrix",
      [
        { key: "store_id", label: "Store ID" },
        { key: "store_name", label: "Store Name" },
        { key: "product_id", label: "SKU" },
        { key: "product_name", label: "Product" },
        { key: "category", label: "Category" },
        { key: "observed_count", label: "Observed" },
        { key: "expected_count", label: "Expected", fmt: (v) => Number(v).toFixed(2) },
        { key: "prediction_difference", label: "Diff", fmt: (v) => Number(v).toFixed(2) },
        { key: "poisson_deviance_residual", label: "Deviance Res.", fmt: (v) => Number(v).toFixed(3) },
        { key: "anomaly_score", label: "Score", fmt: (v) => Number(v).toFixed(3) },
        { key: "anomaly_severity", label: "Severity", fmt: badgeHtml },
        { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
      ],
      data.cells
    );

    renderTable(
      "tblRecordAnomalies",
      [
        { key: "transaction_id", label: "Transaction ID" },
        { key: "date", label: "Date" },
        { key: "store_id", label: "Store" },
        { key: "product_name", label: "Product" },
        { key: "shift_name", label: "Shift" },
        { key: "observed_count", label: "Observed" },
        { key: "expected_count", label: "Expected", fmt: (v) => Number(v).toFixed(3) },
        { key: "poisson_deviance_residual", label: "Deviance", fmt: (v) => Number(v).toFixed(2) },
        { key: "anomaly_score", label: "Score", fmt: (v) => Number(v).toFixed(2) },
        { key: "anomaly_severity", label: "Severity", fmt: badgeHtml },
        { key: "estimated_financial_loss", label: "Loss", fmt: fmtCurrency },
        { key: "attributed_cause", label: "Attributed Cause" },
      ],
      data.records
    );
  }

  function renderAttributionTab(tabName) {
    if (!cachedAttribution) return;
    const attr = cachedAttribution;
    if (tabName === "store") {
      TxCharts.renderStoreShrinkRank("chartAttrStore", attr.storeAttribution);
      renderTable(
        "tblAttrStore",
        [
          { key: "store_id", label: "Store ID" },
          { key: "store_name", label: "Store" },
          { key: "location", label: "Location" },
          { key: "shrinkage_pct", label: "Shrinkage %", fmt: (v) => `${Number(v).toFixed(3)}%` },
          { key: "positive_discrepancy_units", label: "Missing Units", fmt: fmtInt },
          { key: "negative_discrepancy_units", label: "Surplus Units", fmt: fmtInt },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
          { key: "surplus_value", label: "Surplus Val", fmt: fmtCurrency },
          { key: "detected_anomalies", label: "Anomalies", fmt: fmtInt },
        ],
        attr.storeAttribution
      );
    } else if (tabName === "product") {
      TxCharts.renderTopProducts("chartAttrProduct", attr.productAttribution);
      renderTable(
        "tblAttrProduct",
        [
          { key: "product_id", label: "SKU" },
          { key: "product_name", label: "Product" },
          { key: "category", label: "Category" },
          { key: "unit_cost", label: "Unit Cost", fmt: fmtCurrency },
          { key: "positive_discrepancy_units", label: "Missing Units", fmt: fmtInt },
          { key: "shrinkage_pct", label: "Shrinkage %", fmt: (v) => `${Number(v).toFixed(3)}%` },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
          { key: "detected_anomalies", label: "Anomalies", fmt: fmtInt },
          { key: "affected_days", label: "Affected Days", fmt: fmtInt },
        ],
        attr.productAttribution.slice(0, 50)
      );
    } else if (tabName === "category") {
      TxCharts.renderCategoryAttribution("chartAttrCatShare", "chartAttrCatRate", attr.categoryAttribution);
      renderTable(
        "tblAttrCategory",
        [
          { key: "category", label: "Category" },
          { key: "sku_count", label: "SKUs" },
          { key: "positive_discrepancy_units", label: "Missing Units", fmt: fmtInt },
          { key: "shrinkage_pct", label: "Shrinkage %", fmt: (v) => `${Number(v).toFixed(3)}%` },
          { key: "loss_share_pct", label: "Loss Share %", fmt: (v) => `${Number(v).toFixed(2)}%` },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
          { key: "detected_anomalies", label: "Anomalies", fmt: fmtInt },
        ],
        attr.categoryAttribution
      );
    } else if (tabName === "time") {
      TxCharts.renderTimeCharts("chartAttrDaily", "chartAttrWeekly", attr.timeAttribution);
    } else if (tabName === "shift") {
      TxCharts.renderShiftCharts("chartShiftRate", "chartShiftLoss", attr.shiftAttribution);
      renderTable(
        "tblAttrShift",
        [
          { key: "shift_id", label: "Shift ID" },
          { key: "shift_name", label: "Shift" },
          { key: "total_records", label: "Records", fmt: fmtInt },
          { key: "positive_discrepancy_units", label: "Missing Units", fmt: fmtInt },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
          { key: "detected_anomalies", label: "Anomalies", fmt: fmtInt },
          { key: "unexplained_events", label: "Unexplained", fmt: fmtInt },
          { key: "unexplained_rate_pct", label: "Unexplained %", fmt: (v) => `${Number(v).toFixed(2)}%` },
        ],
        attr.shiftAttribution
      );
    } else if (tabName === "cause") {
      TxCharts.renderCauseChart("chartAttrCause", attr.causeSummary);
      renderTable(
        "tblAttrCause",
        [
          { key: "attributed_cause", label: "Attributed Cause" },
          { key: "record_count", label: "Records", fmt: fmtInt },
          { key: "positive_discrepancy_units", label: "Missing Units", fmt: fmtInt },
          { key: "negative_discrepancy_units", label: "Surplus Units", fmt: fmtInt },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
        ],
        attr.causeSummary
      );
      renderTable(
        "tblAttrEvidence",
        [
          { key: "transaction_id", label: "Transaction ID" },
          { key: "date", label: "Date" },
          { key: "store_id", label: "Store" },
          { key: "product_name", label: "Product" },
          { key: "inventory_discrepancy", label: "Discrepancy" },
          { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
          { key: "attributed_cause", label: "Cause" },
          { key: "attribution_evidence", label: "Supporting Evidence" },
        ],
        attr.evidenceSamples
      );
    }
  }

  async function loadAttribution() {
    cachedAttribution = await TxApi.getAttribution();
    TxCharts.renderHeatmap("chartHeatmap", cachedAttribution.heatmap);
    const activeTab = document.querySelector("#attrTabs .tab-btn.active")?.dataset.tab || "store";
    renderAttributionTab(activeTab);
  }

  async function loadHighRisk() {
    const data = await TxApi.getHighRisk();
    const s = data.summary;
    renderKpis("highRiskKpis", [
      { label: "High/Critical Store-SKUs", value: fmtInt(s.high_critical_cells), sub: "Cross-sectional matrix alerts" },
      { label: "Expiring Inventory Loss", value: fmtCurrency(s.expiring_loss), sub: `${fmtInt(s.expiring_records)} near-expiry/expired` },
      { label: "Unusual Movement Loss", value: fmtCurrency(s.unusual_movement_loss), sub: `${fmtInt(s.unusual_movement_records)} flagged records` },
      { label: "Top Exposed SKU Loss", value: fmtCurrency(s.top_sku_loss), sub: s.top_sku_name },
    ]);
    TxCharts.renderHighRiskCharts("chartFreqProducts", "chartExpiringCats", data);

    renderTable(
      "tblHighRiskCells",
      [
        { key: "store_id", label: "Store ID" },
        { key: "store_name", label: "Store" },
        { key: "product_id", label: "SKU" },
        { key: "product_name", label: "Product" },
        { key: "category", label: "Category" },
        { key: "observed_count", label: "Observed" },
        { key: "expected_count", label: "Expected", fmt: (v) => Number(v).toFixed(2) },
        { key: "poisson_deviance_residual", label: "Deviance", fmt: (v) => Number(v).toFixed(2) },
        { key: "anomaly_severity", label: "Severity", fmt: badgeHtml },
        { key: "estimated_financial_loss", label: "Est. Loss", fmt: fmtCurrency },
      ],
      data.highRiskCells
    );

    renderTable(
      "tblUnusualMoves",
      [
        { key: "transaction_id", label: "Transaction ID" },
        { key: "date", label: "Date" },
        { key: "store_id", label: "Store" },
        { key: "product_name", label: "Product" },
        { key: "opening_stock", label: "Open" },
        { key: "stock_received", label: "Recv" },
        { key: "units_sold", label: "Sold" },
        { key: "stock_adjustment", label: "Adj" },
        { key: "inventory_discrepancy", label: "Discrepancy" },
        { key: "days_to_expiry", label: "Exp Days" },
        { key: "anomaly_severity", label: "Severity", fmt: badgeHtml },
        { key: "estimated_financial_loss", label: "Loss", fmt: fmtCurrency },
        { key: "attributed_cause", label: "Cause" },
      ],
      data.unusualMovements
    );
  }

  async function loadPerformance() {
    const data = await TxApi.getModelPerformance();
    const pois = data.comparison.find((m) => m.model === "Low-Rank Poisson");
    const ifor = data.comparison.find((m) => m.model === "Isolation Forest");

    renderKpis("perfKpis", [
      { label: "Poisson Precision", value: `${(pois.precision * 100).toFixed(2)}%`, sub: `IForest: ${(ifor.precision * 100).toFixed(2)}%` },
      { label: "Poisson Recall", value: `${(pois.recall * 100).toFixed(2)}%`, sub: `IForest: ${(ifor.recall * 100).toFixed(2)}%` },
      { label: "Poisson F1-Score", value: `${(pois.f1_score * 100).toFixed(2)}%`, sub: `IForest: ${(ifor.f1_score * 100).toFixed(2)}%` },
      { label: "Poisson FPR", value: `${(pois.false_positive_rate * 100).toFixed(3)}%`, sub: `IForest: ${(ifor.false_positive_rate * 100).toFixed(3)}%` },
      { label: "Poisson ROC-AUC", value: pois.roc_auc.toFixed(4), sub: `Loss captured: ${pois.loss_capture_pct.toFixed(1)}%` },
    ]);

    renderTable(
      "tblModelComp",
      [
        { key: "model", label: "Model" },
        { key: "detected_anomalies", label: "Detected", fmt: fmtInt },
        { key: "true_positives", label: "TP", fmt: fmtInt },
        { key: "false_positives", label: "FP", fmt: fmtInt },
        { key: "precision", label: "Precision", fmt: (v) => Number(v).toFixed(4) },
        { key: "recall", label: "Recall", fmt: (v) => Number(v).toFixed(4) },
        { key: "f1_score", label: "F1", fmt: (v) => Number(v).toFixed(4) },
        { key: "false_positive_rate", label: "FPR", fmt: (v) => Number(v).toFixed(4) },
        { key: "roc_auc", label: "ROC-AUC", fmt: (v) => Number(v).toFixed(4) },
        { key: "detected_gt_loss", label: "GT Loss Captured", fmt: fmtCurrency },
        { key: "loss_capture_pct", label: "Capture %", fmt: (v) => `${Number(v).toFixed(2)}%` },
      ],
      data.comparison
    );

    TxCharts.renderModelPerfCharts("chartModelBars", "chartRocCurves", "chartCmPoisson", "chartCmIforest", data);

    renderTable(
      "tblScenarioBreakdown",
      [
        { key: "scenario_label", label: "Scenario" },
        { key: "record_count", label: "Records", fmt: fmtInt },
        { key: "rule_flagged", label: "Rule Flagged", fmt: fmtInt },
        { key: "rule_rate_pct", label: "Rule %", fmt: (v) => `${Number(v).toFixed(2)}%` },
        { key: "iforest_flagged", label: "IForest Flagged", fmt: fmtInt },
        { key: "iforest_rate_pct", label: "IForest %", fmt: (v) => `${Number(v).toFixed(2)}%` },
        { key: "poisson_flagged", label: "Poisson Flagged", fmt: fmtInt },
        { key: "poisson_rate_pct", label: "Poisson %", fmt: (v) => `${Number(v).toFixed(2)}%` },
      ],
      data.scenarioBreakdown
    );
  }

  async function loadRecommendations() {
    const prios = Array.from(document.querySelectorAll(".fltPrio:checked")).map((cb) => cb.value);
    const data = await TxApi.getRecommendations(prios);
    const recs = data.recommendations;

    const critHigh = recs.filter((r) => r.priority === "Critical" || r.priority === "High").length;
    const totalExp = recs.reduce((s, r) => s + r.estimated_exposure, 0);

    renderKpis("recKpis", [
      { label: "Total Action Items", value: fmtInt(recs.length), sub: "Generated from model evidence" },
      { label: "Critical & High Items", value: fmtInt(critHigh), sub: "Immediate audit targets" },
      { label: "Targeted Exposure", value: fmtCurrency(totalExp), sub: "Combined exposure across items" },
    ]);

    document.getElementById("recCardsList").innerHTML = recs
      .map(
        (r) => `
      <div class="rec-card">
        <div class="rec-head">
          <div>${badgeHtml(r.priority)} &nbsp;<strong>${r.focus_area}</strong> — <code>${r.target}</code></div>
          <div class="rec-exposure">Exposure: ${fmtCurrency(r.estimated_exposure)}</div>
        </div>
        <p class="rec-ev"><strong>Evidence:</strong> ${r.supporting_evidence}</p>
        <p class="rec-act"><strong>Recommended Action:</strong> ${r.recommended_action}</p>
      </div>`
      )
      .join("");

    renderTable(
      "tblRecommendations",
      [
        { key: "priority", label: "Priority", fmt: badgeHtml },
        { key: "focus_area", label: "Focus Area" },
        { key: "target", label: "Target" },
        { key: "estimated_exposure", label: "Exposure", fmt: fmtCurrency },
        { key: "supporting_evidence", label: "Evidence" },
        { key: "recommended_action", label: "Recommended Action" },
      ],
      recs
    );
  }

  async function switchPage(page) {
    activePage = page;
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === page);
    });
    document.querySelectorAll(".page-view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${page}`);
    });
    document.getElementById("pageTitle").textContent = PAGE_TITLES[page] || page;

    showError("");
    setLoading(true);
    try {
      if (page === "overview") await loadOverview();
      else if (page === "anomalies") await loadAnomalies(Boolean(filterCatalog));
      else if (page === "attribution") await loadAttribution();
      else if (page === "high-risk") await loadHighRisk();
      else if (page === "performance") await loadPerformance();
      else if (page === "recommendations") await loadRecommendations();
    } catch (err) {
      showError(`Failed to load ${PAGE_TITLES[page]}: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  function bindEvents() {
    document.querySelectorAll("#navMenu .nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchPage(btn.dataset.page));
    });

    document.querySelectorAll("#attrTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#attrTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
        renderAttributionTab(btn.dataset.tab);
        window.dispatchEvent(new Event("resize"));
      });
    });

    document.getElementById("applyFiltersBtn").addEventListener("click", () => loadAnomalies(true));
    document.getElementById("downloadAnomaliesBtn").addEventListener("click", () => {
      const qs = new URLSearchParams(getAnomalyFilterParams()).toString();
      window.location.href = `/api/anomalies/export?${qs}`;
    });

    document.querySelectorAll(".fltPrio").forEach((cb) => {
      cb.addEventListener("change", () => loadRecommendations());
    });
    document.getElementById("downloadRecsBtn").addEventListener("click", () => {
      window.location.href = "/api/recommendations/export";
    });

    document.getElementById("toggleSettingsBtn").addEventListener("click", () => {
      document.getElementById("settingsForm").classList.toggle("hidden");
    });

    const syncSlider = (id, labelId) => {
      const el = document.getElementById(id);
      el.addEventListener("input", () => {
        document.getElementById(labelId).textContent = el.value;
      });
    };
    syncSlider("cfgRank", "rankVal");
    syncSlider("cfgMed", "medVal");
    syncSlider("cfgHigh", "highVal");
    syncSlider("cfgCrit", "critVal");
    syncSlider("cfgContam", "contamVal");

    document.getElementById("settingsForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      setLoading(true, "Re-running Low-Rank Poisson & Isolation Forest pipeline on JSON store...");
      showError("");
      try {
        await TxApi.recomputePipeline({
          rank: Number(document.getElementById("cfgRank").value),
          l2Reg: Number(document.getElementById("cfgL2").value),
          medThreshold: Number(document.getElementById("cfgMed").value),
          highThreshold: Number(document.getElementById("cfgHigh").value),
          criticalThreshold: Number(document.getElementById("cfgCrit").value),
          contamination: Number(document.getElementById("cfgContam").value),
        });
        await switchPage(activePage);
      } catch (err) {
        showError(`Pipeline recompute failed: ${err.message}`);
        setLoading(false);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    switchPage("overview");
  });
})();
