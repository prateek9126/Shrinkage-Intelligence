/**
 * Plotly.js Visualization Helpers for TX-MGT-01 Dashboard.
 */

window.TxCharts = (() => {
  const RISK_COLORS = {
    Normal: "#64748b",
    "Low Risk": "#0284c7",
    "Medium Risk": "#d97706",
    "High Risk": "#ea580c",
    "Critical Risk": "#dc2626",
  };

  const CAUSE_COLORS = {
    "Spoilage / Expiry": "#d97706",
    "Unexplained Discrepancy": "#dc2626",
    "Stock Recording Error": "#7c3aed",
    Mislabeling: "#0284c7",
    Unknown: "#475569",
  };

  const baseLayout = (title, extra = {}) => ({
    title: { text: title, font: { size: 15, color: "#0f172a" } },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    font: { family: "Inter, Segoe UI, sans-serif", size: 12, color: "#1e293b" },
    margin: { l: 54, r: 24, t: 48, b: 48 },
    ...extra,
  });

  const cfg = { responsive: true, displayModeBar: true };

  function renderMonthlyTrend(elId, monthly) {
    Plotly.newPlot(
      elId,
      [{
        x: monthly.map((m) => m.year_month),
        y: monthly.map((m) => m.estimated_financial_loss),
        type: "scatter",
        mode: "lines+markers",
        line: { color: "#0f4c81", width: 3 },
        marker: { size: 8 },
        name: "Estimated Loss ($)",
      }],
      baseLayout("Monthly Inventory Loss Trend ($)", {
        xaxis: { title: "Month" },
        yaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderStoreComparison(elId, stores) {
    const sorted = stores.slice().sort((a, b) => a.estimated_financial_loss - b.estimated_financial_loss);
    Plotly.newPlot(
      elId,
      [{
        y: sorted.map((s) => s.store_name),
        x: sorted.map((s) => s.estimated_financial_loss),
        type: "bar",
        orientation: "h",
        marker: {
          color: sorted.map((s) => s.shrinkage_pct),
          colorscale: "YlOrRd",
          showscale: true,
          colorbar: { title: "Shrink %" },
        },
        text: sorted.map((s) => `${s.shrinkage_pct.toFixed(2)}%`),
        hovertemplate: "%{y}<br>Loss: $%{x:,.2f}<br>Shrinkage: %{text}<extra></extra>",
      }],
      baseLayout("Store-Wise Estimated Loss ($) & Shrinkage Rate (%)", {
        margin: { l: 175, r: 24, t: 48, b: 44 },
        xaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderCategoryShrinkage(elId, cats) {
    Plotly.newPlot(
      elId,
      [{
        x: cats.map((c) => c.category),
        y: cats.map((c) => c.estimated_financial_loss),
        type: "bar",
        marker: {
          color: cats.map((c) => c.shrinkage_pct),
          colorscale: "Blues",
          reversescale: true,
          showscale: true,
          colorbar: { title: "Shrink %" },
        },
      }],
      baseLayout("Category-Wise Shrinkage Loss ($)", {
        margin: { l: 56, r: 24, t: 48, b: 92 },
        xaxis: { tickangle: -25 },
        yaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderDiscrepancyDist(elId, hist) {
    Plotly.newPlot(
      elId,
      [
        {
          x: hist.missing.x,
          y: hist.missing.y,
          type: "bar",
          name: "Missing Stock (+ Discrepancy / Loss)",
          marker: { color: "#dc2626" },
        },
        {
          x: hist.surplus.x,
          y: hist.surplus.y,
          type: "bar",
          name: "Surplus / Overage (- Discrepancy)",
          marker: { color: "#0284c7" },
        },
      ],
      baseLayout("Non-Zero Inventory Discrepancy Distribution (Units)", {
        barmode: "overlay",
        legend: { orientation: "h", y: 1.12 },
        xaxis: { title: "Expected - Physical Closing Stock (Units)" },
        yaxis: { title: "Record Count" },
      }),
      cfg
    );
  }

  function renderCellScatter(elId, cells) {
    const severities = ["Normal", "Low Risk", "Medium Risk", "High Risk", "Critical Risk"];
    const traces = severities.map((sev) => {
      const sub = cells.filter((c) => c.anomaly_severity === sev);
      return {
        x: sub.map((c) => c.expected_count),
        y: sub.map((c) => c.observed_count),
        text: sub.map((c) => `${c.store_id} × ${c.product_name}<br>Deviance: ${c.poisson_deviance_residual}<br>Loss: $${c.estimated_financial_loss}`),
        mode: "markers",
        type: "scatter",
        name: sev,
        marker: { color: RISK_COLORS[sev], size: sev === "Critical Risk" ? 9 : 7, opacity: 0.85 },
      };
    });
    const maxVal = Math.max(
      ...cells.map((c) => Math.max(c.expected_count, c.observed_count)),
      10
    );
    traces.push({
      x: [0, maxVal],
      y: [0, maxVal],
      mode: "lines",
      name: "Expected = Observed",
      line: { dash: "dash", color: "#475569", width: 1.5 },
    });
    Plotly.newPlot(
      elId,
      traces,
      baseLayout("Cross-Sectional Store × SKU Matrix: Expected vs. Observed", {
        xaxis: { title: "Low-Rank Poisson Expected Count" },
        yaxis: { title: "Observed Missing Units" },
        legend: { orientation: "h", y: 1.13 },
      }),
      cfg
    );
  }

  function renderRecordScatter(elId, records) {
    const severities = ["Normal", "Low Risk", "Medium Risk", "High Risk", "Critical Risk"];
    const traces = severities
      .map((sev) => {
        const sub = records.filter((r) => r.anomaly_severity === sev);
        if (!sub.length) return null;
        return {
          x: sub.map((r) => r.expected_count),
          y: sub.map((r) => r.observed_count),
          text: sub.map((r) => `${r.transaction_id} (${r.date})<br>${r.store_id} × ${r.product_name}<br>Cause: ${r.attributed_cause}`),
          mode: "markers",
          type: "scatter",
          name: sev,
          marker: { color: RISK_COLORS[sev], size: 7, opacity: 0.82 },
        };
      })
      .filter(Boolean);
    Plotly.newPlot(
      elId,
      traces,
      baseLayout("Top Filtered Daily Records: Expected vs. Observed", {
        xaxis: { title: "Expected Daily Poisson Rate" },
        yaxis: { title: "Observed Discrepancy Count" },
        legend: { orientation: "h", y: 1.13 },
      }),
      cfg
    );
  }

  function renderHeatmap(elId, heatmap) {
    Plotly.newPlot(
      elId,
      [{
        z: heatmap.values,
        x: heatmap.catNames,
        y: heatmap.storeNames,
        type: "heatmap",
        colorscale: "YlOrRd",
        text: heatmap.values.map((row) => row.map((v) => `$${Math.round(v).toLocaleString()}`)),
        texttemplate: "%{text}",
        hovertemplate: "%{y} × %{x}<br>Estimated Loss: $%{z:,.2f}<extra></extra>",
        colorbar: { title: "Loss ($)" },
      }],
      baseLayout("Interactive Store × Category Estimated Inventory Loss ($)", {
        margin: { l: 185, r: 24, t: 48, b: 96 },
        xaxis: { tickangle: -25 },
      }),
      cfg
    );
  }

  function renderStoreShrinkRank(elId, stores) {
    Plotly.newPlot(
      elId,
      [{
        x: stores.map((s) => s.store_name),
        y: stores.map((s) => s.shrinkage_pct),
        type: "bar",
        marker: { color: stores.map((s) => s.estimated_financial_loss), colorscale: "OrRd", showscale: true, colorbar: { title: "Loss ($)" } },
      }],
      baseLayout("Stores Ranked by Shrinkage Percentage (%)", {
        margin: { l: 56, r: 24, t: 48, b: 100 },
        xaxis: { tickangle: -25 },
        yaxis: { title: "Shrinkage %" },
      }),
      cfg
    );
  }

  function renderTopProducts(elId, prods) {
    const top20 = prods.slice(0, 20).reverse();
    Plotly.newPlot(
      elId,
      [{
        y: top20.map((p) => p.product_name),
        x: top20.map((p) => p.estimated_financial_loss),
        type: "bar",
        orientation: "h",
        marker: { color: "#0f4c81" },
        text: top20.map((p) => p.category),
        hovertemplate: "%{y} (%{text})<br>Loss: $%{x:,.2f}<extra></extra>",
      }],
      baseLayout("Top 20 Products by Estimated Financial Loss ($)", {
        margin: { l: 210, r: 24, t: 48, b: 44 },
        xaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderCategoryAttribution(shareId, rateId, cats) {
    Plotly.newPlot(
      shareId,
      [{
        labels: cats.map((c) => c.category),
        values: cats.map((c) => c.estimated_financial_loss),
        type: "pie",
        hole: 0.42,
      }],
      baseLayout("Share of Total Estimated Shrinkage Loss ($)"),
      cfg
    );
    const byRate = cats.slice().sort((a, b) => b.shrinkage_pct - a.shrinkage_pct);
    Plotly.newPlot(
      rateId,
      [{
        x: byRate.map((c) => c.category),
        y: byRate.map((c) => c.shrinkage_pct),
        type: "bar",
        marker: { color: byRate.map((c) => c.detected_anomalies), colorscale: "Blues", reversescale: true, showscale: true },
      }],
      baseLayout("Shrinkage Rate (%) by Category", {
        margin: { l: 56, r: 24, t: 48, b: 92 },
        xaxis: { tickangle: -25 },
        yaxis: { title: "Shrinkage %" },
      }),
      cfg
    );
  }

  function renderTimeCharts(dailyId, weeklyId, timeAttr) {
    const daily = timeAttr.daily;
    const unusual = daily.filter((d) => d.is_unusual_window);
    const traces = [{
      x: daily.map((d) => d.date),
      y: daily.map((d) => d.estimated_financial_loss),
      type: "scatter",
      mode: "lines",
      name: "Daily Loss ($)",
      line: { color: "#0f4c81", width: 2 },
    }];
    if (unusual.length) {
      traces.push({
        x: unusual.map((d) => d.date),
        y: unusual.map((d) => d.estimated_financial_loss),
        type: "scatter",
        mode: "markers",
        name: "Unusual Window (Z ≥ 2.0)",
        marker: { color: "#dc2626", size: 9, symbol: "diamond" },
      });
    }
    Plotly.newPlot(
      dailyId,
      traces,
      baseLayout("Daily Estimated Loss ($) with Unusual Time Windows (Z ≥ 2.0)", {
        yaxis: { title: "Daily Loss ($)" },
        legend: { orientation: "h", y: 1.12 },
      }),
      cfg
    );

    const weekly = timeAttr.weekly;
    Plotly.newPlot(
      weeklyId,
      [{
        x: weekly.map((w) => w.year_week),
        y: weekly.map((w) => w.detected_anomalies),
        type: "bar",
        marker: { color: weekly.map((w) => w.estimated_financial_loss), colorscale: "YlOrRd", showscale: true },
      }],
      baseLayout("Weekly Detected Anomalies & Financial Exposure", {
        margin: { l: 56, r: 24, t: 48, b: 78 },
        xaxis: { tickangle: -35 },
        yaxis: { title: "Detected Anomalies" },
      }),
      cfg
    );
  }

  function renderShiftCharts(rateId, lossId, shifts) {
    Plotly.newPlot(
      rateId,
      [{
        x: shifts.map((s) => s.shift_name),
        y: shifts.map((s) => s.unexplained_rate_pct),
        type: "bar",
        marker: { color: ["#dc2626", "#d97706", "#0284c7"] },
      }],
      baseLayout("Unexplained Discrepancy Rate (%) by Shift", { yaxis: { title: "Rate (%)" } }),
      cfg
    );
    Plotly.newPlot(
      lossId,
      [{
        x: shifts.map((s) => s.shift_name),
        y: shifts.map((s) => s.estimated_financial_loss),
        type: "bar",
        marker: { color: "#0f4c81" },
      }],
      baseLayout("Estimated Financial Loss ($) by Shift", { yaxis: { title: "Estimated Loss ($)" } }),
      cfg
    );
  }

  function renderCauseChart(elId, causes) {
    const filtered = causes.filter((c) => c.attributed_cause !== "Normal Variation");
    Plotly.newPlot(
      elId,
      [{
        x: filtered.map((c) => c.attributed_cause),
        y: filtered.map((c) => c.estimated_financial_loss),
        type: "bar",
        marker: { color: filtered.map((c) => CAUSE_COLORS[c.attributed_cause] || "#475569") },
      }],
      baseLayout("Estimated Financial Loss ($) by Attributed Operational Cause", {
        yaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderHighRiskCharts(freqId, expId, highRisk) {
    const freq = highRisk.frequentlyAffectedProducts.slice().reverse();
    Plotly.newPlot(
      freqId,
      [{
        y: freq.map((p) => p.product_name),
        x: freq.map((p) => p.detected_anomalies),
        type: "bar",
        orientation: "h",
        marker: { color: freq.map((p) => p.estimated_financial_loss), colorscale: "Reds", showscale: true },
      }],
      baseLayout("Top 15 Frequently Affected Products (Anomalies & Loss $)", {
        margin: { l: 210, r: 24, t: 48, b: 44 },
        xaxis: { title: "Detected Anomaly Events" },
      }),
      cfg
    );

    const exp = highRisk.expiringByCategory;
    Plotly.newPlot(
      expId,
      [{
        x: exp.map((c) => c.category),
        y: exp.map((c) => c.near_expiry_loss),
        type: "bar",
        marker: { color: exp.map((c) => c.near_expiry_units), colorscale: "Oranges", reversescale: true, showscale: true },
      }],
      baseLayout("Near-Expiry & Expired Inventory Exposure ($)", {
        margin: { l: 56, r: 24, t: 48, b: 96 },
        xaxis: { tickangle: -25 },
        yaxis: { title: "Estimated Loss ($)" },
      }),
      cfg
    );
  }

  function renderModelPerfCharts(barsId, rocId, cmPoisId, cmIfId, evaluation) {
    const comp = evaluation.comparison;
    const metrics = ["precision", "recall", "f1_score", "roc_auc"];
    const traces = comp.map((m) => ({
      x: metrics.map((k) => k.toUpperCase()),
      y: metrics.map((k) => m[k]),
      type: "bar",
      name: m.model,
    }));
    Plotly.newPlot(
      barsId,
      traces,
      baseLayout("Model Comparison: Precision, Recall, F1 & ROC-AUC", {
        barmode: "group",
        yaxis: { range: [0, 1.08], title: "Score" },
        legend: { orientation: "h", y: 1.13 },
      }),
      cfg
    );

    const rocColors = { "Low-Rank Poisson": "#0f4c81", "Isolation Forest": "#ea580c", "Rule-Based Threshold": "#475569" };
    const rocTraces = evaluation.rocCurves.map((rc) => ({
      x: rc.fpr,
      y: rc.tpr,
      mode: "lines",
      name: rc.model,
      line: { color: rocColors[rc.model] || "#0284c7", width: 2.5 },
    }));
    rocTraces.push({
      x: [0, 1],
      y: [0, 1],
      mode: "lines",
      name: "Random Baseline",
      line: { dash: "dash", color: "#94a3b8" },
    });
    Plotly.newPlot(
      rocId,
      rocTraces,
      baseLayout("ROC Curve Comparison", {
        xaxis: { title: "False Positive Rate" },
        yaxis: { title: "True Positive Rate (Recall)" },
        legend: { orientation: "h", y: 1.13 },
      }),
      cfg
    );

    const plotCm = (elId, row, title) => {
      const z = [[row.true_negatives, row.false_positives], [row.false_negatives, row.true_positives]];
      Plotly.newPlot(
        elId,
        [{
          z,
          x: ["Predicted Normal", "Predicted Anomaly"],
          y: ["Actual Normal", "Actual Anomaly"],
          type: "heatmap",
          colorscale: "Blues",
          reversescale: true,
          text: z.map((r) => r.map((v) => v.toLocaleString())),
          texttemplate: "%{text}",
          showscale: false,
        }],
        baseLayout(title, { margin: { l: 120, r: 24, t: 48, b: 48 } }),
        cfg
      );
    };

    const pois = comp.find((m) => m.model === "Low-Rank Poisson");
    const ifor = comp.find((m) => m.model === "Isolation Forest");
    if (pois) plotCm(cmPoisId, pois, "Low-Rank Poisson Confusion Matrix");
    if (ifor) plotCm(cmIfId, ifor, "Isolation Forest Confusion Matrix");
  }

  return {
    renderMonthlyTrend,
    renderStoreComparison,
    renderCategoryShrinkage,
    renderDiscrepancyDist,
    renderCellScatter,
    renderRecordScatter,
    renderHeatmap,
    renderStoreShrinkRank,
    renderTopProducts,
    renderCategoryAttribution,
    renderTimeCharts,
    renderShiftCharts,
    renderCauseChart,
    renderHighRiskCharts,
    renderModelPerfCharts,
  };
})();
