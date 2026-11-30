/**
 * Frontend API Client for Express REST Endpoints (/api/*).
 */

window.TxApi = {
  async getJson(url) {
    const res = await fetch(url);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `HTTP ${res.status}`);
    }
    return res.json();
  },

  async postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `HTTP ${res.status}`);
    }
    return res.json();
  },

  getHealth() {
    return this.getJson("/api/health");
  },
  getOverview() {
    return this.getJson("/api/overview");
  },
  getAnomalies(params = {}) {
    const qs = new URLSearchParams(params).toString();
    return this.getJson(`/api/anomalies${qs ? `?${qs}` : ""}`);
  },
  getAttribution() {
    return this.getJson("/api/attribution");
  },
  getHighRisk() {
    return this.getJson("/api/high-risk");
  },
  getModelPerformance() {
    return this.getJson("/api/model-performance");
  },
  getRecommendations(priorityList = []) {
    const qs = priorityList.length ? `?priority=${encodeURIComponent(priorityList.join(","))}` : "";
    return this.getJson(`/api/recommendations${qs}`);
  },
  recomputePipeline(config) {
    return this.postJson("/api/pipeline/recompute", config);
  },
};
