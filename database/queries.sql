-- =============================================================================
-- Sample Analytical SQL Queries — Project TX-MGT-01
-- =============================================================================

-- 1. Store-wise Shrinkage Ranking & Financial Loss Summary
SELECT
    s.store_id,
    s.store_name,
    s.location,
    SUM(ir.opening_stock + ir.stock_received) AS total_available_units,
    SUM(GREATEST(ir.inventory_discrepancy, 0)) AS missing_units,
    ROUND(
        SUM(GREATEST(ir.inventory_discrepancy, 0))::NUMERIC
        / NULLIF(SUM(ir.opening_stock + ir.stock_received), 0) * 100.0,
        3
    ) AS shrinkage_pct,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS total_estimated_loss,
    ROUND(SUM(ir.surplus_value), 2) AS total_surplus_value
FROM inventory_records ir
JOIN stores s ON ir.store_id = s.store_id
GROUP BY s.store_id, s.store_name, s.location
ORDER BY shrinkage_pct DESC;

-- 2. Top 20 High-Risk Store x SKU Combinations by Mean Anomaly Score & Loss
SELECT
    ar.store_id,
    s.store_name,
    ar.product_id,
    p.product_name,
    p.category,
    COUNT(*) FILTER (WHERE ar.is_anomaly_pred) AS anomaly_events,
    ROUND(AVG(ar.anomaly_score), 3) AS avg_anomaly_score,
    ROUND(MAX(ar.poisson_deviance_residual), 3) AS peak_deviance_residual,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS total_estimated_loss
FROM anomaly_results ar
JOIN inventory_records ir ON ar.transaction_id = ir.transaction_id
JOIN stores s ON ar.store_id = s.store_id
JOIN products p ON ar.product_id = p.product_id
GROUP BY ar.store_id, s.store_name, ar.product_id, p.product_name, p.category
HAVING COUNT(*) FILTER (WHERE ar.is_anomaly_pred) > 0
ORDER BY total_estimated_loss DESC
LIMIT 20;

-- 3. Monthly Loss Trend & Anomaly Count
SELECT
    DATE_TRUNC('month', ir.record_date)::DATE AS month_start,
    COUNT(*) AS record_count,
    COUNT(*) FILTER (WHERE ar.is_anomaly_pred) AS detected_anomalies,
    SUM(GREATEST(ir.inventory_discrepancy, 0)) AS missing_units,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS estimated_loss
FROM inventory_records ir
JOIN anomaly_results ar ON ir.transaction_id = ar.transaction_id
GROUP BY DATE_TRUNC('month', ir.record_date)
ORDER BY month_start;

-- 4. Potential Operational Cause Attribution Breakdown
SELECT
    la.attributed_cause,
    COUNT(*) AS record_count,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS estimated_loss,
    ROUND(SUM(ir.surplus_value), 2) AS surplus_value
FROM loss_attribution la
JOIN inventory_records ir ON la.transaction_id = ir.transaction_id
GROUP BY la.attributed_cause
ORDER BY estimated_loss DESC;

-- 5. Shift-level Operational Timing Analysis (Not Individual Misconduct Evidence)
SELECT
    es.shift_id,
    es.shift_name,
    COUNT(*) AS total_records,
    COUNT(*) FILTER (WHERE ar.is_anomaly_pred) AS detected_anomalies,
    COUNT(*) FILTER (WHERE la.attributed_cause = 'Unexplained Discrepancy') AS unexplained_events,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS estimated_loss
FROM inventory_records ir
JOIN employee_shifts es ON ir.shift_id = es.shift_id
JOIN anomaly_results ar ON ir.transaction_id = ar.transaction_id
JOIN loss_attribution la ON ir.transaction_id = la.transaction_id
GROUP BY es.shift_id, es.shift_name
ORDER BY unexplained_events DESC;

-- 6. Category x Store Loss Matrix
SELECT
    s.store_name,
    p.category,
    ROUND(SUM(ir.estimated_financial_loss), 2) AS estimated_loss
FROM inventory_records ir
JOIN stores s ON ir.store_id = s.store_id
JOIN products p ON ir.product_id = p.product_id
GROUP BY s.store_name, p.category
ORDER BY s.store_name, estimated_loss DESC;
