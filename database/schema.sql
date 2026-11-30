-- =============================================================================
-- Project TX-MGT-01: AI-Powered Retail Inventory Shrinkage Detection & Loss
-- Attribution System — PostgreSQL Relational Schema
-- =============================================================================

CREATE TABLE IF NOT EXISTS stores (
    store_id        VARCHAR(16) PRIMARY KEY,
    store_name      VARCHAR(120) NOT NULL,
    location        VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    product_id      VARCHAR(16) PRIMARY KEY,
    product_name    VARCHAR(150) NOT NULL,
    category        VARCHAR(80) NOT NULL,
    unit_cost       NUMERIC(10, 2) NOT NULL CHECK (unit_cost >= 0),
    selling_price   NUMERIC(10, 2) NOT NULL CHECK (selling_price >= 0),
    supplier_id     VARCHAR(16) NOT NULL
);

CREATE TABLE IF NOT EXISTS employee_shifts (
    shift_id        VARCHAR(16) PRIMARY KEY,
    shift_name      VARCHAR(40) NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory_records (
    transaction_id          VARCHAR(24) PRIMARY KEY,
    record_date             DATE NOT NULL,
    store_id                VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    product_id              VARCHAR(16) NOT NULL REFERENCES products(product_id),
    shift_id                VARCHAR(16) NOT NULL REFERENCES employee_shifts(shift_id),
    opening_stock           INTEGER NOT NULL CHECK (opening_stock >= 0),
    stock_received          INTEGER NOT NULL CHECK (stock_received >= 0),
    expected_closing_stock  INTEGER NOT NULL,
    physical_closing_stock  INTEGER NOT NULL CHECK (physical_closing_stock >= 0),
    expiry_date             DATE NOT NULL,
    damaged_quantity        INTEGER NOT NULL DEFAULT 0 CHECK (damaged_quantity >= 0),
    returned_quantity       INTEGER NOT NULL DEFAULT 0 CHECK (returned_quantity >= 0),
    inventory_discrepancy   INTEGER NOT NULL,
    estimated_financial_loss NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
    surplus_value           NUMERIC(12, 2) NOT NULL DEFAULT 0.00
);

CREATE TABLE IF NOT EXISTS sales_transactions (
    sale_id         BIGSERIAL PRIMARY KEY,
    transaction_id  VARCHAR(24) NOT NULL UNIQUE REFERENCES inventory_records(transaction_id) ON DELETE CASCADE,
    record_date     DATE NOT NULL,
    store_id        VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    product_id      VARCHAR(16) NOT NULL REFERENCES products(product_id),
    units_sold      INTEGER NOT NULL CHECK (units_sold >= 0),
    sales_revenue   NUMERIC(12, 2) NOT NULL DEFAULT 0.00
);

CREATE TABLE IF NOT EXISTS stock_adjustments (
    adjustment_id   BIGSERIAL PRIMARY KEY,
    transaction_id  VARCHAR(24) NOT NULL UNIQUE REFERENCES inventory_records(transaction_id) ON DELETE CASCADE,
    record_date     DATE NOT NULL,
    store_id        VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    product_id      VARCHAR(16) NOT NULL REFERENCES products(product_id),
    stock_adjustment INTEGER NOT NULL,
    adjustment_ratio NUMERIC(8, 4) NOT NULL DEFAULT 0.0000
);

CREATE TABLE IF NOT EXISTS anomaly_results (
    anomaly_id                  BIGSERIAL PRIMARY KEY,
    transaction_id              VARCHAR(24) NOT NULL UNIQUE REFERENCES inventory_records(transaction_id) ON DELETE CASCADE,
    store_id                    VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    product_id                  VARCHAR(16) NOT NULL REFERENCES products(product_id),
    observed_count              NUMERIC(10, 2) NOT NULL,
    expected_count              NUMERIC(10, 4) NOT NULL,
    prediction_difference       NUMERIC(10, 4) NOT NULL,
    poisson_deviance_residual   NUMERIC(10, 4) NOT NULL,
    anomaly_score               NUMERIC(10, 4) NOT NULL,
    anomaly_severity            VARCHAR(24) NOT NULL,
    is_anomaly_pred             BOOLEAN NOT NULL,
    discrepancy_direction       VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS loss_attribution (
    attribution_id      BIGSERIAL PRIMARY KEY,
    transaction_id      VARCHAR(24) NOT NULL UNIQUE REFERENCES inventory_records(transaction_id) ON DELETE CASCADE,
    store_id            VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    product_id          VARCHAR(16) NOT NULL REFERENCES products(product_id),
    shift_id            VARCHAR(16) NOT NULL REFERENCES employee_shifts(shift_id),
    attributed_cause    VARCHAR(64) NOT NULL,
    attribution_evidence TEXT NOT NULL
);

-- Indexes for analytical queries and dashboard filtering
CREATE INDEX IF NOT EXISTS idx_inv_date ON inventory_records(record_date);
CREATE INDEX IF NOT EXISTS idx_inv_store_product ON inventory_records(store_id, product_id);
CREATE INDEX IF NOT EXISTS idx_sales_store_date ON sales_transactions(store_id, record_date);
CREATE INDEX IF NOT EXISTS idx_adj_store_date ON stock_adjustments(store_id, record_date);
CREATE INDEX IF NOT EXISTS idx_anom_severity_score ON anomaly_results(anomaly_severity, anomaly_score DESC);
CREATE INDEX IF NOT EXISTS idx_anom_store_product ON anomaly_results(store_id, product_id);
CREATE INDEX IF NOT EXISTS idx_attr_cause ON loss_attribution(attributed_cause);
