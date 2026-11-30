"""
Phase 1: Reproducible Synthetic Retail Inventory Dataset Generator & Validator.

Generates a 6-month multi-store, multi-SKU grocery & FMCG dataset with realistic
replenishment dynamics, low-rank cross-sectional baseline variation, and
seven operational inventory scenarios (normal movement, unexplained missing
inventory, spoilage/expiry, mislabeling, incorrect stock adjustments, unusual
movements, and sudden demand spikes).

Note: Ground-truth scenario labels (`scenario_label`, `is_anomaly_gt`) are
synthetic labels for prototype evaluation only and do not represent evidence
of employee misconduct.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATASET_PATH, SCENARIO_LABELS


STORES_CATALOG: List[Dict[str, object]] = [
    {"store_id": "STR-001", "store_name": "Manhattan Midtown Flagship", "location": "New York, NY", "format": "Urban Flagship", "volume_factor": 1.45, "shrink_factor": 1.15},
    {"store_id": "STR-002", "store_name": "Brooklyn Park Slope Market", "location": "Brooklyn, NY", "format": "Urban Supermarket", "volume_factor": 1.15, "shrink_factor": 1.00},
    {"store_id": "STR-003", "store_name": "Jersey City Express", "location": "Jersey City, NJ", "format": "Express Urban", "volume_factor": 0.85, "shrink_factor": 1.55},
    {"store_id": "STR-004", "store_name": "Boston Back Bay Grocer", "location": "Boston, MA", "format": "Urban Supermarket", "volume_factor": 1.10, "shrink_factor": 0.90},
    {"store_id": "STR-005", "store_name": "Philadelphia Suburban Hub", "location": "Philadelphia, PA", "format": "Suburban Superstore", "volume_factor": 1.30, "shrink_factor": 0.85},
    {"store_id": "STR-006", "store_name": "Chicago Loop Fresh", "location": "Chicago, IL", "format": "Express Urban", "volume_factor": 0.95, "shrink_factor": 1.50},
    {"store_id": "STR-007", "store_name": "Austin Domain Superstore", "location": "Austin, TX", "format": "Suburban Superstore", "volume_factor": 1.25, "shrink_factor": 0.80},
    {"store_id": "STR-008", "store_name": "Seattle Pike Provisions", "location": "Seattle, WA", "format": "Urban Supermarket", "volume_factor": 1.05, "shrink_factor": 1.05},
    {"store_id": "STR-009", "store_name": "San Diego Coastal Market", "location": "San Diego, CA", "format": "Suburban Superstore", "volume_factor": 0.90, "shrink_factor": 0.95},
    {"store_id": "STR-010", "store_name": "Denver Mile High Mart", "location": "Denver, CO", "format": "Regional Hyper", "volume_factor": 1.20, "shrink_factor": 0.90},
    {"store_id": "STR-011", "store_name": "Atlanta Midtown Corner", "location": "Atlanta, GA", "format": "Express Urban", "volume_factor": 0.88, "shrink_factor": 1.45},
    {"store_id": "STR-012", "store_name": "Miami Brickell Fresh", "location": "Miami, FL", "format": "Urban Flagship", "volume_factor": 1.35, "shrink_factor": 1.20},
]

CATEGORY_SPECS: Dict[str, Dict[str, object]] = {
    "Dairy & Chilled": {
        "products": [
            "Whole Milk 1L", "Greek Yogurt 500g", "Cheddar Block 250g", "Salted Butter 200g",
            "Almond Milk Unsweetened 1L", "Paneer Fresh 200g", "Cream Cheese 225g",
            "Probiotic Kefir 750ml", "Mozzarella Shredded 200g", "Heavy Whipping Cream 500ml",
        ],
        "cost_range": (1.60, 5.20),
        "shelf_life": (10, 24),
        "base_demand": (14, 34),
        "perishable": True,
        "portability": 0.35,
    },
    "Fresh Produce": {
        "products": [
            "Organic Bananas 1kg", "Honeycrisp Apples 1kg", "Hass Avocados 4pk",
            "Baby Spinach 250g", "Vine Tomatoes 500g", "Blueberries 170g",
            "Romaine Hearts 3pk", "Red Bell Peppers 3pk", "Seedless Grapes 750g", "Fresh Strawberries 400g",
        ],
        "cost_range": (1.20, 4.80),
        "shelf_life": (4, 9),
        "base_demand": (16, 40),
        "perishable": True,
        "portability": 0.25,
    },
    "Bakery": {
        "products": [
            "Sourdough Loaf 600g", "Whole Wheat Bread 500g", "Butter Croissants 4pk",
            "Multigrain Bagels 6pk", "Brioche Buns 6pk", "Artisan Baguette 300g",
            "Blueberry Muffins 4pk", "Cinnamon Rolls 4pk", "Focaccia Rosemary 400g", "Pita Pockets 6pk",
        ],
        "cost_range": (1.40, 4.50),
        "shelf_life": (3, 7),
        "base_demand": (10, 28),
        "perishable": True,
        "portability": 0.20,
    },
    "Beverages": {
        "products": [
            "Sparkling Mineral Water 6pk", "Cold Brew Coffee 1L", "Orange Juice 100% 1L",
            "Cola Classic 6pk", "Cola Zero Sugar 6pk", "Green Tea Honey 500ml",
            "Electrolyte Hydration 750ml", "Oat Barista Blend 1L", "Craft Kombucha 473ml", "Energy Drink 4pk",
        ],
        "cost_range": (1.50, 7.50),
        "shelf_life": (90, 300),
        "base_demand": (15, 38),
        "perishable": False,
        "portability": 0.65,
    },
    "Packaged Food": {
        "products": [
            "Extra Virgin Olive Oil 750ml", "Basmati Rice 2kg", "Artisan Pasta Penne 500g",
            "Marinara Sauce Jar 680g", "Rolled Oats 1kg", "Peanut Butter Creamy 500g",
            "Organic Quinoa 750g", "Canned Chickpeas 400g", "Chicken Broth Carton 1L", "Maple Syrup Pure 375ml",
        ],
        "cost_range": (1.80, 11.50),
        "shelf_life": (180, 540),
        "base_demand": (8, 22),
        "perishable": False,
        "portability": 0.45,
    },
    "Snacks & Confectionery": {
        "products": [
            "Sea Salt Kettle Chips 200g", "Dark Chocolate 70% 100g", "Roasted Almonds 250g",
            "Protein Energy Bar 5pk", "Trail Mix Berry Nut 300g", "Pretzel Crisps 200g",
            "Artisan Popcorn 150g", "Gummy Fruit Bites 180g", "Cashew Butter Cups 120g", "Cheese Crackers 220g",
        ],
        "cost_range": (1.50, 6.80),
        "shelf_life": (120, 360),
        "base_demand": (12, 32),
        "perishable": False,
        "portability": 0.80,
    },
    "Meat & Seafood": {
        "products": [
            "Chicken Breast Fillets 500g", "Atlantic Salmon Fillet 400g", "Lean Ground Beef 500g",
            "Turkey Bacon 340g", "Wild Shrimp Peeled 400g", "Pork Tenderloin 500g",
            "Grass-Fed Ribeye 350g", "Smoked Salmon Slices 200g", "Chicken Thighs Boneless 600g", "Cod Fillets 400g",
        ],
        "cost_range": (4.50, 14.50),
        "shelf_life": (4, 8),
        "base_demand": (7, 20),
        "perishable": True,
        "portability": 0.85,
    },
    "Frozen Foods": {
        "products": [
            "Margherita Stone Pizza 420g", "Vanilla Bean Ice Cream 500ml", "Mixed Berry Medley 600g",
            "Vegetable Dumplings 400g", "Crispy Chicken Tenders 500g", "Edamame Shelled 450g",
            "Frozen Sweet Corn 500g", "Gelato Salted Caramel 473ml", "Veggie Burger Patties 4pk", "Garlic Shrimp Skillet 450g",
        ],
        "cost_range": (2.20, 7.80),
        "shelf_life": (180, 365),
        "base_demand": (8, 20),
        "perishable": False,
        "portability": 0.30,
    },
    "Personal Care": {
        "products": [
            "Hydrating Facial Cleanser 200ml", "Electric Toothbrush Heads 4pk", "Anti-Dandruff Shampoo 400ml",
            "Vitamin C Serum 30ml", "Deodorant Stick 75g", "Body Lotion Shea 400ml",
            "Razor Cartridges 4pk", "SPF 50 Mineral Sunscreen 150ml", "Whitening Toothpaste 120g", "Lip Balm Trio 3pk",
        ],
        "cost_range": (2.80, 16.50),
        "shelf_life": (365, 730),
        "base_demand": (5, 16),
        "perishable": False,
        "portability": 0.95,
    },
    "Household & FMCG": {
        "products": [
            "Liquid Laundry Detergent Fresh 1.5L", "Liquid Laundry Detergent Sensitive 1.5L",
            "Dishwasher Pods 32ct", "Paper Towels Ultra 6pk", "Bath Tissue 12pk",
            "All-Purpose Cleaner Spray 750ml", "Heavy Duty Trash Bags 40ct", "Dish Soap Lemon 650ml",
            "Disinfecting Wipes 75ct", "Aluminum Foil Heavy 15m",
        ],
        "cost_range": (2.10, 12.00),
        "shelf_life": (365, 900),
        "base_demand": (6, 18),
        "perishable": False,
        "portability": 0.40,
    },
}

SHIFTS = [
    ("SHF-01", "Morning"),
    ("SHF-02", "Afternoon"),
    ("SHF-03", "Night"),
]


def build_product_catalog(rng: np.random.Generator) -> pd.DataFrame:
    """Create the 100-SKU product master table across 10 retail categories."""
    rows = []
    sku_idx = 1
    for cat_idx, (category, spec) in enumerate(CATEGORY_SPECS.items()):
        c_low, c_high = spec["cost_range"]
        s_low, s_high = spec["shelf_life"]
        d_low, d_high = spec["base_demand"]
        for prod_offset, prod_name in enumerate(spec["products"]):
            unit_cost = round(float(rng.uniform(c_low, c_high)), 2)
            margin = float(rng.uniform(0.24, 0.46))
            selling_price = round(unit_cost * (1.0 + margin), 2)
            shelf_life = int(rng.integers(s_low, s_high + 1))
            base_demand = float(rng.uniform(d_low, d_high))
            supplier_num = (cat_idx * 2) + (prod_offset % 2) + 1
            rows.append(
                {
                    "product_id": f"SKU-{sku_idx:03d}",
                    "product_name": prod_name,
                    "category": category,
                    "unit_cost": unit_cost,
                    "selling_price": selling_price,
                    "supplier_id": f"SUP-{supplier_num:02d}",
                    "shelf_life_days": shelf_life,
                    "base_demand": base_demand,
                    "perishable": bool(spec["perishable"]),
                    "portability": float(spec["portability"]),
                }
            )
            sku_idx += 1
    return pd.DataFrame(rows)


def generate_retail_inventory_dataset(
    num_days: int = 180,
    start_date: str = "2026-04-01",
    seed: int = 42,
    output_path: Path | str | None = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """
    Generate a reproducible 6-month multi-store grocery & FMCG inventory dataset.

    Parameters
    ----------
    num_days : int
        Number of daily observation periods (default 180 days ~ 6 months).
    start_date : str
        ISO start date for the observation window.
    seed : int
        Random seed for full reproducibility.
    output_path : Path | str | None
        Optional CSV output file path. If provided, writes the dataset to CSV.

    Returns
    -------
    pd.DataFrame
        Generated retail inventory and transaction dataframe.
    """
    rng = np.random.default_rng(seed)

    stores_df = pd.DataFrame(STORES_CATALOG)
    products_df = build_product_catalog(rng)

    n_stores = len(stores_df)
    n_skus = len(products_df)
    dates = pd.date_range(start=start_date, periods=num_days, freq="D")

    # Latent rank-3 store and SKU factors for realistic cross-sectional variation
    store_factors = rng.normal(0.0, 0.22, size=(n_stores, 3))
    sku_factors = rng.normal(0.0, 0.25, size=(n_skus, 3))
    latent_affinity = store_factors @ sku_factors.T  # shape (n_stores, n_skus)

    # Low-rank baseline daily discrepancy rate lambda_0[i, j]
    # High-velocity produce/dairy items naturally exhibit higher daily counting noise
    # than slow-moving high-value personal care items.
    store_shrink = np.log(stores_df["shrink_factor"].to_numpy())[:, None]
    sku_shrink = (
        0.35 * products_df["perishable"].astype(float).to_numpy()
        + 0.15 * products_df["portability"].to_numpy()
        + 0.65 * np.log1p(products_df["base_demand"].to_numpy() / 12.0)
    )[None, :]
    baseline_daily_rate = np.exp(-2.65 + store_shrink + sku_shrink + 0.35 * latent_affinity)
    baseline_daily_rate = np.clip(baseline_daily_rate, 0.015, 0.90)

    # Identify high-risk theft pockets (store, sku) for persistent/episodic unexplained loss
    high_risk_stores = {2, 5, 10, 0, 11}  # STR-003, STR-006, STR-011, STR-001, STR-012
    portable_skus = np.where(
        (products_df["portability"].to_numpy() >= 0.65)
        & (products_df["unit_cost"].to_numpy() >= 3.2)
    )[0]
    theft_pockets = set()
    for s_idx in high_risk_stores:
        chosen = rng.choice(portable_skus, size=min(8, len(portable_skus)), replace=False)
        for p_idx in chosen:
            theft_pockets.add((int(s_idx), int(p_idx)))

    # Identify mislabeling pairs (adjacent SKUs in same category)
    mislabel_pairs: List[Tuple[int, int]] = [
        (33, 34),  # Cola Classic vs Cola Zero Sugar
        (90, 91),  # Laundry Detergent Fresh vs Sensitive
        (0, 4),    # Whole Milk vs Almond Milk
        (60, 62),  # Chicken Breast vs Ground Beef
        (10, 11),  # Organic Bananas vs Honeycrisp Apples
        (50, 55),  # Sea Salt Kettle Chips vs Pretzel Crisps
    ]
    mislabel_events: Dict[Tuple[int, int, int], int] = {}
    eligible_start = min(10, max(1, num_days // 3))
    eligible_end = max(eligible_start + 1, num_days - 2)
    eligible_days = np.arange(eligible_start, eligible_end)
    for s_idx in range(n_stores):
        for p_a, p_b in mislabel_pairs:
            if rng.random() < 0.65 and len(eligible_days) > 0:
                n_ev = min(len(eligible_days), int(rng.integers(3, 7)))
                event_days = rng.choice(eligible_days, size=n_ev, replace=False)
                for d_idx in event_days:
                    qty = int(rng.integers(4, 13))
                    mislabel_events[(s_idx, p_a, int(d_idx))] = qty
                    mislabel_events[(s_idx, p_b, int(d_idx))] = -qty

    # Pre-allocate arrays of shape (n_stores, n_skus, num_days)
    opening_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    received_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    sold_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    adj_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    expected_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    physical_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    damaged_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    returned_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)
    shift_idx_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int8)
    days_to_expiry_arr = np.zeros((n_stores, n_skus, num_days), dtype=np.int32)

    scenario_arr = np.full((n_stores, n_skus, num_days), "Normal variation", dtype=object)
    detail_arr = np.full((n_stores, n_skus, num_days), "Normal inventory movement", dtype=object)

    # Demand spike windows (Scenario 7: Sudden changes in demand - normal accuracy!)
    spike_windows: set[Tuple[int, int]] = set()
    spike_start = min(7, max(1, num_days // 4))
    spike_end = max(spike_start + 1, num_days - 2)
    spike_pool = np.arange(spike_start, spike_end)
    for s_idx in range(n_stores):
        if len(spike_pool) > 0:
            n_sp = min(len(spike_pool), 10)
            spike_days = rng.choice(spike_pool, size=n_sp, replace=False)
            for d_idx in spike_days:
                spike_windows.add((s_idx, int(d_idx)))

    # Simulate day-by-day inventory continuity across each store-SKU pair
    store_vol = stores_df["volume_factor"].to_numpy()[:, None]
    sku_dem = products_df["base_demand"].to_numpy()[None, :]
    shelf_lives = products_df["shelf_life_days"].to_numpy()
    perishable_mask = products_df["perishable"].to_numpy()

    base_dem_matrix = store_vol * sku_dem * np.exp(0.15 * latent_affinity)
    current_stock = np.clip((base_dem_matrix * rng.uniform(3.5, 5.5, size=(n_stores, n_skus))).astype(np.int32), 12, 350)
    batch_expiry_rem = np.tile(shelf_lives[None, :], (n_stores, 1)).astype(np.int32)
    # Stagger initial remaining shelf life realistically
    for p_idx in range(n_skus):
        sl = int(shelf_lives[p_idx])
        batch_expiry_rem[:, p_idx] = rng.integers(max(2, sl // 3), sl + 1, size=n_stores)

    day_of_week = dates.dayofweek.to_numpy()
    weekend_mult = np.where(day_of_week >= 4, 1.22, 0.94)

    for t in range(num_days):
        opening_arr[:, :, t] = current_stock

        # Check reorder trigger
        reorder_threshold = np.maximum(8, (base_dem_matrix * 2.3).astype(np.int32))
        needs_reorder = current_stock < reorder_threshold
        replenish_qty = np.where(
            needs_reorder,
            np.maximum(10, (base_dem_matrix * rng.uniform(4.0, 6.0, size=(n_stores, n_skus))).astype(np.int32)),
            0,
        )
        received_arr[:, :, t] = replenish_qty

        # Reset batch expiry when fresh shipment arrives (weighted or new lot)
        for s_idx in range(n_stores):
            for p_idx in range(n_skus):
                if replenish_qty[s_idx, p_idx] > 0:
                    batch_expiry_rem[s_idx, p_idx] = int(shelf_lives[p_idx])
                else:
                    batch_expiry_rem[s_idx, p_idx] = max(-2, int(batch_expiry_rem[s_idx, p_idx]) - 1)

        days_to_expiry_arr[:, :, t] = batch_expiry_rem

        # Demand rate for day t (with Scenario 7 demand spikes)
        demand_mult = np.full((n_stores, n_skus), weekend_mult[t], dtype=np.float64)
        spike_mask_today = np.zeros((n_stores, n_skus), dtype=bool)
        for s_idx in range(n_stores):
            if (s_idx, t) in spike_windows:
                promo_skus = rng.choice(n_skus, size=12, replace=False)
                demand_mult[s_idx, promo_skus] *= rng.uniform(2.3, 3.6, size=12)
                spike_mask_today[s_idx, promo_skus] = True

        # Ensure sufficient stock before sales on spike days (emergency replenishment)
        available = current_stock + replenish_qty
        raw_demand = rng.poisson(np.clip(base_dem_matrix * demand_mult, 0.5, 180.0))
        extra_replenish = np.where(
            spike_mask_today & (raw_demand > available),
            (raw_demand - available) + 12,
            0,
        )
        replenish_qty = replenish_qty + extra_replenish
        received_arr[:, :, t] = replenish_qty
        available = current_stock + replenish_qty

        sold = np.minimum(available, raw_demand)
        sold_arr[:, :, t] = sold

        # Legitimate returns (0-3 units occasionally)
        returns = rng.binomial(n=np.minimum(sold, 4), p=0.025)
        returned_arr[:, :, t] = returns

        # Legitimate minor damage properly recorded in stock_adjustment
        legit_damage = np.where(
            rng.random((n_stores, n_skus)) < (0.04 + 0.05 * perishable_mask[None, :]),
            rng.integers(1, 3, size=(n_stores, n_skus)),
            0,
        )
        legit_damage = np.minimum(legit_damage, np.maximum(0, available - sold))

        # Baseline recorded adjustments match legitimate damage
        adj = legit_damage.copy()

        # Baseline small Poisson counting noise (mostly 0, occasionally 1-2)
        normal_noise = rng.poisson(baseline_daily_rate)
        # Small positive or occasional negative -1 counting variance
        neg_flip = (normal_noise > 0) & (rng.random((n_stores, n_skus)) < 0.22)
        discrepancy = np.where(neg_flip, -np.minimum(normal_noise, 1), normal_noise)

        # Assign shifts (weighted toward Morning/Afternoon for normal ops)
        shifts = rng.choice([0, 1, 2], size=(n_stores, n_skus), p=[0.42, 0.38, 0.20])
        shift_idx_arr[:, :, t] = shifts

        # Mark Scenario 7 demand spikes cleanly as Normal variation
        scenario_arr[spike_mask_today, t] = "Normal variation"
        detail_arr[spike_mask_today, t] = "Sudden demand spike (normal accuracy)"

        # --- Inject Anomalies (Scenarios 2, 3, 4, 5, 6) ---
        for s_idx in range(n_stores):
            for p_idx in range(n_skus):
                rem_stock = int(available[s_idx, p_idx] - sold[s_idx, p_idx] - adj[s_idx, p_idx])
                if rem_stock < 4:
                    continue

                # Scenario 4: Mislabeling
                if (s_idx, p_idx, t) in mislabel_events:
                    m_qty = mislabel_events[(s_idx, p_idx, t)]
                    if m_qty > 0:
                        m_qty = min(m_qty, rem_stock - 1)
                    discrepancy[s_idx, p_idx] = m_qty
                    returned_arr[s_idx, p_idx, t] += int(rng.integers(1, 4))
                    scenario_arr[s_idx, p_idx, t] = "Mislabeling"
                    detail_arr[s_idx, p_idx, t] = "Product mislabeling / SKU scan swap"
                    continue

                # Scenario 3: Spoilage & expired products
                d_exp = int(batch_expiry_rem[s_idx, p_idx])
                if perishable_mask[p_idx] and d_exp <= 2 and rng.random() < 0.28:
                    spoil_qty = int(min(rem_stock - 1, rng.integers(4, 15)))
                    if spoil_qty >= 3:
                        discrepancy[s_idx, p_idx] = spoil_qty
                        legit_damage[s_idx, p_idx] += int(rng.integers(2, spoil_qty + 1))
                        scenario_arr[s_idx, p_idx, t] = "Spoilage"
                        detail_arr[s_idx, p_idx, t] = "Unadjusted spoilage / near-expiry loss"
                        continue

                # Scenario 5: Incorrect stock adjustments (Recording error)
                if rng.random() < 0.0045:
                    err_mag = int(min(rem_stock - 1, rng.integers(5, 18)))
                    if err_mag >= 4:
                        # Sign flip or over-adjustment in recorded adjustment without physical change
                        if rng.random() < 0.65:
                            adj[s_idx, p_idx] = -err_mag
                            discrepancy[s_idx, p_idx] = err_mag
                        else:
                            adj[s_idx, p_idx] += err_mag
                            discrepancy[s_idx, p_idx] = -err_mag
                        scenario_arr[s_idx, p_idx, t] = "Recording error"
                        detail_arr[s_idx, p_idx, t] = "Incorrect stock adjustment entry"
                        continue

                # Scenario 2 & 6: Theft-like unexplained discrepancy & unusual inventory movements
                is_pocket = (s_idx, p_idx) in theft_pockets
                pocket_prob = 0.095 if is_pocket else 0.0022
                # Slightly higher incidence during Afternoon/Night restocking windows
                if is_pocket and shifts[s_idx, p_idx] == 2:
                    pocket_prob *= 1.35

                if rng.random() < pocket_prob:
                    miss_qty = int(min(rem_stock - 1, rng.integers(2, 13)))
                    if miss_qty >= 2:
                        discrepancy[s_idx, p_idx] = miss_qty
                        legit_damage[s_idx, p_idx] = 0
                        adj[s_idx, p_idx] = 0
                        scenario_arr[s_idx, p_idx, t] = "Theft-like unexplained discrepancy"
                        if not is_pocket and rng.random() < 0.5:
                            detail_arr[s_idx, p_idx, t] = "Unusual inventory movement"
                        else:
                            detail_arr[s_idx, p_idx, t] = "Unexplained missing inventory"

        adj_arr[:, :, t] = adj
        damaged_arr[:, :, t] = legit_damage

        expected_closing = available - sold - adj
        physical_closing = np.maximum(0, expected_closing - discrepancy)

        expected_arr[:, :, t] = expected_closing
        physical_arr[:, :, t] = physical_closing
        current_stock = physical_closing

    # Flatten into tabular dataframe
    total_rows = n_stores * n_skus * num_days
    s_grid, p_grid, t_grid = np.meshgrid(
        np.arange(n_stores), np.arange(n_skus), np.arange(num_days), indexing="ij"
    )
    s_flat = s_grid.ravel()
    p_flat = p_grid.ravel()
    t_flat = t_grid.ravel()

    date_vals = dates[t_flat]
    expiry_vals = date_vals + pd.to_timedelta(days_to_expiry_arr.ravel(), unit="D")

    shift_ids = np.array([s[0] for s in SHIFTS])
    shift_names = np.array([s[1] for s in SHIFTS])
    sh_flat = shift_idx_arr.ravel()

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i + 1:07d}" for i in range(total_rows)],
            "date": date_vals.strftime("%Y-%m-%d"),
            "store_id": stores_df["store_id"].to_numpy()[s_flat],
            "store_name": stores_df["store_name"].to_numpy()[s_flat],
            "product_id": products_df["product_id"].to_numpy()[p_flat],
            "product_name": products_df["product_name"].to_numpy()[p_flat],
            "category": products_df["category"].to_numpy()[p_flat],
            "opening_stock": opening_arr.ravel(),
            "stock_received": received_arr.ravel(),
            "units_sold": sold_arr.ravel(),
            "expected_closing_stock": expected_arr.ravel(),
            "physical_closing_stock": physical_arr.ravel(),
            "stock_adjustment": adj_arr.ravel(),
            "unit_cost": products_df["unit_cost"].to_numpy()[p_flat],
            "selling_price": products_df["selling_price"].to_numpy()[p_flat],
            "supplier_id": products_df["supplier_id"].to_numpy()[p_flat],
            "shift_id": shift_ids[sh_flat],
            "shift_name": shift_names[sh_flat],
            "expiry_date": expiry_vals.strftime("%Y-%m-%d"),
            "damaged_quantity": damaged_arr.ravel(),
            "returned_quantity": returned_arr.ravel(),
            "location": stores_df["location"].to_numpy()[s_flat],
            "scenario_label": scenario_arr.ravel(),
            "scenario_detail": detail_arr.ravel(),
        }
    )
    df["is_anomaly_gt"] = (df["scenario_label"] != "Normal variation").astype(int)

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def validate_generated_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """
    Validate schema completeness, accounting identities, and business constraints
    of the generated retail inventory dataset.
    """
    required_cols = [
        "transaction_id", "date", "store_id", "store_name", "product_id",
        "product_name", "category", "opening_stock", "stock_received", "units_sold",
        "expected_closing_stock", "physical_closing_stock", "stock_adjustment",
        "unit_cost", "selling_price", "supplier_id", "shift_id", "shift_name",
        "expiry_date", "damaged_quantity", "returned_quantity", "location",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df[required_cols].isna().any().any():
        na_counts = df[required_cols].isna().sum()
        raise ValueError(f"Dataset contains nulls: {na_counts[na_counts > 0].to_dict()}")

    # Verify accounting formula:
    # Expected Closing Stock = Opening Stock + Stock Received - Units Sold - Recorded Adjustments
    calc_expected = (
        df["opening_stock"]
        + df["stock_received"]
        - df["units_sold"]
        - df["stock_adjustment"]
    )
    if not (calc_expected == df["expected_closing_stock"]).all():
        raise ValueError("Accounting identity mismatch in expected_closing_stock.")

    if (df["physical_closing_stock"] < 0).any():
        raise ValueError("physical_closing_stock contains negative values.")

    if (df["selling_price"] <= df["unit_cost"]).any():
        raise ValueError("selling_price must exceed unit_cost for all SKUs.")

    discrepancy = df["expected_closing_stock"] - df["physical_closing_stock"]
    pos_loss = np.maximum(0, discrepancy) * df["unit_cost"]

    label_counts = df["scenario_label"].value_counts().to_dict()
    unknown_labels = set(label_counts.keys()) - set(SCENARIO_LABELS)
    if unknown_labels:
        raise ValueError(f"Unexpected scenario labels: {unknown_labels}")

    summary = {
        "rows": int(len(df)),
        "stores": int(df["store_id"].nunique()),
        "products": int(df["product_id"].nunique()),
        "categories": int(df["category"].nunique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "shifts": sorted(df["shift_name"].unique().tolist()),
        "locations": int(df["location"].nunique()),
        "total_positive_discrepancy_units": int(np.maximum(0, discrepancy).sum()),
        "total_negative_discrepancy_units": int(np.maximum(0, -discrepancy).sum()),
        "total_estimated_loss": round(float(pos_loss.sum()), 2),
        "scenario_counts": label_counts,
        "anomaly_rate_pct": round(float(df["is_anomaly_gt"].mean() * 100.0), 3),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic retail inventory dataset (TX-MGT-01)")
    parser.add_argument("--days", type=int, default=180, help="Number of days to simulate (default: 180)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_DATASET_PATH), help="Output CSV path")
    args = parser.parse_args()

    df = generate_retail_inventory_dataset(num_days=args.days, seed=args.seed, output_path=args.output)
    summary = validate_generated_dataset(df)
    print("Dataset generated and validated successfully:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
