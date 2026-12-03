"""Generate the synthetic sample_superstore.csv used for demos and tests.

The data is fully synthetic (seeded) and intentionally contains a few
real-world quality problems - duplicates, missing values, inconsistent
text and extreme outliers - so the cleaning workflow has something to do.

Usage:  python scripts/generate_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 4200
OUT = Path(__file__).resolve().parent.parent / "sample_data" / "sample_superstore.csv"

REGIONS = {
    "West": (["California", "Washington", "Oregon", "Arizona"], ["Los Angeles", "Seattle", "Portland", "Phoenix", "San Diego"]),
    "East": (["New York", "Pennsylvania", "Massachusetts", "New Jersey"], ["New York City", "Philadelphia", "Boston", "Newark"]),
    "Central": (["Texas", "Illinois", "Michigan", "Ohio"], ["Houston", "Chicago", "Detroit", "Columbus", "Dallas"]),
    "South": (["Florida", "Georgia", "North Carolina", "Virginia"], ["Miami", "Atlanta", "Charlotte", "Richmond"]),
}
REGION_WEIGHTS = [0.32, 0.29, 0.23, 0.16]

CATALOG = {
    "Technology": {
        "Phones": (["Nova X Smartphone", "Pulse Lite Phone", "Orbit Pro Phone"], (180, 950), 0.16),
        "Accessories": (["Wireless Mouse", "Mechanical Keyboard", "USB-C Hub", "Noise-Cancel Headset"], (20, 180), 0.22),
        "Machines": (["Laser Printer Pro", "3D Printer Mini", "Document Scanner"], (250, 1800), 0.10),
        "Laptops": (["UltraBook 14", "WorkStation 16", "AirLite 13"], (650, 2200), 0.12),
    },
    "Furniture": {
        "Chairs": (["Ergo Office Chair", "Mesh Task Chair", "Executive Chair"], (90, 520), 0.07),
        "Tables": (["Standing Desk", "Conference Table", "Folding Table"], (150, 900), -0.04),
        "Bookcases": (["5-Shelf Bookcase", "Corner Bookcase"], (80, 400), 0.02),
        "Furnishings": (["Desk Lamp", "Wall Clock", "Area Rug", "Photo Frame Set"], (10, 140), 0.14),
    },
    "Office Supplies": {
        "Paper": (["Copy Paper Ream", "Sticky Notes Pack", "Notebook Set"], (6, 45), 0.40),
        "Binders": (["Ring Binder", "Presentation Binder", "Binder Clips"], (5, 60), 0.30),
        "Storage": (["File Cabinet", "Storage Box Set", "Desk Organizer"], (15, 260), 0.10),
        "Art": (["Marker Set", "Color Pencils", "Sketch Pad"], (4, 40), 0.25),
    },
}
CATEGORY_WEIGHTS = {"Technology": 0.30, "Furniture": 0.25, "Office Supplies": 0.45}
SEGMENTS = (["Consumer", "Corporate", "Home Office"], [0.52, 0.30, 0.18])
SHIP_MODES = (["Standard Class", "Second Class", "First Class", "Same Day"], [0.6, 0.2, 0.15, 0.05])
FIRST = ["Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Quinn", "Parker",
         "Rowan", "Skyler", "Dakota", "Reese", "Emerson", "Finley", "Harper", "Kendall", "Logan", "Sage"]
LAST = ["Rivera", "Chen", "Patel", "Okafor", "Novak", "Silva", "Kim", "Haddad", "Lindqvist", "Moreau",
        "Tanaka", "Mensah", "Kowalski", "Duarte", "Ibrahim", "Fischer", "Nakamura", "Ortiz", "Byrne", "Rossi"]


def main() -> None:
    rng = np.random.default_rng(SEED)
    start, end = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
    days = pd.date_range(start, end, freq="D")
    # Growth trend + Q4 seasonality + weekday effect
    t = np.arange(len(days)) / len(days)
    month = days.month.to_numpy()
    season = 1 + 0.35 * np.isin(month, [11, 12]) + 0.15 * np.isin(month, [9, 10]) - 0.15 * np.isin(month, [1, 2])
    weekday = np.where(days.day_of_week >= 5, 0.7, 1.0)
    w = (1 + 0.8 * t) * season * weekday
    order_days = rng.choice(days, size=N_ORDERS, p=w / w.sum())

    customers = [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(650)]
    rows = []
    for i, od in enumerate(sorted(order_days)):
        od = pd.Timestamp(od)
        order_id = f"US-{od.year}-{100000 + i}"
        cust_idx = int(rng.integers(len(customers)))
        region = rng.choice(list(REGIONS), p=REGION_WEIGHTS)
        states, cities = REGIONS[region]
        seg = rng.choice(SEGMENTS[0], p=SEGMENTS[1])
        ship_mode = rng.choice(SHIP_MODES[0], p=SHIP_MODES[1])
        ship_days = {"Same Day": 0, "First Class": 2, "Second Class": 3, "Standard Class": 5}[ship_mode]
        for _ in range(int(rng.choice([1, 1, 1, 2, 2, 3, 4]))):
            cat = rng.choice(list(CATALOG), p=list(CATEGORY_WEIGHTS.values()))
            sub = rng.choice(list(CATALOG[cat]))
            products, (lo, hi), margin = CATALOG[cat][sub]
            product = rng.choice(products)
            qty = int(rng.integers(1, 8))
            unit = rng.uniform(lo, hi)
            discount = float(rng.choice([0, 0, 0, 0.1, 0.2, 0.3, 0.5], p=[0.4, 0.15, 0.1, 0.15, 0.1, 0.06, 0.04]))
            sales = round(unit * qty * (1 - discount), 2)
            profit = round(sales * (margin - discount * 0.9 + rng.normal(0, 0.06)), 2)
            rows.append({
                "Order ID": order_id,
                "Order Date": od.strftime("%Y-%m-%d"),
                "Ship Date": (od + pd.Timedelta(days=ship_days + int(rng.integers(0, 2)))).strftime("%Y-%m-%d"),
                "Ship Mode": ship_mode,
                "Customer ID": f"C-{10000 + cust_idx}",
                "Customer Name": customers[cust_idx],
                "Segment": seg,
                "Country": "United States",
                "State": rng.choice(states),
                "City": rng.choice(cities),
                "Region": region,
                "Category": cat,
                "Sub-Category": sub,
                "Product Name": product,
                "Sales": sales,
                "Quantity": qty,
                "Discount": discount,
                "Profit": profit,
            })

    df = pd.DataFrame(rows)

    # --- Inject realistic data-quality issues -------------------------------
    n = len(df)
    miss_idx = rng.choice(n, size=60, replace=False)
    df.loc[miss_idx[:25], "Customer Name"] = np.nan
    df.loc[miss_idx[25:45], "Profit"] = np.nan
    df.loc[miss_idx[45:], "Ship Mode"] = np.nan
    txt_idx = rng.choice(n, size=40, replace=False)
    df.loc[txt_idx[:20], "Region"] = df.loc[txt_idx[:20], "Region"].str.lower()
    df.loc[txt_idx[20:], "Segment"] = df.loc[txt_idx[20:], "Segment"] + " "
    out_idx = rng.choice(n, size=6, replace=False)
    df.loc[out_idx, "Sales"] = (df.loc[out_idx, "Sales"] * 25).round(2)
    df.loc[out_idx, "Profit"] = (df.loc[out_idx, "Sales"] * 0.12).round(2)
    df.insert(0, "Row ID", np.arange(1, len(df) + 1))
    dupes = df.sample(18, random_state=SEED)  # exact copies, Row ID included
    df = pd.concat([df, dupes], ignore_index=True)
    df = df.sort_values(["Row ID"], kind="stable").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
