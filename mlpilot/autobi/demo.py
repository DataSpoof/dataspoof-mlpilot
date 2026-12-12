"""A simulated retail sales table for demos and tests. Every value is generated (seeded); none is real.

It has what a BI tool should find on its own: a date, order and customer ids, revenue and quantity,
product, category, region, city, state, channel and segment, a seasonal trend, a few injected spikes, and a
handful of missing values.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

_CATALOG = {
    "Electronics": [("Smartphone X1", 18999), ("Laptop Pro 14", 54999), ("Wireless Earbuds", 2499), ("Smartwatch S", 7999)],
    "Fashion": [("Denim Jacket", 2199), ("Running Shoes", 3499), ("Cotton Kurta", 1299), ("Leather Handbag", 8999),
                ("Wool Blazer", 11999)],
    "Home & Kitchen": [("Air Fryer", 5999), ("Mixer Grinder", 3299), ("Bedsheet Set", 1499), ("Refrigerator 260L", 24999),
                       ("Sofa Set", 32999)],
    "Beauty": [("Face Serum", 899), ("Hair Dryer", 1899), ("Perfume Gift Set", 4999)],
    "Sports": [("Yoga Mat", 999), ("Cricket Bat", 2799), ("Treadmill T5", 38999)],
}
_REGIONS = {"North": ["Delhi", "Jaipur", "Lucknow"], "South": ["Bengaluru", "Chennai", "Hyderabad"],
            "West": ["Mumbai", "Pune", "Ahmedabad"], "East": ["Kolkata", "Bhubaneswar"]}
_REGION_W = [0.32, 0.30, 0.26, 0.12]
_STATE = {"Delhi": "Delhi", "Jaipur": "Rajasthan", "Lucknow": "Uttar Pradesh", "Bengaluru": "Karnataka",
          "Chennai": "Tamil Nadu", "Hyderabad": "Telangana", "Mumbai": "Maharashtra", "Pune": "Maharashtra",
          "Ahmedabad": "Gujarat", "Kolkata": "West Bengal", "Bhubaneswar": "Odisha"}


def sales_data(n: int = 20_000, *, start: str = "2025-01-01", end: str = "2026-06-30", seed: int = 0,
               customers: int = 4_000) -> pl.DataFrame:
    """``n`` simulated order lines between ``start`` and ``end`` (revenue in INR)."""
    rng = np.random.default_rng(seed)
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    days = (d1 - d0).days + 1
    t = np.arange(days)
    # growth + yearly season (festive peak in Oct-Nov) + weekly rhythm
    doy = np.array([(d0 + dt.timedelta(days=int(i))).timetuple().tm_yday for i in t])
    dow = np.array([(d0 + dt.timedelta(days=int(i))).weekday() for i in t])
    w = (1 + 0.6 * t / days) * (1 + 0.45 * np.exp(-((doy - 305) / 22.0) ** 2)) * np.where(dow >= 5, 1.25, 1.0)
    w /= w.sum()
    # order lines: about 1.4 lines per order; the lines of one order share its date, customer, place and channel
    order_no = (np.arange(n) / 1.4).astype(np.int64)
    lead = np.maximum.accumulate(np.where(np.r_[True, order_no[1:] != order_no[:-1]], np.arange(n), 0))
    day_idx = rng.choice(days, size=n, p=w)[lead]
    dates = [d0 + dt.timedelta(days=int(i)) for i in day_idx]
    cats = list(_CATALOG)
    cat = rng.choice(len(cats), size=n, p=[0.22, 0.30, 0.24, 0.14, 0.10])
    product, price, category = [], [], []
    for c in cat:
        items = _CATALOG[cats[c]]
        name, p = items[rng.integers(len(items))]
        product.append(name)
        price.append(p)
        category.append(cats[c])
    regions = list(_REGIONS)
    reg = rng.choice(len(regions), size=n, p=_REGION_W)[lead]
    region = [regions[r] for r in reg]
    city = np.array([_REGIONS[r][rng.integers(len(_REGIONS[r]))] for r in region])[lead].tolist()
    qty = rng.choice([1, 1, 1, 1, 2, 2, 3], size=n)
    discount = np.round(np.clip(rng.normal(0.08, 0.05, n), 0, 0.4), 2)
    revenue = np.round(np.array(price) * qty * (1 - discount), 2)
    # three injected spikes (bulk orders) for anomaly detection to find
    for k, day in enumerate(sorted(rng.choice(np.arange(30, days - 30), size=3, replace=False))):
        idx = np.where(day_idx == day)[0][:6]
        revenue[idx] *= 9 + 2 * k
        qty[idx] *= 10
    # a few loyal heavy buyers and a long tail
    cust = np.where(rng.random(n) < 0.2, rng.integers(0, 200, n), rng.integers(0, customers, n))[lead]
    customer_id = [f"C{c:05d}" for c in cust]
    order_id = [f"ORD-{int(o):07d}" for o in order_no]
    channel = rng.choice(["Online", "Store", "Marketplace"], size=n, p=[0.5, 0.3, 0.2])[lead]
    # a customer's segment belongs to the customer, not the order: the loyal heavy buyers are mostly Premium
    seg_rng = np.random.default_rng(seed + 7919)
    seg_of = np.where(np.arange(customers) < 200,
                      seg_rng.choice(["Premium", "Regular"], size=customers, p=[0.7, 0.3]),
                      seg_rng.choice(["Regular", "Value", "Premium"], size=customers, p=[0.55, 0.35, 0.10]))
    segment = seg_of[cust]
    df = pl.DataFrame({"order_id": order_id, "order_date": dates, "customer_id": customer_id, "product": product,
                       "category": category, "region": region, "city": city, "state": [_STATE[c] for c in city],
                       "channel": channel,
                       "customer_segment": segment, "quantity": qty.astype(np.int64), "discount": discount,
                       "revenue": revenue}).sort("order_date")
    # a few missing values, as real extracts have
    miss = rng.choice(n, size=max(1, n // 400), replace=False)
    return df.with_columns(pl.when(pl.int_range(pl.len()).is_in(miss.tolist())).then(None)
                           .otherwise(pl.col("channel")).alias("channel"))


_STAGES = ("Visited", "Viewed product", "Added to cart", "Checked out", "Paid")


def funnel_data(visitors: int = 6_000, *, start: str = "2026-03-01", days: int = 120, seed: int = 0) -> pl.DataFrame:
    """A web conversion funnel as an event log: one row for every stage a visitor reached, so counting
    visitors by ``stage`` gives the funnel. Mobile visitors drop more at checkout, email visitors convert
    best, and paid orders carry revenue (INR)."""
    rng = np.random.default_rng(seed)
    device = rng.choice(["Mobile", "Desktop", "Tablet"], visitors, p=[0.58, 0.34, 0.08])
    channel = rng.choice(["Organic", "Paid Search", "Social", "Email"], visitors, p=[0.38, 0.27, 0.22, 0.13])
    region = rng.choice(list(_REGIONS), visitors, p=_REGION_W)
    day0 = dt.date.fromisoformat(start)
    first = [day0 + dt.timedelta(days=int(d)) for d in rng.integers(0, days, visitors)]
    # chance of moving on from each stage to the next, adjusted by device and channel
    base = np.array([0.62, 0.38, 0.58, 0.78])
    dev = {"Mobile": np.array([1.0, 0.95, 0.78, 0.97]), "Desktop": np.array([1.02, 1.08, 1.2, 1.02]), "Tablet": np.array([1.0, 1.0, 0.95, 1.0])}
    ch = {"Organic": 1.0, "Paid Search": 0.95, "Social": 0.82, "Email": 1.25}
    rows: dict[str, list] = {k: [] for k in ("customer_id", "event_date", "stage", "device", "channel", "region", "revenue")}
    for i in range(visitors):
        p = np.clip(base * dev[device[i]] * np.array([ch[channel[i]], 1.0, 1.0, 1.0]), 0, 0.97)
        reached = 1
        while reached < len(_STAGES) and rng.random() < p[reached - 1]:
            reached += 1
        day = first[i]
        for s in range(reached):
            if s and rng.random() < 0.15:
                day = day + dt.timedelta(days=1)                     # some come back the next day
            rows["customer_id"].append(f"V{i:06d}")
            rows["event_date"].append(day)
            rows["stage"].append(_STAGES[s])
            rows["device"].append(str(device[i]))
            rows["channel"].append(str(channel[i]))
            rows["region"].append(str(region[i]))
            rows["revenue"].append(round(float(rng.lognormal(7.6, 0.7)), 2) if s == len(_STAGES) - 1 else None)
    return pl.DataFrame(rows, schema_overrides={"event_date": pl.Date, "revenue": pl.Float64}).sort("event_date")
