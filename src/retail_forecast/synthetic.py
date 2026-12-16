"""Tiny synthetic data in the exact M5 file layout, for tests and smoke runs.

It is not used for any reported number. Demand is Poisson with a weekly
pattern and a price effect; some items launch late, one never sells in the
last weeks, so the gap report has something to find.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic_m5(
    out_dir: Path,
    n_items: int = 6,
    stores: tuple[str, ...] = ("TX_1", "TX_2"),
    n_days: int = 280,
    future_days: int = 28,
    seed: int = 0,
    mirror_layout: bool = False,
) -> Path:
    """mirror_layout=True writes the public-mirror variant: no `id`/`d` columns, NA for missing."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_days = n_days + future_days
    dates = pd.date_range("2015-01-03", periods=total_days, freq="D")  # a Saturday
    wday = ((dates.dayofweek + 2) % 7) + 1  # M5: Saturday = 1
    week_id = 11500 + (np.arange(total_days) // 7)
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": week_id,
            "weekday": dates.day_name(),
            "wday": wday,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i + 1}" for i in range(total_days)],
            "event_name_1": [("SuperBowl" if i % 61 == 30 else None) for i in range(total_days)],
            "event_type_1": [("Sporting" if i % 61 == 30 else None) for i in range(total_days)],
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": 0,
            "snap_TX": [(1 if (d.day <= 10) else 0) for d in dates],
            "snap_WI": 0,
        }
    )
    if mirror_layout:
        calendar = calendar.drop(columns=["d"])
    calendar.to_csv(out_dir / "calendar.csv", index=False, na_rep="NA" if mirror_layout else "")

    weekly = np.array([1.3, 1.2, 0.9, 0.8, 0.85, 0.9, 1.05])  # by wday 1..7
    sales_rows, price_rows = [], []
    for i in range(n_items):
        item = f"FOODS_1_{i + 1:03d}"
        dept, cat = "FOODS_1", "FOODS"
        base_price = round(float(rng.uniform(1, 8)), 2)
        launch_day = 0 if i % 3 else int(rng.integers(20, 80))  # every 3rd item launches late
        for store in stores:
            level = float(rng.uniform(0.3, 6))
            prices = np.full(total_days, base_price)
            promo = rng.random(total_days // 7) < 0.15
            for w, on in enumerate(promo):
                if on:
                    prices[w * 7 : (w + 1) * 7] = round(base_price * 0.8, 2)
            lam = level * weekly[wday - 1] * (base_price / prices) ** 2
            units = rng.poisson(lam)
            units[:launch_day] = 0
            if i == n_items - 1:
                units[n_days - 35 : n_days] = 0  # looks delisted / out of stock
            row = {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": dept,
                "cat_id": cat,
                "store_id": store,
                "state_id": store.split("_")[0],
            }
            row.update({f"d_{d + 1}": int(units[d]) for d in range(n_days)})
            sales_rows.append(row)
            first_week = week_id[launch_day]
            for wk in sorted(set(week_id)):
                if wk >= first_week:
                    price_rows.append((store, item, int(wk), float(prices[week_id == wk][0])))
    sales = pd.DataFrame(sales_rows)
    if mirror_layout:
        sales = sales.drop(columns=["id"])
    sales.to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        out_dir / "sell_prices.csv", index=False
    )
    return out_dir
