# Results

Measured on 2026-12-17 by `scripts/measure.py`.

**Data**

| | |
|---|---|
| State | TX |
| Series (SKU x store) | 3,000 (1,000 items x 3 stores) |
| Days | 2011-01-29 to 2016-05-22 |
| Rows after dropping pre-launch days | 4,756,270 |
| Pre-launch rows dropped | 1,066,730 (18.3%) |
| Zero-sale days | 62.6% |
| Series with zero sales on more than half of days | 2,154 |
| Data checks passed | 4 of 4 |

**Forecast accuracy** (28-day horizon; backtest = 3 rolling origins, days 1830-1913; hold-out = days 1914-1941, scored once at the end)

| Model | Backtest WAPE | Backtest bias | Hold-out WAPE | Hold-out bias | Median series WAPE (hold-out) |
|---|---|---|---|---|---|
| Seasonal naive (last week) | 89.3% | -6.1% | 88.6% | -7.2% | 110.0% |
| ETS (AutoETS, weekly) | 77.1% | -1.8% | 75.8% | -3.6% | 118.5% |
| LightGBM, one model (28-day-old features) | 78.7% | -1.6% | 75.0% | -8.9% | 120.4% |
| LightGBM, one model per forecast week | 77.4% | -0.4% | 74.6% | -8.2% | 121.0% |

LightGBM hold-out WAPE vs the better baseline: -1.2% points (-1.6% relative).

**Hold-out WAPE by category**

| Category | Seasonal naive (last week) | ETS (AutoETS, weekly) | LightGBM, one model (28-day-old features) | LightGBM, one model per forecast week |
|---|---|---|---|---|
| FOODS | 79.0% | 67.6% | 66.4% | 65.8% |
| HOBBIES | 123.0% | 107.1% | 107.1% | 107.0% |
| HOUSEHOLD | 100.2% | 84.6% | 84.8% | 84.5% |

**Replenishment** ((s, S), daily review, lost sales; lead time 7 days; simulated on the 28 hold-out days for 3,000 series)

| Policy | Fill rate | Avg stock value | Lost units | Holding cost | Lost margin | Holding + lost margin |
|---|---|---|---|---|---|---|
| Uniform: every SKU at 95% cycle service | 97.1% | $145,679 | 2,976 | $2,794 | $3,944 | $6,737 |
| MIP: one level per segment, same stock budget | 97.1% | $146,108 | 2,979 | $2,802 | $4,152 | $6,954 |

On the backtest folds the MIP plan costs -0.7% against uniform; on the hold-out +3.2%. Levels chosen per segment: 0.97, 0.9, 0.9, 0.98, 0.97, 0.95, 0.95, 0.95, 0.97, 0.95, 0.98, 0.9 (segments ordered by demand-rate quartile, then price tercile).
MIP: 12 segments x 8 levels = 96 binary variables, PuLP + CBC; the whole scenario (fold simulations + solve + hold-out simulation) took 0.1 s.
Cost assumptions (M5 has no cost data): holding 25% of price per year, a lost sale costs 30% of price.

**What-if: lead time x service level** (uniform plan; fill rate / avg stock value / holding + lost margin)

| Lead time | service 90% | service 95% | service 98% |
|---|---|---|---|
| 3 days | 96.8% / $96,189 / $5,948 | 97.5% / $104,895 / $5,433 | 98.1% / $114,753 / $5,034 |
| 7 days | 96.3% / $130,934 / $7,336 | 97.1% / $145,679 / $6,737 | 97.9% / $162,926 / $6,280 |
| 14 days | 96.1% / $201,506 / $8,826 | 97.1% / $225,741 / $8,301 | 97.9% / $253,676 / $8,020 |

The MIP plan has the lower hold-out cost in 0 of 9 settings (full table: `artifacts/results/replenishment.json`).

**Run time** (local PySpark, arm64, 8 cores, PySpark 4.3.0)

| Stage | Seconds |
|---|---|
| prepare and profile | 66 |
| features | 127 |
| backtest | 1,338 |
| replenishment | 3 |
| total | 1,540 |
