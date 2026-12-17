# Retail demand forecasting and replenishment

A small, complete forecasting-to-decision pipeline on public Walmart data (M5):
PySpark data preparation, three forecasting models compared in a rolling-origin
backtest, an (s, S) inventory policy whose service levels are chosen by a
mixed-integer program, what-if scenarios, and an MCP server so an AI agent can
ask for forecasts and run scenarios. It runs locally with PySpark; the same
code is packaged as a Databricks notebook (not yet run there, see below).

Personal project. The data is public; the cost figures in the inventory part
are stated assumptions, because M5 has no cost data.

## What it does

```
M5 raw CSVs ──► PySpark: canonical tables + gap report ──► PySpark: features (window functions)
                                                                │
          ┌─────────────────────────────────────────────────────┤
          ▼                                                     ▼
 Spark applyInPandas: per-series                     LightGBM: global models over
 seasonal naive + ETS                                 all series, one per forecast week
          └──────────────► rolling-origin backtest ◄────────────┘
                           WAPE, bias; hold-out weeks scored once
                                       │
                                       ▼
             (s, S) policy per SKU x store; PuLP/CBC MIP picks service levels;
             simulated day by day on the hold-out actuals; what-if on lead time / service
                                       │
                                       ▼
                MCP server: data_profile, list_series, forecast, backtest_results, what_if
```

1. **Data.** One state (Texas: 3 stores) and a fixed, seeded sample of 1,000
   items from the M5 competition data, so 3,000 SKU x store daily series over
   5.3 years. The wide raw file (one column per day) is unpivoted in PySpark
   and mapped to five tables: `sales`, `calendar`, `price`, `store`, `item`.
   Days before an item's first price are dropped: those zeros mean "not on
   the shelf yet", not "no demand".
2. **Gap report.** Key duplicates, calendar holes, sale days without a price,
   pre-launch rows, intermittent series, long zero runs that look like
   stock-outs or delistings (`artifacts/results/gap_report.md`).
3. **Features.** Built in PySpark with range windows on the day number: lags
   of 7 to 56 days, same-weekday mean, rolling means and spread, price
   relative to its running mean, week-on-week price change, calendar events,
   SNAP days. Each demand feature is built four times, at least 7, 14, 21
   and 28 days old. A test overwrites the most recent days and checks that
   the matching feature set does not change (and that a shorter one does).
4. **Models.**
   - Seasonal naive: repeat last week.
   - ETS: `statsforecast` AutoETS with weekly seasonality, one fit per series
     on the last 365 days, spread over Spark workers with `applyInPandas`.
   - LightGBM: global Tweedie models across all series, one per forecast
     week. The week-1 model uses features at least 7 days old, the week-4
     model at least 28, so each forecasts its week directly from data known
     at the origin, without feeding forecasts back in. The week-4 model on
     its own over all 28 days is kept as `lightgbm_lag28` for comparison.
5. **Backtest.** Three 28-day folds with rolling origins, then a 28-day
   hold-out that is scored once at the end, like the first weeks after going
   live. WAPE and bias are reported for both, overall and by category.
6. **Replenishment.** Per SKU x store, daily review, lost sales:
   reorder point `s = forecast demand over lead time + z x error spread over lead time`,
   order-up-to `S = s + one week of demand`. The error spread comes from the
   backtest itself (RMSE of lead-time sums of LightGBM errors), not from a
   textbook formula. Two plans:
   - uniform: every SKU at the same cycle service level (95% by default);
   - MIP (PuLP + CBC): SKUs are put in 12 segments (demand-rate quartile x
     price tercile) and each segment gets one service level from a grid. The
     cost of every (segment, level) pair is measured by simulating it on the
     three backtest folds, and the MIP minimises holding cost + lost margin
     while holding no more stock value than the uniform plan.

   Both plans are then simulated on the hold-out actuals; neither the
   forecasts nor the MIP are fitted on them (but see "What did not work").
7. **What-if.** `what_if(lead_time_days, service_level)` re-plans and
   re-simulates: what happens to fill rate, stock and cost if the supplier
   takes 14 days instead of 7, or the target goes from 95% to 98%. It
   uses the uniform plan unless asked for the MIP plan, because the MIP plan
   did not win on the hold-out.

## Results

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

## What the numbers say

- **Forecasting.** At SKU x store x day level most M5 series are
  intermittent, so every model's WAPE is high and per-series WAPE is often
  above 100%. ETS and LightGBM are close: on the backtest folds ETS is
  slightly better, on the hold-out LightGBM is; both are far ahead of
  seasonal naive. Splitting LightGBM into one model per forecast week helps
  most in the first week, where it can use fresher sales. On the hold-out
  LightGBM under-forecasts more than it did in the backtest: the backtest
  was too optimistic about bias.
- **Inventory.** The MIP did not beat the uniform plan on the hold-out in
  any of the nine lead time x service settings. It finds a small gain on
  the backtest folds, but that gain does not carry over: under these cost
  assumptions a lost sale costs much more than holding a unit for a month in
  every segment, so moving stock between segments has little to win, and
  fold-to-fold noise is larger than that. The levers that move cost are the
  overall service level and, above all, the supplier lead time (what-if
  table).

## What did not work

- **A per-SKU MIP.** Choosing a service level for each of the 3,000 SKUs
  separately looked better on the backtest folds and was clearly worse on
  the hold-out: three 28-day folds of intermittent demand give each SKU a
  noisy cost estimate, and the MIP picked the noise. Segments pool those
  estimates; they reduced the loss but did not turn it into a gain.
- **Minimising stock value under a service target**, the first design,
  held less stock than the uniform plan but lost more sales than it saved,
  because a lost sale (30% margin) costs far more than a month of holding
  (25% a year).
- These designs were compared on the hold-out before settling on
  segments, so for the inventory part the hold-out is not fully untouched.
  The forecasting choice (one model per week vs one 28-day model) was made
  on the backtest folds only.

## Run it

Needs Python 3.12+, Java 17 (for local Spark) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make all        # = uv run python scripts/measure.py --rerun
make test       # = uv run pytest
```

`make all` downloads the data (50 MB zip, checked against a SHA-256), runs the
whole pipeline (25 to 30 minutes on an 8-core laptop; most of it is training
20 LightGBM models) and rewrites the Results section above from
`reports/results.md`. Single steps: `uv run retail-forecast all`,
`uv run retail-forecast what-if --lead-time 14 --service-level 0.98`.

The tests (`pytest`, about 70 s) run the full pipeline on a small synthetic
data set written in the M5 file layout, then check: canonical schema, that
the unpivot keeps every unit, pre-launch drops, the leakage rule, backtest
windows, the MIP constraint, the inventory simulation, and every MCP tool
through an in-memory MCP client.

## Use it from Claude Code (MCP)

The server reads the artifacts written by `make all`.

```bash
claude mcp add retail-forecast -- uv run --directory /path/to/retail-demand-forecasting retail-forecast-mcp
```

or open Claude Code in this folder: `.mcp.json` registers it for the project.

| Tool | What it returns |
|---|---|
| `data_profile` | the gap report |
| `list_series(store_id?, dept_id?, limit?)` | series ids with average demand and price |
| `forecast(series_id)` | next 28 days from LightGBM, ETS and seasonal naive, plus the last 28 actual days |
| `backtest_results(view)` | WAPE and bias per model: overall, per window, per category |
| `what_if(lead_time_days, service_level, policy, series_ids?)` | re-planned policy simulated on the hold-out weeks, with the change against the default plan |

A real exchange (17 Dec 2026, `claude -p` with this repo's `.mcp.json`):

> **Prompt:** Using the retail-forecast MCP tools: what is the backtest and
> hold-out WAPE of each model, and what happens to fill rate, average stock
> value and cost if the supplier lead time goes from 7 to 14 days with the
> uniform policy?
>
> **Claude Code** called `backtest_results(view="overall")` and
> `what_if(lead_time_days=14, policy="uniform")`, then answered: LightGBM is
> best on the hold-out (0.746 WAPE; ETS 0.758, seasonal naive 0.886); with a
> 14-day lead time the fill rate stays at 97.1%, average stock value rises by
> about $80k to $226k, and holding + lost margin rises by about $1.6k to
> $8.3k over the 28 days. *The longer lead time is absorbed by carrying more
> stock rather than losing sales.*

`examples/mcp_client.py` does the same over stdio with the Python MCP client.

## Run it on Databricks (Free Edition)

`databricks/run_pipeline.py` is a Databricks notebook (source format) that runs
the same code on serverless compute:

1. Workspace → Create → Git folder → this repository.
2. Open `databricks/run_pipeline`, attach Serverless, Run all.
3. It creates the schema `workspace.retail_forecast` and a volume, downloads
   the data into the volume (or tells you where to upload the three CSVs),
   writes the canonical and feature tables as Delta tables, and shows the
   backtest and replenishment results.

What changes on Databricks: tables are Delta in Unity Catalog instead of local
Parquet; pyspark is not installed by pip (the runtime has its own). The code
avoids APIs that serverless Spark Connect does not support (SparkContext,
RDDs, caching).

**Status:** the notebook has not been run on Databricks yet; everything in
the Results section comes from the local PySpark run.

## Layout

```
src/retail_forecast/
  prepare.py      raw M5 -> canonical tables (PySpark)
  profile.py      gap report (PySpark)
  features.py     window-function features (PySpark)
  models.py       seasonal naive, ETS (Spark applyInPandas), LightGBM
  backtest.py     rolling origins, hold-out, future forecast
  metrics.py      WAPE, bias
  replenish.py    (s, S) policy, service-level MIP, simulation, what-if
  mcp_server.py   MCP server (stdio)
  pipeline.py     end to end
scripts/measure.py   the numbers in this README
databricks/run_pipeline.py
tests/
```

## Limits

- One state and a 1,000-item sample, not the full 30,490 series.
- LightGBM settings are fixed, not tuned; the backtest compares models, it
  does not search hyperparameters.
- The inventory plan assumes normal lead-time demand; many M5 series are
  intermittent, which is exactly why the plan is checked by simulation
  instead of trusted. The simulation starts every series at `S`, and the
  hold-out is only 28 days, so long lead times get few reorder cycles.
- Holding and lost-sale costs are assumptions (in `config.py`).

## Data

M5 Forecasting competition data (Walmart, via Kaggle; Makridakis,
Spiliotis and Assimakopoulos, "The M5 competition: Background, organization,
and implementation", *International Journal of Forecasting*, 2022). The data is
not stored in this repository; `download.py` fetches the public mirror used by
Nixtla's `datasetsforecast` package.

## License

MIT
