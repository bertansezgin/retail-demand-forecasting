# Retail demand forecasting and replenishment

A small, complete forecasting-to-decision pipeline on public Walmart data (M5):
PySpark data preparation, three forecasting models compared in a rolling-origin
backtest, an (s, S) inventory policy whose service levels are chosen by a
mixed-integer program, what-if scenarios, and an MCP server so an AI agent can
ask for forecasts and run scenarios. The same pipeline runs locally with PySpark
and as a Databricks notebook.

Personal project. The data is public; the cost figures in the inventory part
are stated assumptions, because M5 has no cost data.

## What it does

```
M5 raw CSVs ──► PySpark: canonical tables + gap report ──► PySpark: features (window functions)
                                                                │
          ┌─────────────────────────────────────────────────────┤
          ▼                                                     ▼
 Spark applyInPandas: per-series                     LightGBM: one global model
 seasonal naive + ETS                                 over all series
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
   of 28 to 56 days, same-weekday mean, rolling means and spread, price
   relative to its running mean, week-on-week price change, calendar events,
   SNAP days. No demand feature looks at the last 27 days before the target
   day; a test overwrites those days and checks that no feature changes.
4. **Models.**
   - Seasonal naive: repeat last week.
   - ETS: `statsforecast` AutoETS with weekly seasonality, one fit per series
     on the last 365 days, spread over Spark workers with `applyInPandas`.
   - LightGBM: one Tweedie model across all series. Because every feature is
     at least 28 days old, one model forecasts all 28 days directly.
5. **Backtest.** Three 28-day folds with rolling origins, then a 28-day
   hold-out that is scored once at the end, like the first weeks after going
   live. WAPE and bias are reported for both, overall and by category.
6. **Replenishment.** Per SKU x store, daily review, lost sales:
   reorder point `s = mean demand over lead time + z x error spread over lead time`,
   order-up-to `S = s + one week of demand`. The error spread comes from the
   backtest itself (RMSE of lead-time sums of LightGBM errors), not from a
   textbook formula. A MIP (PuLP + CBC) gives each SKU one service level from
   a grid so that the demand-weighted service target is met with the least
   planned stock value. Both the MIP policy and a uniform policy are simulated
   on the hold-out actuals, which the planner never saw.
7. **What-if.** `what_if(lead_time_days, service_level)` re-plans and
   re-simulates: what happens to fill rate, stock and cost if the supplier
   takes 14 days instead of 7, or the target goes from 95% to 98%.

## Results

<!-- RESULTS:START -->
<!-- RESULTS:END -->

## Run it

Needs Python 3.12+, Java 17 (for local Spark) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make all        # = uv run python scripts/measure.py --rerun
make test       # = uv run pytest
```

`make all` downloads the data (50 MB zip, checked against a SHA-256), runs the
whole pipeline and rewrites the Results section above from
`reports/results.md`. Single steps: `uv run retail-forecast all`,
`uv run retail-forecast what-if --lead-time 14 --service-level 0.98`.

The tests (`pytest`, about 30 s) run the full pipeline on a small synthetic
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

<!-- MCP-EXAMPLE -->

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

<!-- DATABRICKS-STATUS -->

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
