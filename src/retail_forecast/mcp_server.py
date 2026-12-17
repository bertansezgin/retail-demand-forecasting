"""MCP server: lets an agent (Claude Code, Claude Desktop, any MCP client) ask
for the data profile, forecasts, backtest results and replenishment what-ifs.

It reads the artifacts the pipeline wrote (run `retail-forecast all` first);
only what_if computes anything, re-solving the service-level MIP and
re-simulating the hold-out weeks for the requested settings.

Run over stdio:  uv run retail-forecast-mcp
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

import pandas as pd
from mcp.server.mcpserver import MCPServer

from . import replenish
from .config import Config, load_config

server = MCPServer(
    name="retail-forecast",
    instructions=(
        "Retail demand forecasting and replenishment on a sample of the M5 (Walmart) data, "
        "one state, SKU x store daily series. Start with data_profile or list_series; "
        "series ids look like FOODS_3_090_TX_1. Costs in what_if are stated assumptions, not data."
    ),
)


@lru_cache(maxsize=1)
def _cfg() -> Config:
    return load_config()


@lru_cache(maxsize=1)
def _forecasts() -> pd.DataFrame:
    path = _cfg().results_dir / "forecasts.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run retail-forecast all` first")
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def _planning():
    return replenish.planning_data(_forecasts())


def _json(name: str) -> dict:
    path = _cfg().results_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run retail-forecast all` first")
    return json.loads(path.read_text())


def _round(records: list[dict], nd: int = 4) -> list[dict]:
    return [{k: (round(v, nd) if isinstance(v, float) else v) for k, v in r.items()} for r in records]


@server.tool()
def data_profile() -> dict:
    """Profile and gap report of the prepared data: what was kept from the raw M5 files,
    calendar and price coverage, pre-launch rows dropped, zero-demand shape, and pass/fail checks."""
    return _json("gap_report.json")


@server.tool()
def list_series(store_id: str | None = None, dept_id: str | None = None, limit: int = 20) -> list[dict]:
    """List SKU x store series, highest average daily demand in the hold-out window first.
    Filter by store_id (e.g. TX_1) or dept_id (e.g. FOODS_3)."""
    fc = _forecasts()
    hold = fc[(fc["window"] == "holdout") & (fc["model"] == "lightgbm")]
    if store_id:
        hold = hold[hold["store_id"] == store_id]
    if dept_id:
        hold = hold[hold["dept_id"] == dept_id]
    out = (
        hold.groupby(["series_id", "store_id", "dept_id"])
        .agg(avg_daily_units=("actual", "mean"), avg_price=("price", "mean"))
        .reset_index()
        .sort_values("avg_daily_units", ascending=False)
        .head(max(1, min(limit, 200)))
    )
    return _round(out.to_dict(orient="records"), 3)


@server.tool()
def forecast(series_id: str) -> dict:
    """28-day forecast past the last day with data for one series, from LightGBM and the two
    baselines (seasonal naive, ETS), plus the last 28 days of actual sales for context."""
    fc = _forecasts()
    s = fc[fc["series_id"] == series_id]
    if s.empty:
        raise ValueError(f"unknown series_id {series_id!r}; use list_series")
    fut = s[s["window"] == "future"].pivot_table(index=["day", "date"], columns="model", values="forecast")
    fut = fut.reset_index().sort_values("day")
    hold = s[(s["window"] == "holdout") & (s["model"] == "lightgbm")].sort_values("day")
    return {
        "series_id": series_id,
        "forecast": _round(
            [{"date": str(r["date"])[:10], **{m: r[m] for m in fut.columns if m not in ("day", "date")}}
             for _, r in fut.iterrows()],
            2,
        ),
        "recent_actuals": [
            {"date": str(r["date"])[:10], "units": int(r["actual"])} for _, r in hold.iterrows()
        ],
    }


@server.tool()
def backtest_results(view: Literal["overall", "by_window", "by_category"] = "overall") -> list[dict]:
    """Forecast accuracy from the rolling-origin backtest (3 folds) and the hold-out window:
    WAPE (lower is better) and bias (positive = over-forecast) per model."""
    m = _json("metrics.json")
    cols = {"overall": ["stage", "model", "wape", "bias", "series_wape_median", "series_wape_p90"],
            "by_window": ["window", "model", "wape", "bias"],
            "by_category": ["stage", "cat_id", "model", "wape", "bias"]}[view]
    return _round([{k: r[k] for k in cols} for r in m[view]])


@server.tool()
def what_if(
    lead_time_days: int = 7,
    service_level: float = 0.95,
    policy: Literal["uniform", "optimised"] = "uniform",
    series_ids: list[str] | None = None,
) -> dict:
    """Re-plan the (s, S) replenishment policy under a different supplier lead time (1-28 days)
    or service level (0.5-0.995) and simulate it on the hold-out weeks.
    'uniform' (default) gives every SKU that service level; it had the lower hold-out cost.
    'optimised' gives each of 12 segments
    (demand rate x price) one level chosen by a MIP: least holding + lost-margin cost on the
    backtest weeks, with no more stock value than the uniform plan. Returns fill rate, stock,
    cost, and the change against the default plan (7 days, 0.95, same policy).
    Optionally limit to series_ids."""
    cfg, data = _cfg(), _planning()
    res = replenish.what_if(None, cfg, lead_time_days, service_level, policy, series_ids, data=data)
    base = replenish.what_if(None, cfg, cfg.lead_time_days, cfg.service_level, policy, series_ids, data=data)
    per_series = res.pop("_per_series")
    base.pop("_per_series")
    keys = ["sim_fill_rate", "sim_avg_stock_value", "sim_total_cost", "sim_lost_units"]
    res["change_vs_default"] = {k: round(res[k] - base[k], 4) for k in keys}
    if series_ids:
        res["per_series"] = _round(per_series.head(50).to_dict(orient="records"), 3)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
