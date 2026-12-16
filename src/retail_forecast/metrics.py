"""Forecast error measures.

WAPE = sum |actual - forecast| / sum actual  (lower is better; scale-free, safe with zeros)
bias = (sum forecast - sum actual) / sum actual  (positive = over-forecast)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    denom = actual.sum()
    return float(np.abs(actual - forecast).sum() / denom) if denom > 0 else float("nan")


def bias(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    denom = actual.sum()
    return float((forecast.sum() - denom) / denom) if denom > 0 else float("nan")


def summarize(scored: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate WAPE and bias over all rows in each group."""
    g = scored.assign(abs_err=(scored["actual"] - scored["forecast"]).abs()).groupby(by)
    out = g.agg(
        actual=("actual", "sum"),
        forecast=("forecast", "sum"),
        abs_err=("abs_err", "sum"),
        rows=("actual", "size"),
    )
    out["wape"] = out["abs_err"] / out["actual"]
    out["bias"] = (out["forecast"] - out["actual"]) / out["actual"]
    return out.reset_index()


def per_series_wape(scored: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Median and 90th percentile of per-series WAPE (series with no sales are skipped)."""
    s = summarize(scored, by + ["series_id"])
    s = s[s["actual"] > 0]
    return (
        s.groupby(by)["wape"]
        .agg(series_wape_median="median", series_wape_p90=lambda x: x.quantile(0.9))
        .reset_index()
    )
