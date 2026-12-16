"""End-to-end run: download -> prepare + profile -> features -> backtest -> replenishment."""

from __future__ import annotations

import json
import time

import pandas as pd

from . import backtest, features, prepare, profile, replenish
from .config import Config
from .download import download_m5
from .spark import get_spark, on_databricks

WHAT_IF_LEAD_TIMES = (3, 7, 14)
WHAT_IF_SERVICE = (0.90, 0.95, 0.98)


def run_replenishment(cfg: Config) -> dict:
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    data = replenish.planning_data(fc)
    rows = []
    for lead in WHAT_IF_LEAD_TIMES:
        for sl in WHAT_IF_SERVICE:
            for pol in ("uniform", "optimised"):
                t = time.perf_counter()
                r = replenish.what_if(None, cfg, lead_time_days=lead, service_level=sl, policy=pol, data=data)
                per_series = r.pop("_per_series")
                r["seconds"] = time.perf_counter() - t
                rows.append(r)
                if lead == cfg.lead_time_days and sl == cfg.service_level:
                    per_series.to_parquet(cfg.results_dir / f"policy_{pol}.parquet", index=False)
    out = {"scenarios": rows}
    (cfg.results_dir / "replenishment.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def run_all(cfg: Config, download: bool = True) -> dict:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    if download and not on_databricks():
        download_m5(cfg.raw_dir)
    spark = get_spark()
    if not on_databricks():
        spark.sparkContext.setLogLevel("ERROR")

    t = time.perf_counter()
    tables = prepare.run_prepare(spark, cfg)
    report = profile.build_gap_report(tables, cfg)
    profile.write_gap_report(report, cfg)
    timings["prepare_and_profile_s"] = time.perf_counter() - t

    t = time.perf_counter()
    features.run_features(spark, cfg)
    timings["features_s"] = time.perf_counter() - t

    t = time.perf_counter()
    metrics = backtest.run_backtest(spark, cfg)
    timings["backtest_s"] = time.perf_counter() - t

    t = time.perf_counter()
    repl = run_replenishment(cfg)
    timings["replenishment_s"] = time.perf_counter() - t
    timings["total_s"] = time.perf_counter() - t0
    (cfg.results_dir / "timings.json").write_text(json.dumps(timings, indent=2))
    return {"gap_report": report, "metrics": metrics, "replenishment": repl, "timings": timings}
