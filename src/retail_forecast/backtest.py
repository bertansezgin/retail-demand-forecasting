"""Rolling-origin backtest, a single scored hold-out, and the future forecast.

Timeline (H = first hold-out day, h = horizon = 28):

    ... | fold 1 | fold 2 | fold 3 | hold-out ("live") | future (no actuals)
        H-3h     H-2h     H-h      H                   last day + 1

Folds are used to compare models and to measure forecast error spread for the
inventory policy. The hold-out is scored once at the end, the way a model would
meet new weeks after deployment: if its error is far from the folds' error,
the backtest was too optimistic. The future window is the forecast the MCP
server returns.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pandas as pd

from .config import Config
from .metrics import per_series_wape, summarize
from .models import category_levels, lgbm_forecast_at_origin, run_baselines_spark
from .spark import read_table


@dataclass(frozen=True)
class Origins:
    folds: list[int]
    holdout: int
    future: int

    def labelled(self) -> dict[int, str]:
        lab = {o: f"fold_{i + 1}" for i, o in enumerate(self.folds)}
        lab[self.holdout] = "holdout"
        lab[self.future] = "future"
        return lab


def make_origins(last_actual_day: int, cfg: Config) -> Origins:
    holdout = last_actual_day - cfg.holdout_days + 1
    folds = [holdout - k * cfg.horizon for k in range(cfg.n_backtest_folds, 0, -1)]
    return Origins(folds=folds, holdout=holdout, future=last_actual_day + 1)


def load_features_pandas(spark, cfg: Config, first_day: int) -> pd.DataFrame:
    """Features from first_day on, as pandas with float32 numbers.

    Read as Parquet files rather than through toPandas(): collecting ~2.6M rows x
    60+ columns through the Spark driver exceeds spark.driver.maxResultSize
    (1 GB, and not settable on serverless). On Databricks the Delta table is
    first exported to Parquet in the volume.
    """
    if cfg.uc_schema:
        path = cfg.work_dir / "features_export"
        feats = read_table(cfg, spark, "features")
        feats.where(feats.day >= first_day).write.mode("overwrite").parquet(str(path))
    else:
        path = cfg.processed_dir / "features"
    df = pd.read_parquet(path, filters=[("day", ">=", first_day)])
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df


def run_backtest(spark, cfg: Config) -> dict:
    timings: dict[str, float] = {}
    sales = read_table(cfg, spark, "sales")
    last_day = sales.agg({"day": "max"}).collect()[0][0]
    origins = make_origins(last_day, cfg)
    labels = origins.labelled()
    all_origins = origins.folds + [origins.holdout, origins.future]

    t = time.perf_counter()
    base = run_baselines_spark(sales, all_origins, cfg)
    timings["baselines_spark_s"] = time.perf_counter() - t

    t = time.perf_counter()
    feats = load_features_pandas(spark, cfg, min(all_origins) - cfg.train_days)
    cats = category_levels(feats)
    lgbm_parts, final_models = [], {}
    for o in all_origins:
        fc, final_models = lgbm_forecast_at_origin(feats, o, cats, cfg)
        lgbm_parts.append(fc)
    timings["lightgbm_s"] = time.perf_counter() - t

    fc = pd.concat([base, *lgbm_parts], ignore_index=True)
    fc["window"] = fc["origin_day"].map(labels)
    actual = feats[["series_id", "day", "date", "units", "price", "cat_id", "dept_id", "store_id"]]
    fc = fc.merge(actual, on=["series_id", "day"], how="left").rename(columns={"units": "actual"})

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(cfg.results_dir / "forecasts.parquet", index=False)
    (cfg.work_dir / "models").mkdir(parents=True, exist_ok=True)
    for m, model in final_models.items():  # the models behind the future forecast
        model.save_model(str(cfg.work_dir / "models" / f"lightgbm_min_lag_{m}.txt"))

    scored = fc[fc["window"] != "future"]
    metrics = score(scored)
    metrics["origins"] = {labels[o]: int(o) for o in all_origins}
    metrics["timings"] = timings
    (cfg.results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def score(scored: pd.DataFrame) -> dict:
    scored = scored.assign(stage=scored["window"].where(scored["window"] == "holdout", "backtest"))
    overall = summarize(scored, ["stage", "model"]).merge(
        per_series_wape(scored, ["stage", "model"]), on=["stage", "model"]
    )
    by_fold = summarize(scored, ["window", "model"])
    by_cat = summarize(scored, ["stage", "cat_id", "model"])
    return {
        "overall": overall.to_dict(orient="records"),
        "by_window": by_fold.to_dict(orient="records"),
        "by_category": by_cat.to_dict(orient="records"),
    }
