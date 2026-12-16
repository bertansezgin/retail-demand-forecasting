# Databricks notebook source
# MAGIC %md
# MAGIC # Retail demand forecasting on Databricks (Free Edition, serverless)
# MAGIC
# MAGIC Runs the same pipeline as `uv run retail-forecast all` on a laptop:
# MAGIC M5 raw files -> canonical Delta tables + gap report -> features -> backtest -> replenishment scenarios.
# MAGIC
# MAGIC 1. Add this repository as a Git folder (Workspace -> Create -> Git folder).
# MAGIC 2. Open this notebook, attach **Serverless** compute, Run all.
# MAGIC 3. If the download cell cannot reach GitHub, upload `sales_train_evaluation.csv`, `calendar.csv`
# MAGIC    and `sell_prices.csv` to the volume path printed below (Catalog -> the volume -> Upload) and run again.
# MAGIC
# MAGIC Tables are written to `<catalog>.<schema>` as Delta; result files go to the volume.

# COMMAND ----------

# MAGIC %pip install -q lightgbm statsforecast "pulp>=2.8,<3"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "retail_forecast")
dbutils.widgets.text("n_items", "1000")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
n_items = int(dbutils.widgets.get("n_items"))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.files")
volume = f"/Volumes/{catalog}/{schema}/files"

# COMMAND ----------

import os
import sys
from pathlib import Path

repo_root = Path(os.getcwd()).parent  # this notebook lives in <repo>/databricks
sys.path.insert(0, str(repo_root / "src"))

from retail_forecast.config import load_config
from retail_forecast.download import download_m5, have_raw

cfg = load_config(
    raw_dir=Path(volume) / "raw",
    work_dir=Path(volume) / "work",
    uc_schema=f"{catalog}.{schema}",
    n_items=n_items,
)
print("raw files go to:", cfg.raw_dir)

# COMMAND ----------

if not have_raw(cfg.raw_dir):
    try:
        download_m5(cfg.raw_dir)
    except Exception as exc:  # outbound access can be restricted on serverless
        raise RuntimeError(
            f"Download failed ({exc}). Upload the three M5 CSV files to {cfg.raw_dir} and re-run."
        ) from exc

# COMMAND ----------

import json
from retail_forecast.pipeline import run_all

out = run_all(cfg, download=False)
print(json.dumps(out["timings"], indent=2))

# COMMAND ----------

import pandas as pd

display(pd.DataFrame(out["metrics"]["overall"])[["stage", "model", "wape", "bias", "series_wape_median"]])

# COMMAND ----------

display(spark.table(f"{catalog}.{schema}.features").limit(10))

# COMMAND ----------

scen = pd.DataFrame(out["replenishment"]["scenarios"])
display(scen[["policy", "lead_time_days", "service_level_target", "sim_fill_rate", "sim_avg_stock_value", "sim_total_cost"]])
