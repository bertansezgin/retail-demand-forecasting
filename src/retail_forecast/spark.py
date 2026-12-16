"""Spark session and table I/O that work the same locally and on Databricks.

Databricks Free Edition runs serverless compute through Spark Connect, so the
pipeline avoids the APIs that are not available there: no SparkContext, no
RDDs, no .cache()/.persist().
"""

from __future__ import annotations

import os
import sys

from .config import Config


def on_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark():
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    if on_databricks():
        return SparkSession.builder.getOrCreate()
    # Local mode: Python workers must use this interpreter (pandas UDFs need
    # the same packages as the driver).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (
        SparkSession.builder.master(os.environ.get("RF_SPARK_MASTER", "local[*]"))
        .appName("retail-forecast")
        .config("spark.driver.memory", os.environ.get("RF_SPARK_MEMORY", "6g"))
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def table_path(cfg: Config, name: str) -> str:
    return str(cfg.processed_dir / name)


def write_table(cfg: Config, df, name: str) -> None:
    """Delta table in Unity Catalog when uc_schema is set, else Parquet."""
    if cfg.uc_schema:
        df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
            f"{cfg.uc_schema}.{name}"
        )
    else:
        df.write.mode("overwrite").parquet(table_path(cfg, name))


def read_table(cfg: Config, spark, name: str):
    if cfg.uc_schema:
        return spark.table(f"{cfg.uc_schema}.{name}")
    return spark.read.parquet(table_path(cfg, name))


def read_table_pandas(cfg: Config, name: str, spark=None):
    """Small tables are read straight into pandas (no Spark needed locally)."""
    import pandas as pd

    if cfg.uc_schema:
        spark = spark or get_spark()
        return spark.table(f"{cfg.uc_schema}.{name}").toPandas()
    return pd.read_parquet(table_path(cfg, name))
