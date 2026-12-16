"""Raw M5 files -> small canonical schema, in PySpark.

Raw M5 layout (one row per item x store, one column per day d_1 .. d_1941):
    sales_train_evaluation.csv  [id,] item_id, dept_id, cat_id, store_id, state_id, d_1 ...
    calendar.csv                date, wm_yr_wk, weekday, wday, month, year, [d,]
                                event_name_1, event_type_1, event_name_2, event_type_2,
                                snap_CA, snap_TX, snap_WI
The Kaggle files have the `id` and `d` columns; the public mirror used by
download.py drops them and writes missing values as NA. Both are accepted:
without `d`, the day number is counted from the first calendar date (d_1).
    sell_prices.csv             store_id, item_id, wm_yr_wk, sell_price

Canonical tables written by this module:
    item      item_id, dept_id, cat_id
    store     store_id, state_id
    calendar  day, date, week_id, weekday, month, year, event_name, event_type, snap
    price     item_id, store_id, week_id, price
    sales     series_id, item_id, store_id, day, date, units   (only days the item was on sale)
"""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, functions as F, types as T

from .config import Config
from .spark import read_table, write_table

SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class RawData:
    sales_wide: DataFrame  # selected state and items, still wide
    calendar: DataFrame
    prices: DataFrame
    day_columns: list[str]
    n_raw_series: int


def _read_csv(spark, path: str, schema=None) -> DataFrame:
    reader = spark.read.option("header", "true").option("nullValue", "NA")
    if schema is not None:
        reader = reader.schema(schema)
    else:
        reader = reader.option("inferSchema", "true")
    return reader.csv(path)


def sales_schema(header: list[str]) -> T.StructType:
    """Explicit schema: inferring types over ~1,950 columns is slow."""
    fields = [T.StructField(c, T.StringType()) for c in header if c in ID_COLS]
    fields += [T.StructField(c, T.IntegerType()) for c in header if c.startswith("d_")]
    return T.StructType(fields)


def read_header(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [c.strip().strip('"') for c in fh.readline().strip().split(",")]


def load_raw(spark, cfg: Config) -> RawData:
    raw = str(cfg.raw_dir)
    header = read_header(f"{raw}/{SALES_FILE}")
    day_cols = [c for c in header if c.startswith("d_")]
    sales_all = _read_csv(spark, f"{raw}/{SALES_FILE}", sales_schema(header))
    n_raw_series = sales_all.count()

    state_sales = sales_all.where(F.col("state_id") == cfg.state_id)
    # Stable item sample: order distinct items by a seeded hash, keep n.
    items = (
        state_sales.select("item_id")
        .distinct()
        .withColumn("h", F.xxhash64(F.lit(cfg.sample_seed), F.col("item_id")))
        .orderBy("h", "item_id")
        .limit(cfg.n_items)
        .select("item_id")
    )
    sales_wide = state_sales.join(items, "item_id", "inner")

    calendar = _read_csv(spark, f"{raw}/{CALENDAR_FILE}")
    prices = _read_csv(
        spark,
        f"{raw}/{PRICES_FILE}",
        T.StructType(
            [
                T.StructField("store_id", T.StringType()),
                T.StructField("item_id", T.StringType()),
                T.StructField("wm_yr_wk", T.IntegerType()),
                T.StructField("sell_price", T.DoubleType()),
            ]
        ),
    )
    return RawData(sales_wide, calendar, prices, day_cols, n_raw_series)


def canonical_calendar(raw: RawData, cfg: Config) -> DataFrame:
    snap_col = f"snap_{cfg.state_id}"
    cal = raw.calendar.withColumn("date", F.to_date("date"))
    if "d" in cal.columns:
        day = F.expr("cast(substring(d, 3) as int)")
    else:
        first = cal.agg(F.min("date")).collect()[0][0]
        day = F.datediff("date", F.lit(first)) + 1
    return cal.select(
        day.cast("int").alias("day"),
        F.to_date("date").alias("date"),
        F.col("wm_yr_wk").cast("int").alias("week_id"),
        F.col("wday").cast("int").alias("weekday"),  # 1 = Saturday in M5
        F.col("month").cast("int").alias("month"),
        F.col("year").cast("int").alias("year"),
        F.coalesce("event_name_1", "event_name_2").alias("event_name"),
        F.coalesce("event_type_1", "event_type_2").alias("event_type"),
        F.col(snap_col).cast("int").alias("snap"),
    )


def unpivot_sales(raw: RawData) -> DataFrame:
    """Wide -> long: one row per series and day, all days (pre-launch zeros included)."""
    long = raw.sales_wide.unpivot(
        ["item_id", "store_id"], raw.day_columns, "d", "units"
    )
    return long.select(
        F.concat_ws("_", "item_id", "store_id").alias("series_id"),
        "item_id",
        "store_id",
        F.expr("cast(substring(d, 3) as int)").alias("day"),
        F.col("units").cast("int").alias("units"),
    )


def first_price_week(prices: DataFrame) -> DataFrame:
    return prices.groupBy("item_id", "store_id").agg(F.min("week_id").alias("launch_week"))


def build_canonical(raw: RawData, cfg: Config) -> dict[str, DataFrame]:
    """Lazy canonical tables (nothing is computed until they are written)."""
    calendar = canonical_calendar(raw, cfg)
    item = raw.sales_wide.select("item_id", "dept_id", "cat_id").distinct()
    store = raw.sales_wide.select("store_id", "state_id").distinct()
    price = (
        raw.prices.join(item.select("item_id"), "item_id")
        .join(store.select("store_id"), "store_id")
        .select(
            "item_id",
            "store_id",
            F.col("wm_yr_wk").alias("week_id"),
            F.col("sell_price").alias("price"),
        )
    )
    long = unpivot_sales(raw).join(calendar.select("day", "date", "week_id"), "day")
    launch = first_price_week(price)
    # An item has no price before its first week on sale; the zeros there are
    # "not in assortment", not "no demand", so those rows are dropped.
    sales = (
        long.join(launch, ["item_id", "store_id"], "left")
        .where(F.col("launch_week").isNotNull() & (F.col("week_id") >= F.col("launch_week")))
        .select("series_id", "item_id", "store_id", "day", "date", "units")
    )
    return {
        "item": item,
        "store": store,
        "calendar": calendar,
        "price": price,
        "sales": sales,
    }


def run_prepare(spark, cfg: Config) -> dict:
    """Write the canonical tables, then hand them back read from storage.

    Re-reading matters: without caching (not available on serverless), every
    later action on the in-memory lineage would parse the raw CSVs again.
    """
    raw = load_raw(spark, cfg)
    tables = build_canonical(raw, cfg)
    for name in ["item", "store", "calendar", "price", "sales"]:
        write_table(cfg, tables[name], name)
    selected = raw.sales_wide.count()
    out = {name: read_table(cfg, spark, name) for name in ["item", "store", "calendar", "price", "sales"]}
    out["_raw_stats"] = {
        "series_in_file": raw.n_raw_series,
        "series_selected": selected,
        "day_columns": len(raw.day_columns),
        "calendar_rows": raw.calendar.count(),
        "price_rows_in_file": raw.prices.count(),
    }
    return out
