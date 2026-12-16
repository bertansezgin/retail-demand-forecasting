"""Model features, built in PySpark with window functions.

Leakage rule: every demand feature for day t uses sales from day t - 28 or
earlier. With a 28-day horizon this means one model can forecast all 28 days
from an origin without feeding its own forecasts back (direct, not recursive).
Price and calendar fields are treated as known in advance (planned prices,
holiday calendar), which matches how a retailer plans.

Windows are range-based on the integer day, so a missing day can never shift
a lag onto the wrong date.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window, functions as F

from .config import Config
from .spark import read_table, write_table

MIN_LAG = 28
LAGS = [28, 35, 42, 49, 56]
ROLL_WINDOWS = [7, 28, 56, 112]

CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "event_type"]
NUMERIC = (
    [f"lag_{k}" for k in LAGS]
    + ["dow_mean_4"]
    + [f"roll_mean_{n}" for n in ROLL_WINDOWS]
    + ["roll_std_28", "roll_zero_share_28", "days_since_launch"]
    + ["price", "price_rel_mean", "price_change_1w"]
    + ["weekday", "month", "day_of_month", "has_event", "snap"]
)
FEATURES = CATEGORICAL + NUMERIC


def build_grid(sales: DataFrame, calendar: DataFrame) -> DataFrame:
    """Actual rows plus future rows (units = null) up to the calendar end."""
    last_sales_day = sales.agg(F.max("day")).collect()[0][0]
    series = sales.select("series_id", "item_id", "store_id").distinct()
    future_days = calendar.where(F.col("day") > last_sales_day).select("day", "date")
    future = series.crossJoin(future_days).withColumn("units", F.lit(None).cast("int"))
    return sales.unionByName(future.select(sales.columns))


def add_features(grid: DataFrame, calendar: DataFrame, price: DataFrame, item: DataFrame) -> DataFrame:
    by_day = Window.partitionBy("series_id").orderBy("day")

    def rng(a: int, b: int):
        return by_day.rangeBetween(a, b)

    df = grid.join(calendar.drop("date"), "day").join(item, "item_id")
    df = df.join(price, ["item_id", "store_id", "week_id"], "left")
    # A sale day without a price row takes the last known price.
    df = df.withColumn(
        "price", F.last("price", ignorenulls=True).over(by_day.rowsBetween(Window.unboundedPreceding, 0))
    )

    for k in LAGS:
        df = df.withColumn(f"lag_{k}", F.max("units").over(rng(-k, -k)))
    df = df.withColumn("dow_mean_4", (F.col("lag_28") + F.col("lag_35") + F.col("lag_42") + F.col("lag_49")) / 4)
    for n in ROLL_WINDOWS:
        df = df.withColumn(f"roll_mean_{n}", F.avg("units").over(rng(-(MIN_LAG + n - 1), -MIN_LAG)))
    df = df.withColumn("roll_std_28", F.stddev("units").over(rng(-(MIN_LAG + 27), -MIN_LAG)))
    df = df.withColumn(
        "roll_zero_share_28",
        F.avg((F.col("units") == 0).cast("double")).over(rng(-(MIN_LAG + 27), -MIN_LAG)),
    )
    df = df.withColumn("days_since_launch", F.col("day") - F.min("day").over(Window.partitionBy("series_id")))

    df = df.withColumn("price_rel_mean", F.col("price") / F.avg("price").over(rng(Window.unboundedPreceding, 0)))
    df = df.withColumn("price_change_1w", F.col("price") / F.max("price").over(rng(-7, -7)) - 1)

    df = df.withColumn("day_of_month", F.dayofmonth("date"))
    df = df.withColumn("has_event", F.col("event_name").isNotNull().cast("int"))
    df = df.fillna({"event_type": "none"})
    return df.select("series_id", "day", "date", "units", *FEATURES)


def run_features(spark, cfg: Config) -> DataFrame:
    sales = read_table(cfg, spark, "sales")
    calendar = read_table(cfg, spark, "calendar")
    price = read_table(cfg, spark, "price")
    item = read_table(cfg, spark, "item")
    feats = add_features(build_grid(sales, calendar), calendar, price, item)
    write_table(cfg, feats, "features")
    return feats
