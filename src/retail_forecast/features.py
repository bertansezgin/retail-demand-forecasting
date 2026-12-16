"""Model features, built in PySpark with window functions.

Leakage rule: the forecast for a day d days after the origin may only use
sales from before the origin. The global model is therefore trained as four
direct models, one per forecast week: the week-w model only sees demand
features that are at least 7*w days old (min_lag = 7, 14, 21, 28), so it can
forecast its week without feeding forecasts back in. Each demand feature is
stored once per min_lag with a `__m<lag>` suffix; models.py picks the set it
needs. Price and calendar fields are treated as known in advance (planned
prices, holiday calendar), which matches how a retailer plans.

Windows are range-based on the integer day, so a missing day can never shift
a lag onto the wrong date.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window, functions as F

from .config import Config
from .spark import read_table, write_table

MIN_LAGS = (7, 14, 21, 28)
LAG_STEPS = [0, 7, 14, 21, 28]  # added to the min lag
ROLL_WINDOWS = [7, 28, 56, 112]

CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "event_type"]
DEMAND = (
    [f"lag_{k}" for k in LAG_STEPS]
    + ["dow_mean_4"]
    + [f"roll_mean_{n}" for n in ROLL_WINDOWS]
    + ["roll_std_28", "roll_zero_share_28"]
)
STATIC = (
    ["days_since_launch", "price", "price_rel_mean", "price_change_1w"]
    + ["weekday", "month", "day_of_month", "has_event", "snap"]
)
FEATURES = CATEGORICAL + DEMAND + STATIC


def stored(name: str, min_lag: int) -> str:
    return f"{name}__m{min_lag}"


def demand_columns(min_lag: int) -> list[str]:
    return [stored(c, min_lag) for c in DEMAND]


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

    for m in MIN_LAGS:
        for k in LAG_STEPS:
            df = df.withColumn(stored(f"lag_{k}", m), F.max("units").over(rng(-(m + k), -(m + k))))
        same_weekday = [stored(f"lag_{k}", m) for k in LAG_STEPS[:4]]  # m, m+7, m+14, m+21
        df = df.withColumn(stored("dow_mean_4", m), sum(F.col(c) for c in same_weekday) / 4)
        for n in ROLL_WINDOWS:
            df = df.withColumn(stored(f"roll_mean_{n}", m), F.avg("units").over(rng(-(m + n - 1), -m)))
        df = df.withColumn(stored("roll_std_28", m), F.stddev("units").over(rng(-(m + 27), -m)))
        df = df.withColumn(
            stored("roll_zero_share_28", m),
            F.avg((F.col("units") == 0).cast("double")).over(rng(-(m + 27), -m)),
        )
    df = df.withColumn("days_since_launch", F.col("day") - F.min("day").over(Window.partitionBy("series_id")))

    df = df.withColumn("price_rel_mean", F.col("price") / F.avg("price").over(rng(Window.unboundedPreceding, 0)))
    df = df.withColumn("price_change_1w", F.col("price") / F.max("price").over(rng(-7, -7)) - 1)

    df = df.withColumn("day_of_month", F.dayofmonth("date"))
    df = df.withColumn("has_event", F.col("event_name").isNotNull().cast("int"))
    df = df.fillna({"event_type": "none"})
    demand = [c for m in MIN_LAGS for c in demand_columns(m)]
    return df.select("series_id", "day", "date", "units", *CATEGORICAL, *demand, *STATIC)


def run_features(spark, cfg: Config) -> DataFrame:
    sales = read_table(cfg, spark, "sales")
    calendar = read_table(cfg, spark, "calendar")
    price = read_table(cfg, spark, "price")
    item = read_table(cfg, spark, "item")
    feats = add_features(build_grid(sales, calendar), calendar, price, item)
    write_table(cfg, feats, "features")
    return feats
