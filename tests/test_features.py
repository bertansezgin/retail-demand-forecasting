import numpy as np
import pytest
from pyspark.sql import functions as F

from retail_forecast.features import MIN_LAGS, add_features, build_grid, demand_columns
from retail_forecast.spark import read_table, read_table_pandas


def _features(spark, cfg, sales):
    return add_features(
        build_grid(sales, read_table(cfg, spark, "calendar")),
        read_table(cfg, spark, "calendar"),
        read_table(cfg, spark, "price"),
        read_table(cfg, spark, "item"),
    )


@pytest.mark.parametrize("min_lag", MIN_LAGS)
def test_demand_features_never_see_the_last_days(run, spark, min_lag):
    """Overwrite sales on days t-min_lag+1 .. t; that lag set must not change on day t."""
    cfg, _ = run
    sales = read_table(cfg, spark, "sales")
    t = 250
    tampered = sales.withColumn(
        "units", F.when(F.col("day") > t - min_lag, F.lit(999)).otherwise(F.col("units"))
    )
    cols = ["series_id", *demand_columns(min_lag)]
    a = _features(spark, cfg, sales).where(F.col("day") == t).select(cols).toPandas().sort_values("series_id")
    b = _features(spark, cfg, tampered).where(F.col("day") == t).select(cols).toPandas().sort_values("series_id")
    np.testing.assert_allclose(a[cols[1:]].to_numpy(float), b[cols[1:]].to_numpy(float), equal_nan=True)
    # and the test has teeth: a shorter lag set does see the change
    if min_lag > min(MIN_LAGS):
        short = ["series_id", *demand_columns(min(MIN_LAGS))]
        c = _features(spark, cfg, tampered).where(F.col("day") == t).select(short).toPandas().sort_values("series_id")
        d = _features(spark, cfg, sales).where(F.col("day") == t).select(short).toPandas().sort_values("series_id")
        assert not np.allclose(c[short[1:]].to_numpy(float), d[short[1:]].to_numpy(float), equal_nan=True)


def test_lag_28_is_the_sale_28_days_earlier(run):
    cfg, _ = run
    feats = read_table_pandas(cfg, "features")
    s = feats[feats["series_id"] == feats["series_id"].iloc[0]].set_index("day").sort_index()
    for d in [120, 200, 260]:
        assert s.loc[d, "lag_0__m28"] == s.loc[d - 28, "units"]
        assert s.loc[d, "lag_7__m7"] == s.loc[d - 14, "units"]


def test_future_rows_exist_for_every_series(run):
    cfg, _ = run
    feats = read_table_pandas(cfg, "features")
    future = feats[feats["units"].isna()]
    assert future.groupby("series_id").size().eq(cfg.horizon).all()
    assert future["lag_0__m28"].notna().all()
