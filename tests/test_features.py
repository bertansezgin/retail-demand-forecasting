import numpy as np
from pyspark.sql import functions as F

from retail_forecast.features import FEATURES, MIN_LAG, add_features, build_grid
from retail_forecast.spark import read_table, read_table_pandas


def _features(spark, cfg, sales):
    return add_features(
        build_grid(sales, read_table(cfg, spark, "calendar")),
        read_table(cfg, spark, "calendar"),
        read_table(cfg, spark, "price"),
        read_table(cfg, spark, "item"),
    )


def test_no_feature_uses_the_last_27_days(run, spark):
    """Overwrite sales on days t-27 .. t; features on day t must not change."""
    cfg, _ = run
    sales = read_table(cfg, spark, "sales")
    t = 250
    tampered = sales.withColumn(
        "units", F.when(F.col("day") > t - MIN_LAG, F.lit(999)).otherwise(F.col("units"))
    )
    a = _features(spark, cfg, sales).where(F.col("day") == t).toPandas().sort_values("series_id")
    b = _features(spark, cfg, tampered).where(F.col("day") == t).toPandas().sort_values("series_id")
    num = [c for c in FEATURES if a[c].dtype.kind in "fi"]
    np.testing.assert_allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)


def test_lag_28_is_the_sale_28_days_earlier(run):
    cfg, _ = run
    feats = read_table_pandas(cfg, "features")
    s = feats[feats["series_id"] == feats["series_id"].iloc[0]].set_index("day").sort_index()
    for d in [120, 200, 260]:
        assert s.loc[d, "lag_28"] == s.loc[d - 28, "units"]


def test_future_rows_exist_for_every_series(run):
    cfg, _ = run
    feats = read_table_pandas(cfg, "features")
    future = feats[feats["units"].isna()]
    assert future.groupby("series_id").size().eq(cfg.horizon).all()
    assert future["lag_28"].notna().all()
