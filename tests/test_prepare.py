import pandas as pd

from retail_forecast.spark import read_table_pandas


def test_canonical_tables_have_the_schema(run):
    cfg, _ = run
    cols = {
        "item": {"item_id", "dept_id", "cat_id"},
        "store": {"store_id", "state_id"},
        "calendar": {"day", "date", "week_id", "weekday", "month", "year", "event_name", "event_type", "snap"},
        "price": {"item_id", "store_id", "week_id", "price"},
        "sales": {"series_id", "item_id", "store_id", "day", "date", "units"},
    }
    for name, expected in cols.items():
        assert set(read_table_pandas(cfg, name).columns) == expected, name


def test_unpivot_keeps_every_post_launch_unit(run):
    cfg, _ = run
    wide = pd.read_csv(cfg.raw_dir / "sales_train_evaluation.csv")
    prices = pd.read_csv(cfg.raw_dir / "sell_prices.csv")
    cal = pd.read_csv(cfg.raw_dir / "calendar.csv")
    launch = prices.groupby(["item_id", "store_id"])["wm_yr_wk"].min().rename("launch").reset_index()
    long = wide.melt(id_vars=["item_id", "store_id"], value_vars=[c for c in wide if c.startswith("d_")],
                     var_name="d", value_name="units")
    long = long.merge(cal[["d", "wm_yr_wk"]], on="d").merge(launch, on=["item_id", "store_id"])
    expected = long[long["wm_yr_wk"] >= long["launch"]]
    sales = read_table_pandas(cfg, "sales")
    assert len(sales) == len(expected)
    assert sales["units"].sum() == expected["units"].sum()


def test_pre_launch_rows_are_dropped(run):
    cfg, _ = run
    sales = read_table_pandas(cfg, "sales")
    first_day = sales.groupby("series_id")["day"].min()
    # synthetic data: every third item (001, 004) launches late
    assert (first_day[first_day.index.str.startswith("FOODS_1_001")] > 1).all()
    assert (first_day[first_day.index.str.startswith("FOODS_1_002")] == 1).all()


def test_gap_report_finds_planted_problems(run):
    _, out = run
    rep = out["gap_report"]
    assert all(rep["checks"].values())
    assert rep["sales_kept"]["series"] == 12
    assert rep["pre_launch"]["rows_dropped"] > 0
    # the last synthetic item sells nothing in the final 35 days, in both stores
    assert rep["demand"]["series_with_zero_sales_in_last_window"] == 2


def test_mirror_layout_gives_the_same_tables(run, spark, tmp_path):
    """The downloaded mirror has no id/d columns and NA for missing; result must match."""
    from retail_forecast.prepare import build_canonical, load_raw
    from retail_forecast.synthetic import write_synthetic_m5

    cfg, _ = run
    raw = write_synthetic_m5(tmp_path / "raw", n_items=6, n_days=280, mirror_layout=True)
    tables = build_canonical(load_raw(spark, cfg.with_overrides(raw_dir=raw)), cfg)
    got = tables["sales"].toPandas().sort_values(["series_id", "day"]).reset_index(drop=True)
    want = read_table_pandas(cfg, "sales").sort_values(["series_id", "day"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got[want.columns], want, check_dtype=False)
    cal = tables["calendar"].toPandas()
    assert cal["day"].min() == 1 and cal["event_name"].notna().sum() == 5
