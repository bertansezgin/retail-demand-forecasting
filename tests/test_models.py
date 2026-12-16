import numpy as np
import pandas as pd
import pytest

from retail_forecast.backtest import make_origins
from retail_forecast.config import load_config
from retail_forecast.metrics import bias, wape
from retail_forecast.models import ets, seasonal_naive


def test_seasonal_naive_repeats_last_week():
    h = np.arange(14, dtype=float)
    np.testing.assert_array_equal(seasonal_naive(h, 10), [7, 8, 9, 10, 11, 12, 13, 7, 8, 9])


def test_ets_is_finite_and_non_negative():
    rng = np.random.default_rng(1)
    fc = ets(rng.poisson(0.4, 200).astype(float), 28)
    assert fc.shape == (28,) and np.isfinite(fc).all() and (fc >= 0).all()
    np.testing.assert_array_equal(ets(np.full(50, 3.0), 5), np.full(5, 3.0))


def test_wape_and_bias():
    assert wape([10, 0, 10], [8, 2, 10]) == pytest.approx(0.2)
    assert bias([10, 0, 10], [8, 2, 10]) == pytest.approx(0.0)
    assert bias([10, 10], [15, 15]) == pytest.approx(0.5)


def test_origins_tile_the_timeline():
    cfg = load_config()
    o = make_origins(1941, cfg)
    assert o.holdout == 1914 and o.future == 1942
    assert o.folds == [1830, 1858, 1886]
    assert o.folds[-1] + cfg.horizon == o.holdout


def test_every_model_forecasts_every_window(run):
    cfg, _ = run
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    counts = fc.groupby(["window", "model"]).size().unstack()
    assert set(counts.columns) == {"seasonal_naive", "ets", "lightgbm", "lightgbm_lag28"}
    assert counts.nunique().eq(1).all()  # every model forecasts the same rows
    assert set(counts.index) == {"fold_1", "fold_2", "fold_3", "holdout", "future"}
    assert (fc["day"] >= fc["origin_day"]).all()
    assert (fc["day"] < fc["origin_day"] + cfg.horizon).all()
    assert fc.loc[fc["window"] != "future", "actual"].notna().all()


def test_metrics_cover_backtest_and_holdout(run):
    _, out = run
    overall = pd.DataFrame(out["metrics"]["overall"])
    assert set(overall["stage"]) == {"backtest", "holdout"}
    assert overall["wape"].between(0, 5).all()


def test_weekly_models_cover_the_horizon_once(run):
    cfg, _ = run
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    lgb = fc[fc["model"] == "lightgbm"]
    assert not lgb.duplicated(["series_id", "origin_day", "day"]).any()
    assert set(lgb["day"] - lgb["origin_day"]) == set(range(cfg.horizon))
