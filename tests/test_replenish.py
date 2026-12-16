import numpy as np
import pandas as pd
import pytest

from retail_forecast import replenish
from retail_forecast.config import load_config


def test_simulation_conserves_units_and_respects_lead_time():
    demand = np.array([[0, 5, 0, 0, 0, 0, 0, 0], [3, 3, 3, 3, 3, 3, 3, 3]], dtype=float)
    s, S = np.array([2, 4]), np.array([5, 10])
    sold, stock, orders = replenish.simulate(demand, s, S, lead_time=3)
    assert (stock >= 0).all()
    assert (sold <= demand).all()
    # series 0: sells 5 on day 1 (stock 0), orders 5, receives them on day 4
    np.testing.assert_array_equal(stock[0], [5, 0, 0, 0, 5, 5, 5, 5])
    assert orders[0] == 1


def test_sigma_is_the_rmse_of_lead_time_sums():
    errors = np.array([[[1.0, -1.0, 2.0, 0.0]], [[0.0, 0.0, 0.0, 3.0]]])  # 2 folds, 1 series
    # L=2 sums: fold 1 -> 0, 1, 2; fold 2 -> 0, 0, 3
    assert replenish.sigma_over_lead_time(errors, 2)[0] == pytest.approx(np.sqrt((0 + 1 + 4 + 0 + 0 + 9) / 6))
    assert replenish.sigma_over_lead_time(errors, 2, exclude_fold=1)[0] == pytest.approx(np.sqrt(5 / 3))


def test_mip_keeps_the_stock_budget_and_beats_uniform_on_the_folds(run):
    cfg, _ = run
    data = replenish.planning_data(pd.read_parquet(cfg.results_dir / "forecasts.parquet"))
    service, info = replenish.choose_service_levels(data, 0.95, cfg, 7)
    assert info["status"] == "Optimal"
    assert info["fold_stock_value"] <= info["fold_stock_value_budget"] + 1e-6
    # uniform at 0.95 is feasible, so the optimum can only be cheaper on the folds
    if 0.95 in cfg.service_grid:
        assert info["fold_cost"] <= info["fold_cost_uniform"] + 1e-6
    assert len(np.unique(service)) <= info["segments"]


def test_what_if_moves_stock_the_right_way(run):
    cfg, _ = run
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    lo = replenish.what_if(fc, cfg, lead_time_days=7, service_level=0.90, policy="uniform")
    hi = replenish.what_if(fc, cfg, lead_time_days=7, service_level=0.98, policy="uniform")
    long = replenish.what_if(fc, cfg, lead_time_days=14, service_level=0.90, policy="uniform")
    assert hi["sim_avg_stock_value"] > lo["sim_avg_stock_value"]
    assert long["sim_avg_stock_value"] > lo["sim_avg_stock_value"]
    for r in (lo, hi, long):
        assert 0 <= r["sim_fill_rate"] <= 1


def test_what_if_rejects_bad_input(run):
    cfg, _ = run
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    with pytest.raises(ValueError):
        replenish.what_if(fc, cfg, lead_time_days=60)
    with pytest.raises(ValueError):
        replenish.what_if(fc, cfg, service_level=1.2)


def test_pipeline_wrote_the_scenario_grid(run):
    _, out = run
    rows = out["replenishment"]["scenarios"]
    assert len(rows) == 3 * 3 * 2
    assert all(r["solver"]["status"] in ("Optimal", "n/a") for r in rows)
