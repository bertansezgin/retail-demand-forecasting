import numpy as np
import pandas as pd
import pytest

from retail_forecast import replenish
from retail_forecast.config import load_config


def test_normal_loss_at_zero():
    assert replenish.normal_loss(np.array([0.0]))[0] == pytest.approx(0.398942, abs=1e-6)


def test_simulation_conserves_units_and_respects_lead_time():
    demand = np.array([[0, 5, 0, 0, 0, 0, 0, 0], [3, 3, 3, 3, 3, 3, 3, 3]], dtype=float)
    s, S = np.array([2, 4]), np.array([5, 10])
    sold, stock, orders = replenish.simulate(demand, s, S, lead_time=3)
    assert (stock >= 0).all()
    assert (sold <= demand).all()
    # series 0: sells 5 on day 1 (stock 0), orders 5, receives them on day 4
    np.testing.assert_array_equal(stock[0], [5, 0, 0, 0, 5, 5, 5, 5])
    assert orders[0] == 1


def test_mip_meets_the_target_with_less_stock_than_uniform():
    cfg = load_config()
    rng = np.random.default_rng(0)
    n = 300
    mu = rng.gamma(0.8, 1.5, n)
    sigma = mu * 2 + 0.3
    price = rng.uniform(1, 15, n)
    service, status = replenish.choose_service_levels(mu, sigma, price, 0.95, cfg, 7, 28)
    assert status == "Optimal"
    assert (mu / mu.sum() * service).sum() >= 0.95 - 1e-9
    opt = replenish.planned_stock_value(mu, sigma, price, replenish.norm.ppf(service), cfg).sum()
    uni = replenish.planned_stock_value(mu, sigma, price, np.full(n, replenish.norm.ppf(0.95)), cfg).sum()
    assert opt <= uni


def test_what_if_moves_stock_the_right_way(run):
    cfg, _ = run
    fc = pd.read_parquet(cfg.results_dir / "forecasts.parquet")
    lo = replenish.what_if(fc, cfg, lead_time_days=7, service_level=0.90, policy="uniform")
    hi = replenish.what_if(fc, cfg, lead_time_days=7, service_level=0.98, policy="uniform")
    long = replenish.what_if(fc, cfg, lead_time_days=14, service_level=0.90, policy="uniform")
    assert hi["planned_stock_value"] > lo["planned_stock_value"]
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
    assert all(r["solver_status"] in ("Optimal", "n/a") for r in rows)
