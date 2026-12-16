"""Replenishment: (s, S) inventory policy per SKU x store, service levels chosen
by a mixed-integer program (PuLP + CBC), checked by simulating the hold-out weeks.

Planning inputs, all known at the hold-out origin:
    mu      mean daily LightGBM forecast for the hold-out window
    sigma_L error spread over the lead time: RMSE of L-day sums of the
            LightGBM backtest errors (folds only), so autocorrelated and biased
            errors are included instead of assuming sqrt(L) scaling
    price   mean selling price in the window

Policy, reviewed daily, lost sales:
    s = ceil(mu * L + z * sigma_L)      reorder point
    S = s + ceil(mu * order_cycle)      order-up-to level
    when on-hand + on-order <= s, order S - (on-hand + on-order); it arrives L days later

Service-level choice: each SKU gets one cycle service level from a grid. The
MIP minimises the planned stock value (price x (safety stock + half an order
cycle)) subject to a demand-weighted average service level >= target, so the
target is reached with the least money tied up in stock. "uniform" gives every
SKU the target itself. Both are then simulated on the hold-out actuals, which
the planner never saw, and scored on fill rate, stock and cost.

Costs are assumptions (M5 has none): holding = 25%/year of price, a lost sale
costs a 30% margin. They are in Config and reported next to every result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

from .config import Config


@dataclass
class PlanningData:
    series: pd.DataFrame  # series_id, mu, price (one row per series)
    demand: np.ndarray  # actual daily units in the hold-out, shape (n_series, T)
    residuals: pd.DataFrame  # series_id, origin_day, day, error (backtest folds)


def planning_data(forecasts: pd.DataFrame) -> PlanningData:
    lgb = forecasts[forecasts["model"] == "lightgbm"]
    hold = lgb[lgb["window"] == "holdout"].sort_values(["series_id", "day"])
    series = (
        hold.groupby("series_id")
        .agg(mu=("forecast", "mean"), price=("price", "mean"))
        .reset_index()
    )
    demand = (
        hold.pivot(index="series_id", columns="day", values="actual")
        .reindex(series["series_id"])
        .fillna(0)
        .to_numpy()
    )
    folds = lgb[lgb["window"].str.startswith("fold_")]
    residuals = folds.assign(error=folds["actual"] - folds["forecast"])[
        ["series_id", "origin_day", "day", "error"]
    ]
    return PlanningData(series=series, demand=demand, residuals=residuals)


def sigma_over_lead_time(residuals: pd.DataFrame, series_ids: pd.Series, lead_time: int) -> np.ndarray:
    """RMSE of L-day error sums inside each backtest fold, per series."""
    r = residuals.sort_values(["series_id", "origin_day", "day"])
    sums = (
        r.groupby(["series_id", "origin_day"])["error"]
        .rolling(lead_time, min_periods=lead_time)
        .sum()
        .dropna()
    )
    rmse = (sums.pow(2).groupby(level="series_id").mean()) ** 0.5
    return rmse.reindex(series_ids).fillna(0.0).to_numpy()


def normal_loss(z: np.ndarray) -> np.ndarray:
    """E[(X - z)+] for X ~ N(0, 1)."""
    return norm.pdf(z) - z * (1 - norm.cdf(z))


def expected_costs(mu, sigma_l, price, z, cfg: Config, lead_time: int, days: int):
    """Expected holding and lost-margin cost over `days` for service factor z."""
    q = np.maximum(mu * cfg.order_cycle_days, 1e-9)
    h = price * cfg.holding_rate_per_year / 365.0
    margin = price * cfg.gross_margin
    safety = z * sigma_l
    holding = h * (np.maximum(safety, 0) + q / 2) * days
    cycles = days / cfg.order_cycle_days
    shortage = margin * sigma_l * normal_loss(z) * cycles
    return holding, shortage


def planned_stock_value(mu, sigma_l, price, z, cfg: Config):
    """Average stock value the policy plans to hold: safety stock + half an order cycle."""
    return price * (np.maximum(z * sigma_l, 0) + mu * cfg.order_cycle_days / 2)


def choose_service_levels(
    mu: np.ndarray, sigma_l: np.ndarray, price: np.ndarray, target: float, cfg: Config,
    lead_time: int, days: int,
) -> tuple[np.ndarray, str]:
    """MIP: one service level per series; demand-weighted average >= target; min planned stock value."""
    grid = np.array(cfg.service_grid)
    if target > grid.max():
        raise ValueError(f"service level target {target} is above the grid maximum {grid.max()}")
    z_grid = norm.ppf(grid)
    n, k = len(mu), len(grid)
    weights = mu / mu.sum() if mu.sum() > 0 else np.full(n, 1.0 / n)
    cost = np.zeros((n, k))
    for j, z in enumerate(z_grid):
        cost[:, j] = planned_stock_value(mu, sigma_l, price, np.full(n, z), cfg)

    prob = pulp.LpProblem("service_levels", pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for j in range(k)] for i in range(n)]
    prob += pulp.lpSum(cost[i, j] * x[i][j] for i in range(n) for j in range(k))
    for i in range(n):
        prob += pulp.lpSum(x[i]) == 1
    prob += pulp.lpSum(weights[i] * grid[j] * x[i][j] for i in range(n) for j in range(k)) >= min(target + 1e-6, float(grid.max()))  # CBC tolerance
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60, gapRel=1e-4))
    chosen = np.array([max(range(k), key=lambda j: x[i][j].value() or 0) for i in range(n)])
    return grid[chosen], pulp.LpStatus[status]


def policy_levels(mu, sigma_l, service, cfg: Config, lead_time: int):
    z = norm.ppf(service)
    s = np.ceil(mu * lead_time + z * sigma_l - 1e-9)
    s = np.maximum(s, 0)
    S = s + np.ceil(mu * cfg.order_cycle_days - 1e-9)
    return s.astype(int), S.astype(int)


def simulate(demand: np.ndarray, s: np.ndarray, S: np.ndarray, lead_time: int):
    """Daily review, lost sales, start at S with nothing on order. Vectorised over series."""
    n, T = demand.shape
    on_hand = S.astype(float).copy()
    arrivals = np.zeros((n, T + lead_time + 1))
    sold = np.zeros((n, T))
    end_stock = np.zeros((n, T))
    orders = np.zeros(n)
    for t in range(T):
        on_hand += arrivals[:, t]
        sold[:, t] = np.minimum(on_hand, demand[:, t])
        on_hand -= sold[:, t]
        position = on_hand + arrivals[:, t + 1 :].sum(axis=1)
        need = (position <= s) & (S > position)
        qty = np.where(need, S - position, 0)
        arrivals[:, t + lead_time] += qty
        orders += need
        end_stock[:, t] = on_hand
    return sold, end_stock, orders


def evaluate_policy(data: PlanningData, cfg: Config, lead_time: int, service_level: float,
                    policy: str = "optimised") -> dict:
    if not 1 <= lead_time <= cfg.horizon:
        raise ValueError(f"lead_time must be between 1 and {cfg.horizon} days")
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    mu = data.series["mu"].to_numpy()
    price = data.series["price"].to_numpy()
    sigma_l = sigma_over_lead_time(data.residuals, data.series["series_id"], lead_time)
    days = data.demand.shape[1]

    if policy == "uniform":
        service, solver = np.full(len(mu), service_level), "n/a"
    elif policy == "optimised":
        service, solver = choose_service_levels(mu, sigma_l, price, service_level, cfg, lead_time, days)
    else:
        raise ValueError("policy must be 'uniform' or 'optimised'")

    z = norm.ppf(service)
    exp_hold, exp_short = expected_costs(mu, sigma_l, price, z, cfg, lead_time, days)
    s, S = policy_levels(mu, sigma_l, service, cfg, lead_time)
    sold, end_stock, orders = simulate(data.demand, s, S, lead_time)

    demand_total = data.demand.sum()
    lost = data.demand - sold
    h = price * cfg.holding_rate_per_year / 365.0
    holding_cost = float((end_stock * h[:, None]).sum())
    lost_margin = float((lost * (price * cfg.gross_margin)[:, None]).sum())
    weights = mu / mu.sum() if mu.sum() > 0 else np.full(len(mu), 1 / len(mu))
    return {
        "policy": policy,
        "lead_time_days": lead_time,
        "service_level_target": service_level,
        "series": int(len(mu)),
        "days": int(days),
        "solver_status": solver,
        "weighted_service_level_planned": float((weights * service).sum()),
        "planned_stock_value": float(planned_stock_value(mu, sigma_l, price, z, cfg).sum()),
        "expected_cost": float(exp_hold.sum() + exp_short.sum()),
        "sim_fill_rate": float(sold.sum() / demand_total) if demand_total > 0 else float("nan"),
        "sim_lost_units": float(lost.sum()),
        "sim_avg_stock_units": float(end_stock.mean(axis=1).sum()),
        "sim_avg_stock_value": float((end_stock.mean(axis=1) * price).sum()),
        "sim_holding_cost": holding_cost,
        "sim_lost_margin": lost_margin,
        "sim_total_cost": holding_cost + lost_margin,
        "sim_orders": int(orders.sum()),
        "_per_series": pd.DataFrame(
            {
                "series_id": data.series["series_id"],
                "mu": mu,
                "sigma_lead_time": sigma_l,
                "service_level": service,
                "s": s,
                "S": S,
                "demand": data.demand.sum(axis=1),
                "lost": lost.sum(axis=1),
                "avg_stock": end_stock.mean(axis=1),
            }
        ),
    }


def subset(data: PlanningData, series_ids: list[str] | None) -> PlanningData:
    if not series_ids:
        return data
    mask = data.series["series_id"].isin(series_ids).to_numpy()
    if not mask.any():
        raise ValueError("none of the requested series exist")
    keep = data.series[mask].reset_index(drop=True)
    return PlanningData(
        series=keep,
        demand=data.demand[mask],
        residuals=data.residuals[data.residuals["series_id"].isin(keep["series_id"])],
    )


def what_if(forecasts: pd.DataFrame, cfg: Config, lead_time_days: int | None = None,
            service_level: float | None = None, policy: str = "optimised",
            series_ids: list[str] | None = None) -> dict:
    """Recompute the policy under a changed lead time or service level and simulate it."""
    data = subset(planning_data(forecasts), series_ids)
    res = evaluate_policy(
        data, cfg,
        lead_time=lead_time_days or cfg.lead_time_days,
        service_level=service_level or cfg.service_level,
        policy=policy,
    )
    res["assumptions"] = {
        "holding_rate_per_year": cfg.holding_rate_per_year,
        "gross_margin": cfg.gross_margin,
        "order_cycle_days": cfg.order_cycle_days,
    }
    return res
