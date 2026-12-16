"""Replenishment: an (s, S) policy per SKU x store, service levels chosen by a
mixed-integer program (PuLP + CBC), judged by simulating the hold-out weeks.

Policy, reviewed daily, lost sales:
    s = ceil(mu * L + z * sigma_L)      reorder point
    S = s + ceil(mu * order_cycle)      order-up-to level
    when on-hand + on-order <= s, order S - (on-hand + on-order); it arrives L days later
where mu is the mean daily LightGBM forecast for the window, L the lead time,
z the service factor and sigma_L the forecast error over the lead time: the
RMSE of L-day sums of LightGBM backtest errors. Taking it from the backtest
keeps autocorrelated and biased errors in, instead of assuming sqrt(L) scaling.

Two ways to set z:
    uniform    every SKU gets the target service level
    optimised  SKUs are grouped into segments (demand-rate quartile x price
               tercile, 12 segments) and each segment gets one level from a
               grid. For every SKU and level the policy is simulated on the
               three backtest folds (sigma from the other two folds) to get
               holding cost, lost margin and average stock value. The MIP
               picks one level per segment to minimise holding + lost margin
               while keeping total stock value within what the uniform policy
               holds: the same money in stock, placed where it saves the most.
               Segments, not single SKUs: per-SKU cost estimates from three
               28-day folds of mostly intermittent demand are noisy, and a
               per-SKU MIP mostly fits that noise. Simulating instead of a
               normal-loss formula matters for the same intermittency.

Both are then simulated on the hold-out window, which neither the forecasts
nor the MIP saw. Costs are assumptions (M5 has none): holding = 25%/year of
price, a lost sale costs a 30% margin; both are in Config and are reported
with every result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

from .config import Config


@dataclass
class Window:
    origin_day: int
    mu: np.ndarray  # mean daily forecast per series
    price: np.ndarray
    demand: np.ndarray  # actual daily units, (n_series, days)


@dataclass
class PlanningData:
    series_ids: np.ndarray
    folds: list[Window]
    holdout: Window
    errors: np.ndarray  # LightGBM errors on the folds, (n_folds, n_series, days)


def _window(rows: pd.DataFrame, ids: pd.Index, fallback_price: pd.Series) -> Window:
    price = rows.groupby("series_id")["price"].mean().reindex(ids).fillna(fallback_price)
    demand = rows.pivot(index="series_id", columns="day", values="actual").reindex(ids)
    return Window(
        origin_day=int(rows["origin_day"].iloc[0]),
        mu=rows.groupby("series_id")["forecast"].mean().reindex(ids).fillna(0).to_numpy(),
        price=price.to_numpy(),
        demand=demand.fillna(0).to_numpy(),
    )


def planning_data(forecasts: pd.DataFrame) -> PlanningData:
    lgb = forecasts[forecasts["model"] == "lightgbm"]
    hold_rows = lgb[lgb["window"] == "holdout"]
    ids = pd.Index(sorted(hold_rows["series_id"].unique()))
    hold_price = hold_rows.groupby("series_id")["price"].mean().reindex(ids)
    hold_price = hold_price.fillna(hold_price.median())
    holdout = _window(hold_rows, ids, hold_price)
    folds, errors = [], []
    for name in sorted(w for w in lgb["window"].unique() if w.startswith("fold_")):
        rows = lgb[lgb["window"] == name]
        folds.append(_window(rows, ids, hold_price))
        e = rows.assign(err=rows["actual"] - rows["forecast"])
        e = e.pivot(index="series_id", columns="day", values="err").reindex(ids)
        errors.append(e.fillna(0).to_numpy())
    return PlanningData(series_ids=ids.to_numpy(), folds=folds, holdout=holdout, errors=np.stack(errors))


def sigma_over_lead_time(errors: np.ndarray, lead_time: int, exclude_fold: int | None = None) -> np.ndarray:
    """Per series RMSE of every L-day error sum inside each fold."""
    keep = [f for f in range(errors.shape[0]) if f != exclude_fold]
    e = errors[keep]
    c = np.concatenate([np.zeros(e.shape[:2] + (1,)), np.cumsum(e, axis=2)], axis=2)
    sums = c[:, :, lead_time:] - c[:, :, :-lead_time]  # (folds, n, days - L + 1)
    return np.sqrt((sums**2).mean(axis=(0, 2)))


def policy_levels(mu, sigma_l, service, cfg: Config, lead_time: int):
    z = norm.ppf(service)
    s = np.maximum(np.ceil(mu * lead_time + z * sigma_l - 1e-9), 0)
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
        arrivals[:, t + lead_time] += np.where(need, S - position, 0)
        orders += need
        end_stock[:, t] = on_hand
    return sold, end_stock, orders


@dataclass
class Outcome:
    """Per-series results of simulating one policy on one window."""

    demand: np.ndarray
    lost: np.ndarray
    avg_stock: np.ndarray
    stock_value: np.ndarray
    holding_cost: np.ndarray
    lost_margin: np.ndarray
    orders: np.ndarray
    s: np.ndarray
    S: np.ndarray

    @property
    def cost(self) -> np.ndarray:
        return self.holding_cost + self.lost_margin


def run_window(w: Window, sigma_l, service, cfg: Config, lead_time: int) -> Outcome:
    s, S = policy_levels(w.mu, sigma_l, service, cfg, lead_time)
    sold, end_stock, orders = simulate(w.demand, s, S, lead_time)
    daily_holding = w.price * cfg.holding_rate_per_year / 365.0
    avg_stock = end_stock.mean(axis=1)
    lost = (w.demand - sold).sum(axis=1)
    return Outcome(
        demand=w.demand.sum(axis=1),
        lost=lost,
        avg_stock=avg_stock,
        stock_value=avg_stock * w.price,
        holding_cost=end_stock.sum(axis=1) * daily_holding,
        lost_margin=lost * w.price * cfg.gross_margin,
        orders=orders,
        s=s,
        S=S,
    )


def fold_outcomes(data: PlanningData, service, cfg: Config, lead_time: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean cost and mean stock value per series over the folds (sigma from the other folds)."""
    cost, value = 0.0, 0.0
    for f, w in enumerate(data.folds):
        sigma = sigma_over_lead_time(data.errors, lead_time, exclude_fold=f)
        o = run_window(w, sigma, service, cfg, lead_time)
        cost, value = cost + o.cost, value + o.stock_value
    k = len(data.folds)
    return cost / k, value / k


def segments(data: PlanningData, cfg: Config) -> np.ndarray:
    """Segment id per series: demand-rate quantile x price quantile (from fold data only)."""
    n = len(data.series_ids)
    rate = np.mean([w.mu for w in data.folds], axis=0)
    price = np.mean([w.price for w in data.folds], axis=0)
    n_rate, n_price = (min(k, n) for k in cfg.segment_bins)

    def bins(x, k):
        return pd.qcut(pd.Series(x).rank(method="first"), k, labels=False).to_numpy()

    return bins(rate, n_rate) * n_price + bins(price, n_price)


def choose_service_levels(data: PlanningData, target: float, cfg: Config, lead_time: int):
    """MIP: one grid level per segment; min fold cost; stock value <= uniform policy's."""
    grid = np.array(cfg.service_grid)
    n, K = len(data.series_ids), len(grid)
    cost, value = np.zeros((n, K)), np.zeros((n, K))
    for j, level in enumerate(grid):
        cost[:, j], value[:, j] = fold_outcomes(data, np.full(n, level), cfg, lead_time)
    uniform_cost, uniform_value = fold_outcomes(data, np.full(n, target), cfg, lead_time)
    budget = float(uniform_value.sum())

    seg = segments(data, cfg)
    G = int(seg.max()) + 1
    C = np.array([cost[seg == g].sum(axis=0) for g in range(G)])
    V = np.array([value[seg == g].sum(axis=0) for g in range(G)])

    prob = pulp.LpProblem("service_levels", pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x_{g}_{j}", cat="Binary") for j in range(K)] for g in range(G)]
    prob += pulp.lpSum(C[g, j] * x[g][j] for g in range(G) for j in range(K))
    for g in range(G):
        prob += pulp.lpSum(x[g]) == 1
    prob += pulp.lpSum(V[g, j] * x[g][j] for g in range(G) for j in range(K)) <= budget
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60))
    chosen = np.array([max(range(K), key=lambda j: x[g][j].value() or 0) for g in range(G)])
    picked = np.arange(G), chosen
    return grid[chosen][seg], {
        "status": pulp.LpStatus[status],
        "segments": G,
        "levels_by_segment": [float(v) for v in grid[chosen]],
        "binary_variables": G * K,
        "fold_stock_value_budget": budget,
        "fold_stock_value": float(V[picked].sum()),
        "fold_cost": float(C[picked].sum()),
        "fold_cost_uniform": float(uniform_cost.sum()),
    }


def subset(data: PlanningData, series_ids: list[str] | None) -> PlanningData:
    if not series_ids:
        return data
    mask = np.isin(data.series_ids, series_ids)
    if not mask.any():
        raise ValueError("none of the requested series exist")

    def cut(w: Window) -> Window:
        return Window(w.origin_day, w.mu[mask], w.price[mask], w.demand[mask])

    return PlanningData(data.series_ids[mask], [cut(w) for w in data.folds], cut(data.holdout),
                        data.errors[:, mask])


def evaluate_policy(data: PlanningData, cfg: Config, lead_time: int, service_level: float,
                    policy: str = "optimised") -> dict:
    if not 1 <= lead_time <= cfg.horizon:
        raise ValueError(f"lead_time must be between 1 and {cfg.horizon} days")
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    n = len(data.series_ids)
    if policy == "uniform":
        service, solver = np.full(n, service_level), {"status": "n/a"}
    elif policy == "optimised":
        service, solver = choose_service_levels(data, service_level, cfg, lead_time)
    else:
        raise ValueError("policy must be 'uniform' or 'optimised'")

    w = data.holdout
    sigma = sigma_over_lead_time(data.errors, lead_time)
    o = run_window(w, sigma, service, cfg, lead_time)
    demand_total = o.demand.sum()
    return {
        "policy": policy,
        "lead_time_days": lead_time,
        "service_level_target": service_level,
        "series": int(n),
        "days": int(w.demand.shape[1]),
        "solver": solver,
        "sim_fill_rate": float(1 - o.lost.sum() / demand_total) if demand_total > 0 else float("nan"),
        "sim_lost_units": float(o.lost.sum()),
        "sim_avg_stock_units": float(o.avg_stock.sum()),
        "sim_avg_stock_value": float(o.stock_value.sum()),
        "sim_holding_cost": float(o.holding_cost.sum()),
        "sim_lost_margin": float(o.lost_margin.sum()),
        "sim_total_cost": float(o.cost.sum()),
        "sim_orders": int(o.orders.sum()),
        "_per_series": pd.DataFrame(
            {
                "series_id": data.series_ids,
                "mu": w.mu,
                "sigma_lead_time": sigma,
                "service_level": service,
                "s": o.s,
                "S": o.S,
                "demand": o.demand,
                "lost": o.lost,
                "avg_stock": o.avg_stock,
            }
        ),
    }


def what_if(forecasts: pd.DataFrame | None, cfg: Config, lead_time_days: int | None = None,
            service_level: float | None = None, policy: str = "optimised",
            series_ids: list[str] | None = None, data: PlanningData | None = None) -> dict:
    """Re-plan under a changed lead time or service level and simulate the hold-out weeks.
    Pass `data` (from planning_data) to skip rebuilding it from the forecasts."""
    data = subset(data if data is not None else planning_data(forecasts), series_ids)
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
