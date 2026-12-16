"""Run settings in one place.

Every number that shapes a result (which state, how many items, horizon,
folds, cost assumptions) lives here so the measurement script, the tests and
the Databricks notebook all read the same values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    # --- where things live -------------------------------------------------
    raw_dir: Path = REPO_ROOT / "data" / "raw"
    work_dir: Path = REPO_ROOT / "artifacts"
    # On Databricks, set a Unity Catalog schema ("catalog.schema") and the
    # canonical tables are written as Delta tables there instead of Parquet.
    uc_schema: str | None = None

    # --- data subset --------------------------------------------------------
    state_id: str = "TX"
    # Items are picked with a stable hash of item_id, so the same items are
    # chosen on every machine. 1000 items x 3 TX stores = 3000 series.
    n_items: int = 1000
    sample_seed: int = 7

    # --- forecasting --------------------------------------------------------
    horizon: int = 28  # days forecast from each origin (the M5 horizon)
    n_backtest_folds: int = 3  # rolling origins before the hold-out window
    holdout_days: int = 28  # last days, scored once at the end ("live")
    train_days: int = 730  # history used by the global model at each origin
    ets_fit_days: int = 365  # history used by the per-series ETS fits
    season_length: int = 7
    lgbm_rounds: int = 600
    lgbm_params: dict = field(
        default_factory=lambda: {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "learning_rate": 0.05,
            "num_leaves": 127,
            "min_data_in_leaf": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 0.1,
            "verbosity": -1,
            "seed": 7,
            "num_threads": 0,
        }
    )

    # --- replenishment (assumptions, not data: M5 has no cost data) ---------
    lead_time_days: int = 7
    order_cycle_days: int = 7  # S - s covers this many days of demand
    service_level: float = 0.95  # cycle service level of the uniform plan; sets the stock budget
    holding_rate_per_year: float = 0.25  # share of unit price per year
    gross_margin: float = 0.30  # lost margin per unit short, share of price
    segment_bins: tuple[int, int] = (4, 3)  # demand-rate quantiles x price quantiles
    service_grid: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995)

    @property
    def processed_dir(self) -> Path:
        return self.work_dir / "processed"

    @property
    def results_dir(self) -> Path:
        return self.work_dir / "results"

    def with_overrides(self, **kwargs) -> "Config":
        return replace(self, **kwargs)


def load_config(**overrides) -> Config:
    """Default config, with RF_* environment variables applied on top."""
    env = {}
    if os.environ.get("RF_RAW_DIR"):
        env["raw_dir"] = Path(os.environ["RF_RAW_DIR"])
    if os.environ.get("RF_WORK_DIR"):
        env["work_dir"] = Path(os.environ["RF_WORK_DIR"])
    if os.environ.get("RF_UC_SCHEMA"):
        env["uc_schema"] = os.environ["RF_UC_SCHEMA"]
    if os.environ.get("RF_N_ITEMS"):
        env["n_items"] = int(os.environ["RF_N_ITEMS"])
    env.update(overrides)
    return Config(**env)
