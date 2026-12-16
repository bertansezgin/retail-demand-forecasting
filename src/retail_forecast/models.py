"""Forecasting models.

Baselines are fitted per series (seasonal naive, ETS); Spark spreads the
per-series fits over workers with groupBy().applyInPandas(). The global model
is one LightGBM fitted across all series on the PySpark-built features.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import Config
from .features import CATEGORICAL, DEMAND, FEATURES, MIN_LAGS, demand_columns

FORECAST_SCHEMA = "series_id string, origin_day int, day int, model string, forecast double"


# --- per-series baselines ----------------------------------------------------
def seasonal_naive(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last observed season (same weekday last week)."""
    if len(history) == 0:
        return np.zeros(horizon)
    if len(history) < season:
        return np.full(horizon, float(np.mean(history)))
    last = history[-season:]
    return np.array([last[i % season] for i in range(horizon)], dtype=float)


def ets(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """AutoETS with weekly seasonality; falls back to the mean on short or failing series."""
    from statsforecast.models import AutoETS

    if len(history) < 2 * season or np.all(history == history[0]):
        return np.full(horizon, float(np.mean(history)) if len(history) else 0.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = AutoETS(season_length=season).forecast(y=history.astype(float), h=horizon)["mean"]
        if not np.all(np.isfinite(fc)):
            raise ValueError("non-finite forecast")
        return np.clip(fc, 0, None)
    except Exception:
        return np.full(horizon, float(np.mean(history[-28:])))


def baseline_forecasts_for_series(
    pdf: pd.DataFrame, origins: list[int], horizon: int, season: int, ets_fit_days: int
) -> pd.DataFrame:
    pdf = pdf.sort_values("day")
    days = pdf["day"].to_numpy()
    units = pdf["units"].to_numpy(dtype=float)
    sid = pdf["series_id"].iloc[0]
    out = []
    for origin in origins:
        hist = units[days < origin]
        if len(hist) == 0:  # series launched after this origin
            continue
        target_days = np.arange(origin, origin + horizon)
        sn = seasonal_naive(hist, horizon, season)
        et = ets(hist[-ets_fit_days:], horizon, season)
        for name, fc in (("seasonal_naive", sn), ("ets", et)):
            out.append(
                pd.DataFrame(
                    {"series_id": sid, "origin_day": origin, "day": target_days, "model": name, "forecast": fc}
                )
            )
    if not out:
        return pd.DataFrame(columns=["series_id", "origin_day", "day", "model", "forecast"])
    res = pd.concat(out, ignore_index=True)
    res["origin_day"] = res["origin_day"].astype("int32")
    res["day"] = res["day"].astype("int32")
    return res


def run_baselines_spark(sales_sdf, origins: list[int], cfg: Config) -> pd.DataFrame:
    """Per-series baseline fits, distributed with applyInPandas."""
    horizon, season, fit_days = cfg.horizon, cfg.season_length, cfg.ets_fit_days
    oldest = min(origins) - max(fit_days, season)

    def fit(pdf: pd.DataFrame) -> pd.DataFrame:
        return baseline_forecasts_for_series(pdf, origins, horizon, season, fit_days)

    return (
        sales_sdf.where(sales_sdf.day >= oldest)
        .select("series_id", "day", "units")
        .groupBy("series_id")
        .applyInPandas(fit, schema=FORECAST_SCHEMA)
        .toPandas()
    )


# --- global LightGBM ---------------------------------------------------------
def to_model_frame(df: pd.DataFrame, categories: dict[str, list], min_lag: int) -> pd.DataFrame:
    """Feature matrix with the demand features of one min_lag under their generic names."""
    X = df.rename(columns=dict(zip(demand_columns(min_lag), DEMAND)))[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


def category_levels(df: pd.DataFrame) -> dict[str, list]:
    return {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}


def fit_lgbm(train: pd.DataFrame, categories: dict[str, list], cfg: Config, min_lag: int):
    import lightgbm as lgb

    train = train[train["units"].notna()]
    ds = lgb.Dataset(
        to_model_frame(train, categories, min_lag),
        label=train["units"].astype(float),
        categorical_feature=CATEGORICAL,
        free_raw_data=True,
    )
    return lgb.train(cfg.lgbm_params, ds, num_boost_round=cfg.lgbm_rounds)


def predict_lgbm(model, rows: pd.DataFrame, categories: dict[str, list], min_lag: int) -> np.ndarray:
    return np.clip(model.predict(to_model_frame(rows, categories, min_lag)), 0, None)


def _frame(rows: pd.DataFrame, origin: int, name: str, fc: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": rows["series_id"].to_numpy(),
            "origin_day": np.int32(origin),
            "day": rows["day"].astype("int32").to_numpy(),
            "model": name,
            "forecast": fc,
        }
    )


def lgbm_forecast_at_origin(
    feats: pd.DataFrame, origin: int, categories: dict[str, list], cfg: Config
) -> tuple[pd.DataFrame, dict]:
    """Train on [origin - train_days, origin) and forecast [origin, origin + horizon).

    "lightgbm": one model per forecast week; the week-w model uses features at
    least 7*w days old and forecasts only its week.
    "lightgbm_lag28": the week-4 model alone forecasting all 28 days, i.e. a
    single model with 28-day-old features (kept as an ablation).
    """
    train = feats[(feats["day"] < origin) & (feats["day"] >= origin - cfg.train_days)]
    test = feats[(feats["day"] >= origin) & (feats["day"] < origin + cfg.horizon)]
    parts, models = [], {}
    for m in MIN_LAGS:
        model = fit_lgbm(train, categories, cfg, m)
        models[m] = model
        week = test[(test["day"] >= origin + m - 7) & (test["day"] < origin + m)]
        parts.append(_frame(week, origin, "lightgbm", predict_lgbm(model, week, categories, m)))
    last = max(MIN_LAGS)
    parts.append(_frame(test, origin, "lightgbm_lag28", predict_lgbm(models[last], test, categories, last)))
    return pd.concat(parts, ignore_index=True), models
