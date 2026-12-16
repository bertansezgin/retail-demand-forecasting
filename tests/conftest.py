"""One small end-to-end run on synthetic M5-format data, shared by all tests."""

from __future__ import annotations

import pytest

from retail_forecast.config import load_config
from retail_forecast.synthetic import write_synthetic_m5


@pytest.fixture(scope="session")
def spark():
    from retail_forecast.spark import get_spark

    s = get_spark()
    s.sparkContext.setLogLevel("ERROR")
    yield s


@pytest.fixture(scope="session")
def run(tmp_path_factory, spark):
    from retail_forecast.pipeline import run_all

    base = tmp_path_factory.mktemp("rf")
    raw = write_synthetic_m5(base / "raw", n_items=6, n_days=280)
    cfg = load_config(raw_dir=raw, work_dir=base / "work", n_items=6, lgbm_rounds=60)
    out = run_all(cfg, download=False)
    return cfg, out
