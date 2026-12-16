import json

import anyio
import pytest
from mcp import Client

from retail_forecast import mcp_server


@pytest.fixture
def server(run, monkeypatch):
    cfg, _ = run
    monkeypatch.setenv("RF_WORK_DIR", str(cfg.work_dir))
    for f in (mcp_server._cfg, mcp_server._forecasts, mcp_server._planning):
        f.cache_clear()
    yield mcp_server.server
    for f in (mcp_server._cfg, mcp_server._forecasts, mcp_server._planning):
        f.cache_clear()


def _call(server, name, args=None):
    async def go():
        async with Client(server) as c:
            tools = await c.list_tools()
            res = await c.call_tool(name, args or {})
            return [t.name for t in tools.tools], res

    return anyio.run(go)


def _payload(res):
    assert not res.is_error, res
    if res.structured_content is not None:
        sc = res.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(res.content[0].text)


def test_tools_are_listed(server):
    names, _ = _call(server, "data_profile")
    assert set(names) == {"data_profile", "list_series", "forecast", "backtest_results", "what_if"}


def test_forecast_tool_returns_28_days(server):
    _, res = _call(server, "list_series", {"limit": 3})
    sid = _payload(res)[0]["series_id"]
    _, res = _call(server, "forecast", {"series_id": sid})
    out = _payload(res)
    assert len(out["forecast"]) == 28
    assert {"lightgbm", "ets", "seasonal_naive"} <= set(out["forecast"][0])


def test_backtest_and_what_if_tools(server):
    _, res = _call(server, "backtest_results", {"view": "overall"})
    assert {r["model"] for r in _payload(res)} == {"lightgbm", "lightgbm_lag28", "ets", "seasonal_naive"}
    _, res = _call(server, "what_if", {"lead_time_days": 14, "service_level": 0.9, "policy": "uniform"})
    out = _payload(res)
    assert out["lead_time_days"] == 14 and "change_vs_default" in out


def test_unknown_series_is_an_error(server):
    _, res = _call(server, "forecast", {"series_id": "NOPE"})
    assert res.is_error
