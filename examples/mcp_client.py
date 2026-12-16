"""Talk to the MCP server the way an agent does: start it over stdio, list the
tools, call a few. Run after `make all`:

    uv run python examples/mcp_client.py
"""

import json
from pathlib import Path

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


def show(title, result):
    print(f"\n== {title}")
    data = result.structured_content
    if data is None:  # tools returning a dict send it as JSON text
        data = json.loads(result.content[0].text)
    elif isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    text = json.dumps(data, indent=1)
    print(text[:1500] + ("\n..." if len(text) > 1500 else ""))


async def main():
    params = StdioServerParameters(command="uv", args=["run", "--directory", str(ROOT), "retail-forecast-mcp"])
    async with Client(params) as client:
        tools = await client.list_tools()
        print("tools:", [t.name for t in tools.tools])
        top = await client.call_tool("list_series", {"store_id": "TX_1", "limit": 3})
        show("list_series", top)
        sid = top.structured_content["result"][0]["series_id"]
        show(f"forecast {sid}", await client.call_tool("forecast", {"series_id": sid}))
        show("what_if lead time 14", await client.call_tool("what_if", {"lead_time_days": 14, "policy": "uniform"}))


if __name__ == "__main__":
    anyio.run(main)
