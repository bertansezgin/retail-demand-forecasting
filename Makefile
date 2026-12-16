.PHONY: all test measure mcp

all:        ## download, run the whole pipeline, write reports/ and the README results
	uv run python scripts/measure.py --rerun

measure:    ## re-tabulate existing artifacts into reports/ and README
	uv run python scripts/measure.py

test:
	uv run pytest

mcp:        ## start the MCP server on stdio
	uv run retail-forecast-mcp
