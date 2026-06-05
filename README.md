# Crypto-Tools MCP Server

A small, focused **[Model Context Protocol](https://modelcontextprotocol.io) server**
that exposes crypto market-analysis tools to *any* MCP client — Claude Desktop,
Claude Code, Cursor, or your own LangGraph agent. Write the tools once, use them
everywhere.

Data comes from the free [CoinGecko](https://www.coingecko.com/en/api) public API
(no key required). Technical indicators (RSI, MACD) are computed locally in pure
Python — **deterministically in code, so the model only has to interpret the
numbers**, not calculate them.

## Tools

| Tool | What it returns |
|------|-----------------|
| `get_coin_overview(coin_id)` | Price, market cap, ATH distance, 1h/24h/7d/30d performance |
| `get_price_history(coin_id, days=30)` | Daily prices, performance, high/low, volatility |
| `get_technical_indicators(coin_id, days=90)` | RSI(14) + MACD(12,26,9) with plain-language signals |
| `get_trending_coins()` | The 7 most-searched coins in the last 24h |
| `get_top_movers(top_n=10)` | Biggest 24h movers among the largest caps |
| `get_market_overview()` | BTC/ETH dominance + total market cap (macro backdrop) |

## Architecture

```
server.py       MCP layer (FastMCP) — thin @mcp.tool() wrappers, LLM-facing docstrings
  └─ coingecko.py   async network layer — CoinGecko calls, retry, input validation
        └─ indicators.py   pure math — RSI/MACD, no I/O, unit-tested offline
```

The split is deliberate: the math has zero I/O so it is trivially testable
without the network, and the network layer is reusable outside MCP.

## Run

Requires [uv](https://docs.astral.sh/uv/) (Python 3.10+).

```bash
uv sync                 # create the env and install deps
uv run pytest           # run the offline indicator tests
uv run server.py        # start the server (stdio transport)
uv run mcp dev server.py  # open the MCP Inspector to try the tools interactively
```

## Connect to a client

### Claude Desktop
Add to `claude_desktop_config.json` (Settings → Developer → Edit Config):

```json
{
  "mcpServers": {
    "crypto-tools": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/crypto-tools-mcp", "run", "server.py"]
    }
  }
}
```

### Claude Code
```bash
claude mcp add crypto-tools -- uv --directory /ABSOLUTE/PATH/TO/crypto-tools-mcp run server.py
```

Then ask, e.g., *"What's bitcoin's RSI and is it overbought?"* — the client will
call `get_technical_indicators`.

## Optional configuration

The public CoinGecko API needs no key. If you hit rate limits, copy `.env.example`
to `.env` and set `COINGECKO_API_KEY` (a Demo/Pro key) — the client then uses the
Pro endpoint automatically. Never commit your real `.env`.

## Notes & disclaimer

- Educational project for learning the MCP server pattern. **Not financial advice.**
- Data and attribution per the [CoinGecko API terms](https://www.coingecko.com/en/api/documentation).
- License: MIT.
