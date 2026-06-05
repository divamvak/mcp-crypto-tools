"""
server.py — Crypto-Tools MCP Server (FastMCP).

Exposes deterministic crypto market-analysis tools over the Model Context
Protocol, so ANY MCP client (Claude Desktop, Cursor, a LangGraph agent, ...)
can call them with no crypto-specific code of its own.

Design: this file is a thin MCP layer. Each tool just validates intent via its
docstring (which the client/LLM reads as the tool description) and delegates to
the reusable async functions in `coingecko.py`. The math lives in `indicators.py`.

Run (stdio transport — what Claude Desktop/Code launch):
    uv run server.py
Inspect interactively:
    uv run mcp dev server.py
"""

from mcp.server.fastmcp import FastMCP

import coingecko

mcp = FastMCP("crypto-tools")


# ── Per-coin analysis ────────────────────────────────────────────────────────
@mcp.tool()
async def get_coin_overview(coin_id: str) -> dict:
    """Current price, market cap, ATH distance and 1h/24h/7d/30d performance for a coin.

    Args:
        coin_id: CoinGecko coin id, e.g. "bitcoin", "ethereum", "solana".
    """
    return await coingecko.coin_overview(coin_id)


@mcp.tool()
async def get_price_history(coin_id: str, days: int = 30) -> dict:
    """Daily price history with performance, high/low and daily volatility.

    Args:
        coin_id: CoinGecko coin id, e.g. "bitcoin".
        days: Lookback window — one of 7, 14, 30, 90 (defaults to 30).
    """
    return await coingecko.price_history(coin_id, days)


@mcp.tool()
async def get_technical_indicators(coin_id: str, days: int = 90) -> dict:
    """RSI(14) and MACD(12,26,9) computed from daily closes, with plain-language signals.

    The numbers are computed deterministically here; you (the model) interpret
    whether the coin is oversold/overbought and whether momentum is turning.

    Args:
        coin_id: CoinGecko coin id, e.g. "bitcoin".
        days: History length — one of 30, 90, 180, 365 (90 recommended for a
            reliable MACD signal line).
    """
    return await coingecko.technical_indicators(coin_id, days)


# ── Market discovery / macro ─────────────────────────────────────────────────
@mcp.tool()
async def get_trending_coins() -> dict:
    """The 7 most-searched coins on CoinGecko in the last 24h (what traders watch now)."""
    return await coingecko.trending_coins()


@mcp.tool()
async def get_top_movers(top_n: int = 10) -> dict:
    """Biggest 24h price movers among the largest-cap coins.

    Args:
        top_n: How many top-cap coins to scan, 5–50 (defaults to 10). Returns the 5
            with the largest absolute 24h move.
    """
    return await coingecko.top_movers(top_n)


@mcp.tool()
async def get_market_overview() -> dict:
    """BTC/ETH dominance + total crypto market cap and a macro interpretation."""
    return await coingecko.market_overview()


def main() -> None:
    """Entry point — run the server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
