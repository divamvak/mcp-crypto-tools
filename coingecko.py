"""
coingecko.py — Async CoinGecko API client (the network layer).

Kept separate from server.py so the MCP wiring stays thin and this stays
reusable/testable. The public API needs no key; an optional COINGECKO_API_KEY
(Demo/Pro) raises the rate limits and switches to the Pro endpoint.

SECURITY: `coin_id` arrives from an MCP client / LLM and is interpolated into the
request *path*, so it is untrusted input. We validate it against a strict charset
before use to avoid path traversal / SSRF-style abuse.
"""

import os
import re
import asyncio
import statistics
from datetime import datetime, timezone

import httpx

try:  # optional: load a local .env for COINGECKO_API_KEY during dev
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional — env vars from the MCP client also work
    pass

from indicators import compute_indicators

_PUBLIC_BASE = "https://api.coingecko.com/api/v3"
_PRO_BASE = "https://pro-api.coingecko.com/api/v3"
_RETRY_DELAYS = [1, 3, 6]  # short backoff on HTTP 429 (interactive — stay snappy)

# CoinGecko ids look like "bitcoin", "ethereum", "wrapped-bitcoin".
_COIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _validate_coin_id(coin_id: str) -> str | None:
    """Return a normalized coin_id, or None if it fails the strict charset check."""
    cid = (coin_id or "").strip().lower()
    return cid if _COIN_ID_RE.match(cid) else None


def _client_config() -> tuple[str, dict]:
    """Return (base_url, headers). Uses the Pro endpoint + header if a key is set."""
    key = os.getenv("COINGECKO_API_KEY")
    if key:
        return _PRO_BASE, {"x-cg-pro-api-key": key}
    return _PUBLIC_BASE, {}


async def _get(path: str, params: dict | None = None, timeout: float = 15.0) -> httpx.Response:
    """GET with automatic retry on 429 rate-limit responses."""
    base, headers = _client_config()
    url = f"{base}{path}"
    resp: httpx.Response | None = None
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        for delay in [0, *_RETRY_DELAYS]:
            if delay:
                await asyncio.sleep(delay)
            resp = await client.get(url, params=params)
            if resp.status_code != 429:
                return resp
    return resp  # last 429 response


# ─────────────────────────────────────────────────────────────────────────────
#  Per-coin tools
# ─────────────────────────────────────────────────────────────────────────────
async def coin_overview(coin_id: str) -> dict:
    """Current price, market data, ATH, and multi-period performance for one coin."""
    cid = _validate_coin_id(coin_id)
    if not cid:
        return {"error": f"invalid coin_id: {coin_id!r}"}

    params = {
        "localization": "false",
        "tickers": "false",
        "community_data": "false",
        "developer_data": "false",
    }
    resp = await _get(f"/coins/{cid}", params)
    if resp.status_code != 200:
        return {"error": f"could not fetch data for '{cid}' (HTTP {resp.status_code})"}

    d = resp.json()
    market = d.get("market_data", {})
    ath_pct = market.get("ath_change_percentage", {}).get("usd")

    return {
        "coin_id": cid,
        "name": d.get("name"),
        "symbol": (d.get("symbol") or "").upper(),
        "rank": d.get("market_cap_rank"),
        "price_usd": market.get("current_price", {}).get("usd"),
        "market_cap": market.get("market_cap", {}).get("usd"),
        "volume_24h": market.get("total_volume", {}).get("usd"),
        "ath_usd": market.get("ath", {}).get("usd"),
        "ath_change_pct": round(ath_pct, 2) if ath_pct is not None else None,
        "circulating_supply": market.get("circulating_supply"),
        "total_supply": market.get("total_supply"),
        "change_1h": market.get("price_change_percentage_1h_in_currency", {}).get("usd"),
        "change_24h": market.get("price_change_percentage_24h"),
        "change_7d": market.get("price_change_percentage_7d"),
        "change_30d": market.get("price_change_percentage_30d"),
    }


async def price_history(coin_id: str, days: int = 30) -> dict:
    """Historical daily prices, performance, and volatility for one coin."""
    cid = _validate_coin_id(coin_id)
    if not cid:
        return {"error": f"invalid coin_id: {coin_id!r}"}
    if days not in {7, 14, 30, 90}:
        days = 30

    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    resp = await _get(f"/coins/{cid}/market_chart", params)
    if resp.status_code != 200:
        return {"error": f"could not fetch history for '{cid}' (HTTP {resp.status_code})"}

    raw = resp.json().get("prices", [])
    prices = {
        str(datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date()): round(price, 4)
        for ts, price in raw
    }
    values = list(prices.values())
    if len(values) < 2:
        return {"error": "not enough data"}

    daily_returns = [(values[i] - values[i - 1]) / values[i - 1] for i in range(1, len(values))]
    return {
        "coin_id": cid,
        "days": days,
        "performance_pct": round((values[-1] - values[0]) / values[0] * 100, 2),
        "period_high": round(max(values), 4),
        "period_low": round(min(values), 4),
        "daily_volatility_pct": round(statistics.stdev(daily_returns) * 100, 2),
        "current_price": values[-1],
        "prices": prices,
    }


async def technical_indicators(coin_id: str, days: int = 90) -> dict:
    """RSI(14) + MACD(12,26,9) from daily closes. Deterministic — the LLM interprets."""
    cid = _validate_coin_id(coin_id)
    if not cid:
        return {"error": f"invalid coin_id: {coin_id!r}"}
    if days not in {30, 90, 180, 365}:
        days = 90

    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    resp = await _get(f"/coins/{cid}/market_chart", params)
    if resp.status_code != 200:
        return {"error": f"could not fetch indicators for '{cid}' (HTTP {resp.status_code})"}

    closes = [round(price, 6) for _ts, price in resp.json().get("prices", [])]
    out = compute_indicators(closes)
    out["coin_id"] = cid
    out["days"] = days
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Market discovery / macro tools
# ─────────────────────────────────────────────────────────────────────────────
async def trending_coins() -> dict:
    """The 7 most-searched coins on CoinGecko in the last 24h."""
    resp = await _get("/search/trending")
    if resp.status_code != 200:
        return {"error": f"could not fetch trending coins (HTTP {resp.status_code})"}

    coins = resp.json().get("coins", [])
    return {
        "source": "trending_searches",
        "coins": [
            {
                "symbol": c["item"]["symbol"].upper(),
                "coin_id": c["item"]["id"],
                "name": c["item"]["name"],
                "market_cap_rank": c["item"].get("market_cap_rank"),
                "price_usd": c["item"].get("data", {}).get("price"),
                "change_24h": c["item"].get("data", {})
                .get("price_change_percentage_24h", {})
                .get("usd"),
            }
            for c in coins[:7]
        ],
    }


async def top_movers(top_n: int = 10) -> dict:
    """Coins with the biggest 24h price moves (up or down) among the top market caps."""
    if not 5 <= top_n <= 50:
        top_n = 10

    params = {
        "vs_currency": "usd",
        "order": "market_cap_desc",
        "per_page": top_n,
        "page": 1,
        "sparkline": "false",
        "price_change_percentage": "24h",
    }
    resp = await _get("/coins/markets", params)
    if resp.status_code != 200:
        return {"error": f"could not fetch market data (HTTP {resp.status_code})"}

    coins = sorted(
        resp.json(),
        key=lambda c: abs(c.get("price_change_percentage_24h") or 0),
        reverse=True,
    )
    return {
        "source": "top_movers_24h",
        "coins": [
            {
                "symbol": c["symbol"].upper(),
                "coin_id": c["id"],
                "name": c["name"],
                "price_usd": c["current_price"],
                "change_24h": round(c.get("price_change_percentage_24h") or 0, 2),
                "market_cap_rank": c.get("market_cap_rank"),
                "volume_24h": c.get("total_volume"),
            }
            for c in coins[:5]
        ],
    }


async def market_overview() -> dict:
    """BTC/ETH dominance + total market cap (the macro backdrop)."""
    resp = await _get("/global")
    if resp.status_code != 200:
        return {"error": f"could not fetch global market data (HTTP {resp.status_code})"}

    data = resp.json().get("data", {})
    btc_dom = round(data.get("market_cap_percentage", {}).get("btc", 0), 2)
    eth_dom = round(data.get("market_cap_percentage", {}).get("eth", 0), 2)

    if btc_dom > 55:
        interp = "BTC dominance HIGH — altcoin caution, money concentrated in BTC"
    elif btc_dom < 45:
        interp = "BTC dominance LOW — altcoin season, money spreading to alts"
    else:
        interp = "BTC dominance NEUTRAL"

    return {
        "btc_dominance_pct": btc_dom,
        "eth_dominance_pct": eth_dom,
        "total_market_cap_usd": data.get("total_market_cap", {}).get("usd", 0),
        "market_cap_change_24h_pct": round(
            data.get("market_cap_change_percentage_24h_usd", 0), 2
        ),
        "interpretation": interp,
    }
