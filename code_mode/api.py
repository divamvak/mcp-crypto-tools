"""
api.py: the typed API that LLM-written code sees as `import crypto`.

This is the single source of truth for Code Mode:
  - `search_api()` renders these entries as Python signatures + docstrings for the LLM;
  - the sandbox builds its `crypto` stub module from `spec()` (names + parameters only);
  - `bind_args()` validates every call that comes back out of the sandbox.

The real work is still done by `coingecko.py`, with its existing validation. Nothing in
here is new data logic: Code Mode changes *how the model calls* the tools, not the tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import coingecko

REQUIRED = object()  # sentinel: parameter has no default


@dataclass(frozen=True)
class Param:
    name: str
    type: type
    default: Any = REQUIRED


@dataclass(frozen=True)
class Op:
    fn: Callable[..., Awaitable[dict]]
    params: tuple[Param, ...]
    doc: str


OPS: dict[str, Op] = {
    "coin_overview": Op(
        coingecko.coin_overview,
        (Param("coin_id", str),),
        "Current price, market cap, rank, ATH distance and 1h/24h/7d/30d % change. "
        "Keys: coin_id, name, symbol, rank, price_usd, market_cap, volume_24h, ath_usd, "
        "ath_change_pct, change_1h, change_24h, change_7d, change_30d.",
    ),
    "price_history": Op(
        coingecko.price_history,
        (Param("coin_id", str), Param("days", int, 30)),
        "Daily closes for days in {7, 14, 30, 90}. Keys: performance_pct, period_high, "
        "period_low, daily_volatility_pct, current_price, prices ({'YYYY-MM-DD': price}).",
    ),
    "technical_indicators": Op(
        coingecko.technical_indicators,
        (Param("coin_id", str), Param("days", int, 90)),
        "RSI(14) + MACD(12,26,9) from daily closes, days in {30, 90, 180, 365}. Keys: rsi, "
        "rsi_signal, macd, signal_line, histogram, macd_trend, momentum, crossover.",
    ),
    "trending_coins": Op(
        coingecko.trending_coins,
        (),
        "The 7 most-searched coins in the last 24h. Keys: coins -> list of {symbol, "
        "coin_id, name, market_cap_rank, price_usd, change_24h}.",
    ),
    "top_movers": Op(
        coingecko.top_movers,
        (Param("top_n", int, 10),),
        "Scans the top_n (5-50) largest caps and returns the 5 with the largest absolute "
        "24h move. Keys: coins -> list of {symbol, coin_id, name, price_usd, change_24h, "
        "market_cap_rank, volume_24h}.",
    ),
    "market_overview": Op(
        coingecko.market_overview,
        (),
        "Macro backdrop. Keys: btc_dominance_pct, eth_dominance_pct, total_market_cap_usd, "
        "market_cap_change_24h_pct, interpretation.",
    ),
}

ERROR_NOTE = (
    "Every function returns a dict. On a data problem (unknown coin, API error) the dict "
    "has an 'error' key instead, so check it. A call the host refuses raises "
    "crypto.CryptoAPIError."
)


def signature(name: str, op: Op) -> str:
    parts = []
    for p in op.params:
        s = f"{p.name}: {p.type.__name__}"
        parts.append(s if p.default is REQUIRED else f"{s} = {p.default!r}")
    return f"crypto.{name}({', '.join(parts)}) -> dict"


def search_api(query: str = "", ops: dict[str, Op] = OPS) -> str:
    """Signatures + docs of the ops whose name or doc mentions every word of `query`."""
    words = query.lower().split()
    hits = [
        f"{signature(n, op)}\n    {op.doc}"
        for n, op in ops.items()
        if all(w in (n + " " + op.doc).lower() for w in words)
    ]
    if not hits:
        return "No matching functions. Call search_api('') to list them all."
    return "\n\n".join(hits) + "\n\n" + ERROR_NOTE


def spec(ops: dict[str, Op] = OPS) -> dict[str, list[str]]:
    """What the sandbox needs to build stubs: op names and parameter names, nothing else."""
    return {n: [p.name for p in op.params] for n, op in ops.items()}


class ArgError(ValueError):
    """A call from the sandbox that does not match the op's signature."""


def bind_args(op: Op, args: Any) -> dict:
    """Validate untrusted call arguments from the sandbox; fill defaults."""
    if not isinstance(args, dict):
        raise ArgError("args must be an object")
    known = {p.name for p in op.params}
    unknown = set(args) - known
    if unknown:
        raise ArgError(f"unexpected argument(s): {sorted(unknown)}")
    out = {}
    for p in op.params:
        if p.name not in args:
            if p.default is REQUIRED:
                raise ArgError(f"missing argument: {p.name}")
            out[p.name] = p.default
            continue
        v = args[p.name]
        # bool is a subclass of int: reject it explicitly
        if type(v) is not p.type:
            raise ArgError(f"{p.name} must be {p.type.__name__}, got {type(v).__name__}")
        out[p.name] = v
    return out
