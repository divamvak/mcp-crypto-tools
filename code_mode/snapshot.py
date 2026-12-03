"""
snapshot.py: record CoinGecko once, replay it for every benchmark run.

Why: live data moves every minute and the free API rate-limits (HTTP 429). A fair
classic-vs-code comparison needs both modes to see exactly the same numbers, and a
benchmark needs to be repeatable. So the benchmark never touches the network.

How: we record at the HTTP layer (coingecko._get), not per function. Each raw response
is stored in its LARGEST form and cut down on replay:
  /coins/markets (per_page=50)     -> replay per_page=N as the first N (market-cap order)
  /coins/{id}/market_chart (365 d) -> replay days=N as the last N+1 daily points
So every top_n and every `days` value is served from ~2 recorded calls per coin, and all
of coingecko.py's own logic (transforms, RSI/MACD, validation) still runs on replay.

Anything outside the snapshot (an unknown coin, say) replays as HTTP 404, for both modes.

    .venv/bin/python -m code_mode.snapshot record bench/data/snapshot.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import coingecko

MARKETS_N = 50
HISTORY_DAYS = 365
PAUSE_S = 6.0          # between live calls while recording (~10/min: free-tier friendly)
RETRY_429_S = 30       # wait after a 429, then try again
MAX_TRIES = 4

MARKETS_PARAMS = {"vs_currency": "usd", "order": "market_cap_desc", "page": 1,
                  "sparkline": "false", "price_change_percentage": "24h"}
OVERVIEW_PARAMS = {"localization": "false", "tickers": "false",
                   "community_data": "false", "developer_data": "false"}


# ── record ───────────────────────────────────────────────────────────────────
async def _fetch(path: str, params: dict | None, log) -> dict:
    for attempt in range(1, MAX_TRIES + 1):
        resp = await coingecko._get(path, params)
        await asyncio.sleep(PAUSE_S)
        if resp.status_code == 200:
            return {"status": 200, "json": resp.json()}
        if resp.status_code == 429 and attempt < MAX_TRIES:
            log(f"  429 on {path}, waiting {RETRY_429_S}s ({attempt}/{MAX_TRIES})")
            await asyncio.sleep(RETRY_429_S)
            continue
        return {"status": resp.status_code, "json": None}
    raise AssertionError("unreachable")


def _log(*a):
    print(*a, flush=True)   # flush: progress must be visible even when piped to a file


def _save(out: Path, responses: dict, coins: list, t0: float, complete: bool) -> dict:
    snap = {
        "meta": {"recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "complete": complete, "coins": coins, "markets_n": MARKETS_N,
                 "history_days": HISTORY_DAYS,
                 "failed": sorted(k for k, v in responses.items() if v["status"] != 200),
                 "seconds": round(time.monotonic() - t0)},
        "responses": responses,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap))
    tmp.replace(out)        # atomic: a kill mid-write never leaves a broken file
    return snap


async def record(out: Path, log=_log) -> dict:
    """Checkpoints after every coin; re-running resumes and only fetches what is missing.
    (Resuming mixes data from two moments; fine for a benchmark that only needs BOTH
    modes to see the SAME data, and meta.recorded_at shows when it finished.)"""
    responses: dict[str, dict] = {}
    if out.exists():
        responses = {k: v for k, v in json.loads(out.read_text())["responses"].items()
                     if v["status"] == 200}
        log(f"resuming: {len(responses)} responses already recorded")
    t0 = time.monotonic()

    async def need(key, path, params):
        if key not in responses:
            responses[key] = await _fetch(path, params, log)

    await need("/global", "/global", None)
    await need("/search/trending", "/search/trending", None)
    await need("/coins/markets", "/coins/markets", {**MARKETS_PARAMS, "per_page": MARKETS_N})

    ids = [c.get("id") for c in responses["/coins/markets"]["json"] or []]
    ids += [c.get("item", {}).get("id") for c in
            (responses["/search/trending"]["json"] or {}).get("coins", [])]
    # Coin ids come from the API = untrusted: same strict check as coingecko.py,
    # before they are put into a request path.
    coins = list(dict.fromkeys(v for i in ids if (v := coingecko._validate_coin_id(i or ""))))

    for n, cid in enumerate(coins, 1):
        before = len(responses)
        await need(f"/coins/{cid}", f"/coins/{cid}", OVERVIEW_PARAMS)
        await need(f"/coins/{cid}/market_chart", f"/coins/{cid}/market_chart",
                   {"vs_currency": "usd", "days": HISTORY_DAYS, "interval": "daily"})
        if len(responses) > before:
            log(f"[{n}/{len(coins)}] {cid}")
            _save(out, responses, coins, t0, complete=False)
    return _save(out, responses, coins, t0, complete=True)


# ── replay ───────────────────────────────────────────────────────────────────
def _resp(status: int, data=None):
    return SimpleNamespace(status_code=status, json=lambda: data)


def make_replay_get(snap: dict):
    responses = snap["responses"]

    async def replay_get(path: str, params: dict | None = None, timeout: float = 15.0):
        hit = responses.get(path)
        if hit is None or hit["status"] != 200:
            return _resp(404 if hit is None else hit["status"])
        data = hit["json"]
        params = params or {}
        if path == "/coins/markets":
            data = data[: int(params.get("per_page", MARKETS_N))]
        elif path.endswith("/market_chart"):
            days = int(params.get("days", HISTORY_DAYS))
            data = {**data, "prices": data["prices"][-(days + 1):]}
        return _resp(200, data)

    return replay_get


@contextlib.contextmanager
def replaying(path: str | Path):
    """Inside this block every CoinGecko call is served from the snapshot file."""
    snap = json.loads(Path(path).read_text())
    original = coingecko._get
    coingecko._get = make_replay_get(snap)
    try:
        yield snap["meta"]
    finally:
        coingecko._get = original


def main() -> None:
    ap = argparse.ArgumentParser(description="Record a CoinGecko snapshot for the benchmark.")
    ap.add_argument("action", choices=["record"])
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    meta = asyncio.run(record(a.out))["meta"]
    print(f"\nrecorded {len(meta['coins'])} coins in {meta['seconds']}s -> {a.out}"
          f"\nfailed: {meta['failed'] or 'none'}")


if __name__ == "__main__":
    main()
