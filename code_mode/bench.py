"""
bench.py: classic vs code mode on the same questions, the same snapshot, N runs each.

Grading is code-based (no LLM judge). Every question asks the model to end with one
`ANSWER: ...` line in a fixed format; the expected answer is computed from the SAME
snapshot by calling the same coingecko.py functions directly. Numbers are compared with
a tolerance (the model may round), names by symbol.

    .venv/bin/python -m code_mode.bench bench/data/snapshot-2026-12-03.json --runs 3
    .venv/bin/python -m code_mode.bench SNAPSHOT --report bench/results/<file>.jsonl

Outputs one JSON line per run (bench/results/) and a summary table per tier and mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable

import coingecko
from code_mode import agent, snapshot

NUM = r"[-+]?\d+(?:\.\d+)?"


@dataclass
class Question:
    id: str
    tier: str                                   # simple | medium | multi
    text: str
    expected: Callable[[], Awaitable[dict]]     # computed from the snapshot
    grade: Callable[[str, dict], bool]          # (ANSWER line, expected) -> correct?


def _close(a: float, b: float, rel=0.005, abs_=0.15) -> bool:
    return abs(a - b) <= max(abs_, rel * abs(b))


def _nums(s: str) -> list[float]:
    return [float(x) for x in re.findall(NUM, s.replace(",", ""))]


def _pairs(s: str) -> dict[str, float]:
    """'BTC=18.7, SOL=26.9' -> {'BTC': 18.7, 'SOL': 26.9}"""
    return {k.upper(): float(v) for k, v in re.findall(r"([A-Za-z0-9]+)\s*=\s*(" + NUM + ")", s)}


def _syms(s: str) -> set[str]:
    s = s.strip().upper()
    return set() if s in ("", "NONE") else {x.strip() for x in s.split(",") if x.strip()}


# ── expected answers (from the snapshot, via the real coingecko.py) ──────────
async def _btc_price():
    return {"price": (await coingecko.coin_overview("bitcoin"))["price_usd"]}


async def _btc_dom():
    return {"dom": (await coingecko.market_overview())["btc_dominance_pct"]}


async def _eth_rsi():
    ti = await coingecko.technical_indicators("ethereum", 90)
    return {"rsi": ti["rsi"], "signal": ti["rsi_signal"].split()[0].upper()}


async def _btc_vs_eth():
    b = (await coingecko.price_history("bitcoin", 30))["performance_pct"]
    e = (await coingecko.price_history("ethereum", 30))["performance_pct"]
    return {"winner": "BTC" if b > e else "ETH", "btc": b, "eth": e}


async def _trending_top():
    coins = (await coingecko.trending_coins())["coins"]
    best = max(coins, key=lambda c: abs(c["change_24h"] or 0))
    return {"sym": best["symbol"], "chg": best["change_24h"]}


async def _rsi_of_movers(top_n):
    movers = (await coingecko.top_movers(top_n))["coins"]
    out = {}
    for c in movers:
        ti = await coingecko.technical_indicators(c["coin_id"], 90)
        out[c["symbol"]] = ti.get("rsi")
    return out


async def _top5_rsi():
    return {"rsi": await _rsi_of_movers(10)}


async def _oversold_movers():
    rsi = await _rsi_of_movers(20)
    return {"syms": {s for s, r in rsi.items() if r is not None and r < 30}}


async def _most_volatile_trending():
    vol = {}
    for c in (await coingecko.trending_coins())["coins"]:
        h = await coingecko.price_history(c["coin_id"], 30)
        if "error" not in h:
            vol[c["symbol"]] = h["daily_volatility_pct"]
    best = max(vol, key=vol.get)
    return {"sym": best, "vol": vol[best]}


# ── hard tier (4 Dec): dependent steps + arithmetic, to break the 24/24 ceiling ──
async def _risk_adjusted_movers():
    out = {}
    for c in (await coingecko.top_movers(50))["coins"]:
        h = await coingecko.price_history(c["coin_id"], 30)
        if "error" not in h and h["daily_volatility_pct"]:
            out[c["symbol"]] = h["performance_pct"] / h["daily_volatility_pct"]
    best = max(out, key=out.get)
    return {"sym": best, "ratio": out[best]}


async def _trending_beat_btc_macd():
    btc = (await coingecko.price_history("bitcoin", 30))["performance_pct"]
    syms = set()
    for c in (await coingecko.trending_coins())["coins"]:
        h = await coingecko.price_history(c["coin_id"], 30)
        if "error" in h or h["performance_pct"] <= btc:
            continue
        ti = await coingecko.technical_indicators(c["coin_id"], 90)
        if "error" not in ti and ti["histogram"] > 0:
            syms.add(c["symbol"])
    return {"syms": syms}


async def _deepest_drawdown_movers():
    # "current price" has two valid readings: the last daily close of the history, or the live
    # price in the movers list (the pilot run on 4 Dec used both). The grader accepts either.
    hist, live = {}, {}
    for c in (await coingecko.top_movers(50))["coins"]:
        h = await coingecko.price_history(c["coin_id"], 90)
        if "error" not in h:
            hist[c["symbol"]] = (h["current_price"] / h["period_high"] - 1) * 100
            live[c["symbol"]] = (c["price_usd"] / h["period_high"] - 1) * 100
    return {"options": [(min(d, key=d.get), d[min(d, key=d.get)]) for d in (hist, live)]}


QUESTIONS = [
    Question("btc_price", "simple",
             "What is Bitcoin's current price in USD? End with one line exactly like "
             "'ANSWER: <price>' (a plain number, no $ or commas).",
             _btc_price, lambda a, e: any(_close(n, e["price"]) for n in _nums(a))),
    Question("btc_dominance", "simple",
             "What is Bitcoin's market dominance right now? End with one line exactly like "
             "'ANSWER: <percent>' (a plain number).",
             _btc_dom, lambda a, e: any(_close(n, e["dom"]) for n in _nums(a))),
    Question("eth_rsi", "simple",
             "Is Ethereum oversold, overbought or neutral by its 14-day RSI (90 days of data)? "
             "End with one line exactly like 'ANSWER: <OVERSOLD|OVERBOUGHT|NEUTRAL>, <rsi>'.",
             _eth_rsi, lambda a, e: e["signal"] in a.upper()
             and any(_close(n, e["rsi"]) for n in _nums(a))),
    Question("btc_vs_eth_30d", "medium",
             "Compare Bitcoin and Ethereum over the last 30 days: which performed better? "
             "End with one line exactly like 'ANSWER: <BTC|ETH>, <btc_pct>, <eth_pct>'.",
             _btc_vs_eth, lambda a, e: a.strip().upper().startswith(e["winner"])
             and len(n := _nums(a)) >= 2 and _close(n[-2], e["btc"]) and _close(n[-1], e["eth"])),
    Question("trending_biggest_move", "medium",
             "Among the coins trending on CoinGecko right now, which one has the largest "
             "absolute 24h price change? End with one line exactly like "
             "'ANSWER: <SYMBOL>, <change_pct>'.",
             _trending_top, lambda a, e: e["sym"].upper() in a.upper()
             and any(_close(n, e["chg"], rel=0.01) for n in _nums(a))),
    Question("top5_movers_rsi", "multi",
             "What is the 14-day RSI (90 days of data) of today's top 5 movers among the top "
             "10 coins by market cap? End with one line exactly like "
             "'ANSWER: SYM=rsi, SYM=rsi, ...' (use n/a if a value is unavailable).",
             _top5_rsi, lambda a, e: (p := _pairs(a)) is not None and all(
                 r is None or (s.upper() in p and _close(p[s.upper()], r))
                 for s, r in e["rsi"].items())),
    Question("oversold_movers_top20", "multi",
             "Look at today's top 5 movers among the top 20 coins by market cap. Which of them "
             "are oversold (14-day RSI below 30, 90 days of data)? End with one line exactly "
             "like 'ANSWER: SYM, SYM, ...' or 'ANSWER: NONE'.",
             _oversold_movers, lambda a, e: _syms(a) == {s.upper() for s in e["syms"]}),
    Question("most_volatile_trending", "multi",
             "Of the coins trending on CoinGecko right now, which one had the highest daily "
             "volatility over the last 30 days? End with one line exactly like "
             "'ANSWER: <SYMBOL>, <volatility_pct>'.",
             _most_volatile_trending, lambda a, e: e["sym"].upper() in a.upper()
             and any(_close(n, e["vol"], rel=0.01) for n in _nums(a))),
    Question("risk_adjusted_movers_top50", "hard",
             "Take today's top 5 movers among the top 50 coins by market cap. For each, compute "
             "its 30-day risk-adjusted return = 30-day performance % divided by 30-day daily "
             "volatility %. Which coin has the HIGHEST ratio? End with one line exactly like "
             "'ANSWER: <SYMBOL>, <ratio>' (ratio rounded to 2 decimals).",
             _risk_adjusted_movers, lambda a, e: e["sym"].upper() in a.upper()
             and any(_close(n, e["ratio"], rel=0.02, abs_=0.02) for n in _nums(a))),
    Question("trending_beat_btc_macd", "hard",
             "Which of the coins trending on CoinGecko right now BOTH performed better than "
             "Bitcoin over the last 30 days AND have a positive MACD histogram (90 days of "
             "data)? End with one line exactly like 'ANSWER: SYM, SYM, ...' or 'ANSWER: NONE'.",
             _trending_beat_btc_macd, lambda a, e: _syms(a) == {s.upper() for s in e["syms"]}),
    Question("deepest_drawdown_movers_top50", "hard",
             "Take today's top 5 movers among the top 50 coins by market cap. Which one is "
             "furthest below its 90-day high (current price vs the highest daily price of the "
             "last 90 days)? End with one line exactly like 'ANSWER: <SYMBOL>, <drawdown_pct>' "
             "(a negative number, e.g. -42.5).",
             _deepest_drawdown_movers, lambda a, e: any(
                 sym.upper() in a.upper() and any(_close(-abs(n), dd, rel=0.01, abs_=0.3) for n in _nums(a))
                 for sym, dd in e["options"])),
]


def answer_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip().upper().startswith("ANSWER:")]
    return lines[-1].split(":", 1)[1].strip().strip("`*") if lines else ""


async def expected_all() -> dict[str, dict]:
    return {q.id: await q.expected() for q in QUESTIONS}


async def bench(snap: Path, runs: int, modes: list[str], out: Path, only: list[str] | None):
    qs = [q for q in QUESTIONS if not only or q.id in only]
    with snapshot.replaying(snap) as meta:
        expected = await expected_all()
        print(f"snapshot recorded {meta['recorded_at']}; {len(qs)} questions x "
              f"{len(modes)} modes x {runs} runs")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as f:
            for r in range(1, runs + 1):
                for q in qs:
                    for mode in modes:   # alternate modes so drift hits both equally
                        rec = await agent.run(q.text, mode)
                        ans = answer_line(rec.answer)
                        ok = rec.status == "ok" and bool(ans) and q.grade(ans, expected[q.id])
                        row = {"q": q.id, "tier": q.tier, "mode": mode, "run": r,
                               "correct": ok, "answer_line": ans, **rec.totals(),
                               "seconds": rec.total_seconds, "tool_seconds": rec.tool_seconds,
                               "tool_calls": len(rec.tool_calls), "data_calls": rec.data_calls,
                               "status": rec.status, "record": asdict(rec)}
                        f.write(json.dumps(row, default=str) + "\n")
                        f.flush()
                        print(f"run {r} {q.id:24} {mode:7} {'OK ' if ok else 'BAD'} "
                              f"${row['cost_usd']:.4f} {rec.total_seconds:5.1f}s "
                              f"llm={row['llm_calls']} | {ans[:60]}")
    return out


def report(path: Path) -> str:
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    out = ["| tier | mode | correct | mean cost $ | mean s | mean LLM calls | "
           "mean input tokens (all) | mean output |", "|" + "---|" * 8]
    for tier in ("simple", "medium", "multi", "hard", "ALL"):
        for mode in ("classic", "code", "code-inline"):
            rs = [r for r in rows if r["mode"] == mode and tier in (r["tier"], "ALL")]
            if not rs:
                continue
            m = lambda k: statistics.mean(r[k] for r in rs)
            inp = statistics.mean(r["input"] + r["cache_read"] + r["cache_write"] for r in rs)
            out.append(f"| {tier} | {mode} | {sum(r['correct'] for r in rs)}/{len(rs)} | "
                       f"{m('cost_usd'):.4f} | {m('seconds'):.1f} | {m('llm_calls'):.1f} | "
                       f"{inp:,.0f} | {m('output'):,.0f} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--modes", default="classic,code")
    ap.add_argument("--only", help="comma-separated question ids")
    ap.add_argument("--expected", action="store_true", help="print expected answers, no LLM")
    ap.add_argument("--report", type=Path, help="summarise an existing results file")
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        return
    if a.expected:
        with snapshot.replaying(a.snapshot):
            print(json.dumps(asyncio.run(expected_all()), indent=2, default=str))
        return
    out = Path("bench/results") / f"{datetime.now():%Y-%m-%d_%H%M}.jsonl"
    asyncio.run(bench(a.snapshot, a.runs, a.modes.split(","), out,
                      a.only.split(",") if a.only else None))
    print("\n" + report(out))


if __name__ == "__main__":
    main()
