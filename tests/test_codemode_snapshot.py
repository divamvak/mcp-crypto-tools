"""Offline tests for record/replay: a synthetic snapshot, the real coingecko.py logic."""

import asyncio
import json

import coingecko
from code_mode import snapshot

DAY_MS = 86_400_000


def _chart(n, start=100.0):
    return {"prices": [[i * DAY_MS, start + i] for i in range(n)]}


def _snap(tmp_path):
    markets = [{"id": f"coin{i}", "symbol": f"c{i}", "name": f"Coin {i}", "current_price": i,
                "price_change_percentage_24h": (-1) ** i * i, "market_cap_rank": i + 1,
                "total_volume": 1} for i in range(50)]
    responses = {
        "/coins/markets": {"status": 200, "json": markets},
        "/coins/coin1/market_chart": {"status": 200, "json": _chart(366)},
        "/coins/coin1": {"status": 200, "json": {"name": "Coin 1", "symbol": "c1",
                                                 "market_data": {"current_price": {"usd": 7}}}},
        "/global": {"status": 429, "json": None},   # failed while recording
    }
    p = tmp_path / "snap.json"
    p.write_text(json.dumps({"meta": {"coins": ["coin1"]}, "responses": responses}))
    return p


def test_top_n_is_a_prefix_of_the_recorded_50(tmp_path):
    with snapshot.replaying(_snap(tmp_path)):
        r10 = asyncio.run(coingecko.top_movers(10))
        r50 = asyncio.run(coingecko.top_movers(50))
    # top 10 by cap = coin0..coin9 -> biggest |move| among them is coin9
    assert r10["coins"][0]["coin_id"] == "coin9"
    assert r50["coins"][0]["coin_id"] == "coin49"


def test_days_is_a_suffix_of_the_recorded_history(tmp_path):
    with snapshot.replaying(_snap(tmp_path)):
        h = asyncio.run(coingecko.price_history("coin1", 7))
        ti = asyncio.run(coingecko.technical_indicators("coin1", 90))
    assert len(h["prices"]) == 8 and h["current_price"] == 100.0 + 365
    assert ti["points"] == 91 and ti["rsi"] == 100.0   # a straight line up


def test_missing_or_failed_data_replays_as_errors(tmp_path):
    with snapshot.replaying(_snap(tmp_path)):
        unknown = asyncio.run(coingecko.coin_overview("dogecoin"))
        failed = asyncio.run(coingecko.market_overview())
    assert "HTTP 404" in unknown["error"]
    assert "HTTP 429" in failed["error"]


def test_original_get_is_restored(tmp_path):
    original = coingecko._get
    with snapshot.replaying(_snap(tmp_path)):
        assert coingecko._get is not original
    assert coingecko._get is original


def test_record_validates_coin_ids_from_the_api(tmp_path, monkeypatch):
    calls = []

    async def fake_get(path, params=None, timeout=15.0):
        calls.append(path)
        if path == "/coins/markets":
            data = [{"id": "bitcoin"}, {"id": "../../etc"}, {"id": "BAD ID"}]
        elif path == "/search/trending":
            data = {"coins": [{"item": {"id": "bitcoin"}}]}   # duplicate: fetched once
        else:
            data = {"prices": []}
        return snapshot._resp(200, data)

    monkeypatch.setattr(coingecko, "_get", fake_get)
    monkeypatch.setattr(snapshot, "PAUSE_S", 0)
    snap = asyncio.run(snapshot.record(tmp_path / "s.json", log=lambda *_: None))
    assert snap["meta"]["complete"]
    assert snap["meta"]["coins"] == ["bitcoin"]
    assert not any(".." in c or " " in c for c in calls)
    assert (tmp_path / "s.json").exists()


def test_record_resumes_and_skips_what_is_done(tmp_path, monkeypatch):
    calls = []

    async def fake_get(path, params=None, timeout=15.0):
        calls.append(path)
        if path == "/coins/markets":
            return snapshot._resp(200, [{"id": "bitcoin"}, {"id": "ethereum"}])
        if path == "/coins/ethereum/market_chart" and len(calls) < 20:
            raise KeyboardInterrupt   # simulate a kill in the middle of the run
        return snapshot._resp(200, {"coins": []} if path == "/search/trending" else {})

    monkeypatch.setattr(coingecko, "_get", fake_get)
    monkeypatch.setattr(snapshot, "PAUSE_S", 0)
    out = tmp_path / "s.json"
    try:
        asyncio.run(snapshot.record(out, log=lambda *_: None))
    except KeyboardInterrupt:
        pass
    partial = json.loads(out.read_text())
    assert partial["meta"]["complete"] is False and "/coins/bitcoin/market_chart" in partial["responses"]
    calls.clear()
    calls.extend(["x"] * 20)          # now let ethereum succeed
    snap = asyncio.run(snapshot.record(out, log=lambda *_: None))
    assert snap["meta"]["complete"]
    assert "/coins/bitcoin" not in calls[20:]          # not fetched again
    assert "/coins/ethereum/market_chart" in calls[20:]
