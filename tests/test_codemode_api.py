"""Offline tests for the Code Mode API surface: what the LLM sees and what the host accepts."""

import pytest

from code_mode import api


def test_search_api_lists_everything_with_signatures():
    out = api.search_api("")
    for name in api.OPS:
        assert f"crypto.{name}(" in out
    assert "crypto.price_history(coin_id: str, days: int = 30) -> dict" in out
    assert "error" in out  # the error convention is always explained


def test_search_api_filters_by_all_words():
    out = api.search_api("rsi macd")
    assert "technical_indicators" in out and "coin_overview" not in out
    assert "No matching" in api.search_api("weather forecast")


def test_spec_exposes_names_only():
    assert api.spec()["price_history"] == ["coin_id", "days"]
    assert api.spec()["market_overview"] == []


@pytest.mark.parametrize("args, msg", [
    ({}, "missing argument: coin_id"),
    ({"coin_id": "bitcoin", "path": "/etc"}, "unexpected"),
    ({"coin_id": 5}, "coin_id must be str"),
    ({"coin_id": "bitcoin", "days": True}, "days must be int"),   # bool is not int here
    ({"coin_id": "bitcoin", "days": "30"}, "days must be int"),
    ([1, 2], "must be an object"),
])
def test_bind_args_rejects(args, msg):
    with pytest.raises(api.ArgError, match=msg):
        api.bind_args(api.OPS["price_history"], args)


def test_bind_args_fills_defaults():
    assert api.bind_args(api.OPS["price_history"], {"coin_id": "eth"}) == {"coin_id": "eth", "days": 30}
