"""Offline tests for the agent loop: a scripted fake Claude, fake data ops, no API cost.

They check the loop mechanics (tool results go back, usage is summed, limits hold),
not the model's judgement. The code-mode test needs the Docker sandbox image.
"""

import asyncio
import subprocess
from types import SimpleNamespace as NS

import pytest

from code_mode import agent, api, executor


async def _overview(coin_id: str) -> dict:
    return {"coin_id": coin_id, "price_usd": 100.0}

FAKE_OPS = {"coin_overview": api.Op(_overview, (api.Param("coin_id", str),), "Price of a coin.")}


def _usage(i=100, o=20, cr=0, cw=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cr,
              cache_creation_input_tokens=cw)


def tool_use(name, inp, id_="t1"):
    return NS(content=[NS(type="tool_use", id=id_, name=name, input=inp)],
              stop_reason="tool_use", usage=_usage())


def final(text="BTC is $100."):
    return NS(content=[NS(type="text", text=text)], stop_reason="end_turn", usage=_usage(cr=50))


class FakeClient:
    """Replays a script of responses and records every request it receives."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.messages = self

    async def create(self, **kw):
        # snapshot: the loop keeps appending to the same list after this call
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.script.pop(0)


def run(script, mode):
    fc = FakeClient(script)
    rec = asyncio.run(agent.run("price of bitcoin?", mode, client=fc, ops=FAKE_OPS))
    return rec, fc


def test_classic_tools_are_strict_schemas_from_api():
    t = agent.classic_tools()
    assert [x["name"] for x in t] == list(api.OPS)
    ph = next(x for x in t if x["name"] == "price_history")
    assert ph["strict"] and ph["input_schema"]["additionalProperties"] is False
    assert ph["input_schema"]["required"] == ["coin_id"]
    assert ph["input_schema"]["properties"]["days"]["type"] == "integer"
    assert ph["description"] == api.OPS["price_history"].doc   # same text as search_api


def test_classic_loop_feeds_result_back_and_sums_usage():
    rec, fc = run([tool_use("coin_overview", {"coin_id": "bitcoin"}), final()], "classic")
    assert rec.status == "ok" and rec.answer == "BTC is $100."
    assert rec.tool_calls == ["coin_overview"] and rec.data_calls == 1
    result_msg = fc.requests[1]["messages"][-1]
    assert result_msg["role"] == "user"
    assert result_msg["content"][0]["tool_use_id"] == "t1"
    assert '"price_usd": 100.0' in result_msg["content"][0]["content"]
    t = rec.totals()
    assert t["llm_calls"] == 2 and t["input"] == 200 and t["cache_read"] == 50
    assert t["cost_usd"] == pytest.approx((200 * 2 + 40 * 10 + 50 * 0.1) / 1e6)


def test_same_settings_in_both_modes():
    _, fc1 = run([final()], "classic")
    _, fc2 = run([final()], "code")
    for key in ("model", "max_tokens", "output_config", "cache_control"):
        assert fc1.requests[0][key] == fc2.requests[0][key]
    assert [t["name"] for t in fc2.requests[0]["tools"]] == ["search_api", "execute"]


def test_bad_classic_args_return_is_error():
    rec, fc = run([tool_use("coin_overview", {"coin_id": 7}), final()], "classic")
    res = fc.requests[1]["messages"][-1]["content"][0]
    assert res["is_error"] and "coin_id must be str" in res["content"]
    assert rec.data_calls == 0


def test_search_api_in_code_mode():
    rec, fc = run([tool_use("search_api", {"query": ""}), final()], "code")
    res = fc.requests[1]["messages"][-1]["content"][0]
    assert "crypto.coin_overview(coin_id: str) -> dict" in res["content"]
    assert rec.data_calls == 0


def test_turn_limit_and_refusal():
    loop = [tool_use("search_api", {"query": ""}, id_=f"t{i}") for i in range(agent.MAX_TURNS)]
    rec, _ = run(loop, "code")
    assert rec.status == "turn_limit" and len(rec.llm_calls) == agent.MAX_TURNS
    refused = NS(content=[], stop_reason="refusal", usage=_usage())
    rec, _ = run([refused], "classic")
    assert rec.status == "refusal" and rec.answer == ""


def _image_ready():
    return subprocess.run(["docker", "image", "inspect", executor.IMAGE],
                          capture_output=True).returncode == 0


@pytest.mark.skipif(not _image_ready(), reason="sandbox image missing")
def test_execute_in_code_mode_runs_sandbox():
    code = "print(crypto.coin_overview('bitcoin')['price_usd'] * 2)"
    rec, fc = run([tool_use("execute", {"code": code}), final("$200")], "code")
    res = fc.requests[1]["messages"][-1]["content"][0]
    assert res["content"].strip() == "200.0" and not res["is_error"]
    assert rec.data_calls == 1 and rec.tool_seconds > 0


def test_code_inline_has_one_tool_with_the_api_in_its_description():
    _, fc = run([final()], "code-inline")
    tools = fc.requests[0]["tools"]
    assert [t["name"] for t in tools] == ["execute"]
    assert "crypto.coin_overview(coin_id: str) -> dict" in tools[0]["description"]
    assert agent.CODE_TOOLS[1]["description"] in tools[0]["description"]   # same base text
    rec, _ = run([tool_use("search_api", {"query": ""}), final()], "code-inline")
    assert rec.data_calls == 0      # search_api is not a tool in this mode -> refused as unknown
