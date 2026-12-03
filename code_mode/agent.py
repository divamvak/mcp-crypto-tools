"""
agent.py: one hand-written tool-use loop, two ways to give Claude the same data.

    classic    6 tools, one per API function. Every tool result lands in the context.
    code       2 tools: search_api(query) and execute(code). The code runs in the
               sandbox (executor.py); only what it print()s lands in the context.
    code-inline 1 tool: execute(code), with the whole API (signatures + docs) inside its
               description, so no search_api round-trip (fits when the API is small).

Everything else is identical on purpose, so the benchmark compares only the tool surface:
same model, same effort, same caching, same data functions (api.OPS), same descriptions
(the classic tool descriptions and search_api render the same api.py text).

    .venv/bin/python -m code_mode.agent --mode code "RSI of today's top 5 movers?"

Measurement: every LLM call records usage (uncached input, cache read, cache write,
output), its own latency, and the stop reason. Cost is computed from the price table
below; check it against the current pricing page before quoting numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass, field

import anthropic

from code_mode import api, executor

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"      # a fixed, explicit level: both modes must run at the same one
MAX_TOKENS = 16_000
MAX_TURNS = 12         # LLM calls per question; a runaway loop ends as "turn_limit"

# USD per 1M tokens (Claude Sonnet 5.5). Cache write = 1.25x input (5 min TTL).
PRICE = {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50}

SYSTEM_BASE = (
    "You answer questions about the crypto market using live data from your tools. "
    "Use only numbers that came from the tools; never invent or remember prices. "
    "Answer concisely and include the key numbers."
)
SYSTEM = {
    "classic": SYSTEM_BASE,
    "code": SYSTEM_BASE + (
        " To get data, write Python that uses the `crypto` module and run it with the "
        "execute tool. If you do not know the functions yet, call search_api first. "
        "Do the looping, filtering and arithmetic inside the code and print() only what "
        "you need for the answer. Prefer one execute call per question."
    ),
    "code-inline": SYSTEM_BASE + (
        " To get data, write Python that uses the `crypto` module (documented in the execute "
        "tool) and run it with the execute tool. Do the looping, filtering and arithmetic "
        "inside the code and print() only what you need for the answer. Prefer one execute "
        "call per question."
    ),
}

_JSON_TYPE = {str: "string", int: "integer"}


def classic_tools(ops: dict[str, api.Op] = api.OPS) -> list[dict]:
    tools = []
    for name, op in ops.items():
        props = {}
        for p in op.params:
            props[p.name] = {"type": _JSON_TYPE[p.type]}
            if p.default is not api.REQUIRED:
                props[p.name]["description"] = f"default {p.default!r}"
        tools.append({
            "name": name,
            "description": op.doc,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": props,
                "required": [p.name for p in op.params if p.default is api.REQUIRED],
                "additionalProperties": False,
            },
        })
    return tools


CODE_TOOLS = [
    {
        "name": "search_api",
        "description": "Search the `crypto` Python API. Returns matching function "
                       "signatures and what each returns. Empty query lists everything.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "execute",
        "description": "Run Python 3.12 code in a sandbox with no network. The `crypto` "
                       "module is already imported. Only print() output comes back.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
    },
]


def inline_tools(ops: dict[str, api.Op] = api.OPS) -> list[dict]:
    """execute only; the API reference travels in its description (same text search_api returns)."""
    execute = dict(CODE_TOOLS[1])
    execute["description"] = (CODE_TOOLS[1]["description"] + "\n\nThe `crypto` API:\n\n"
                              + api.search_api("", ops))
    return [execute]


@dataclass
class LLMCall:
    input: int
    output: int
    cache_read: int
    cache_write: int
    seconds: float
    stop_reason: str


@dataclass
class RunRecord:
    mode: str
    question: str
    status: str = "ok"            # ok | turn_limit | refusal | max_tokens | api_error
    answer: str = ""
    llm_calls: list[LLMCall] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)   # tool names, in order
    data_calls: int = 0           # crypto API calls actually served by the host
    tool_seconds: float = 0.0
    total_seconds: float = 0.0
    error: str | None = None

    def totals(self) -> dict:
        t = {k: sum(getattr(c, k) for c in self.llm_calls)
             for k in ("input", "output", "cache_read", "cache_write")}
        t["cost_usd"] = round(sum(t[k] * PRICE[k] for k in t) / 1e6, 6)
        t["llm_calls"] = len(self.llm_calls)
        return t


async def _run_tool(mode: str, name: str, args: dict, ops: dict[str, api.Op],
                    rec: RunRecord) -> tuple[str, bool]:
    """Execute one tool call on the host. Returns (content, is_error)."""
    if mode == "classic":
        op = ops.get(name)
        if op is None:
            return f"unknown tool {name!r}", True
        try:
            kwargs = api.bind_args(op, args)
        except api.ArgError as e:
            return str(e), True
        rec.data_calls += 1
        try:
            result = await op.fn(**kwargs)
        except Exception as e:  # same rule as the executor: report, never crash the loop
            return f"{name} failed on the host: {type(e).__name__}", True
        return json.dumps(result), "error" in result
    if name == "search_api" and mode == "code":
        return api.search_api(str(args.get("query", "")), ops), False
    if name == "execute":
        r = await executor.execute(str(args.get("code", "")), ops=ops)
        rec.data_calls += len(r.calls)
        return r.for_llm(), r.status != "ok"
    return f"unknown tool {name!r}", True


async def run(question: str, mode: str, *, client=None, ops: dict[str, api.Op] = api.OPS,
              model: str = MODEL, effort: str = EFFORT) -> RunRecord:
    if mode not in SYSTEM:
        raise ValueError(f"mode must be one of {sorted(SYSTEM)}")
    client = client or anthropic.AsyncAnthropic()
    tools = {"classic": classic_tools, "code": lambda _ops: CODE_TOOLS,
             "code-inline": inline_tools}[mode](ops)
    messages: list[dict] = [{"role": "user", "content": question}]
    rec = RunRecord(mode, question)
    start = time.perf_counter()
    try:
        for _ in range(MAX_TURNS):
            t0 = time.perf_counter()
            resp = await client.messages.create(
                model=model, max_tokens=MAX_TOKENS, system=SYSTEM[mode], tools=tools,
                messages=messages, output_config={"effort": effort},
                cache_control={"type": "ephemeral"},   # same automatic caching in both modes
            )
            u = resp.usage
            rec.llm_calls.append(LLMCall(
                input=u.input_tokens, output=u.output_tokens,
                cache_read=u.cache_read_input_tokens or 0,
                cache_write=u.cache_creation_input_tokens or 0,
                seconds=round(time.perf_counter() - t0, 3), stop_reason=resp.stop_reason))

            if resp.stop_reason in ("refusal", "max_tokens"):
                rec.status = resp.stop_reason
                break
            # Append the whole content (thinking blocks included, unchanged).
            messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason != "tool_use" or not uses:
                rec.answer = "".join(b.text for b in resp.content if b.type == "text").strip()
                break
            results = []
            for b in uses:   # all results go back in ONE user message
                rec.tool_calls.append(b.name)
                t1 = time.perf_counter()
                content, is_error = await _run_tool(mode, b.name, b.input, ops, rec)
                rec.tool_seconds += time.perf_counter() - t1
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": content, "is_error": is_error})
            messages.append({"role": "user", "content": results})
        else:
            rec.status = "turn_limit"
    except anthropic.APIError as e:
        rec.status, rec.error = "api_error", f"{type(e).__name__}: {str(e)[:200]}"
    rec.tool_seconds = round(rec.tool_seconds, 3)
    rec.total_seconds = round(time.perf_counter() - start, 3)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask one question in classic or code mode.")
    ap.add_argument("question")
    ap.add_argument("--mode", choices=sorted(SYSTEM), default="code")
    ap.add_argument("--json", action="store_true", help="print the full record as JSON")
    a = ap.parse_args()
    rec = asyncio.run(run(a.question, a.mode))
    if a.json:
        print(json.dumps({**asdict(rec), "totals": rec.totals()}, indent=2))
        return
    print(rec.answer or f"[{rec.status}] {rec.error or ''}")
    t = rec.totals()
    print(f"\n[{rec.mode}] status={rec.status} llm_calls={t['llm_calls']} "
          f"tools={rec.tool_calls} data_calls={rec.data_calls}\n"
          f"tokens in={t['input']} cache_read={t['cache_read']} cache_write={t['cache_write']} "
          f"out={t['output']}  cost=${t['cost_usd']:.4f}  time={rec.total_seconds:.1f}s "
          f"(tools {rec.tool_seconds:.1f}s)")


if __name__ == "__main__":
    main()
