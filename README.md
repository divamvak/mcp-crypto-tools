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

code_mode/      experiment: the same 6 operations as a Python API the model writes code against
  api.py          the ops (single source of truth), strict argument checks
  executor.py     runs the model's code in a throwaway Docker container, serves its calls on the host
  sandbox/        container image (stdlib only, no network, non-root)
  agent.py        hand-written tool-use loop: classic | code | code-inline
  snapshot.py     record CoinGecko once, replay it for every benchmark run
  bench.py        the benchmark (code-based grading, no LLM judge)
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

## Code Mode experiment: tools vs. code

**Question:** instead of giving the model 6 tools and letting it call them one by one,
what if it gets *one* tool, `execute(code)`, and writes a short Python script against the
same 6 operations? (The idea behind Cloudflare's and Anthropic's "code mode" posts.)

**Why it could help:** with classic tool calling, every tool result goes back into the
model's context: a 90-day price history for 5 coins is thousands of tokens the model only
needs to reduce to one number. In code mode the loop, the filtering and the arithmetic run
in the sandbox and only the final result comes back.

### Three modes, same everything else

| mode | the model gets |
|---|---|
| `classic` | the 6 operations as 6 normal tools |
| `code` | 2 tools: `search_api` (look up the API) + `execute(code)` |
| `code-inline` | 1 tool: `execute(code)`, with the API reference inside its description |

Same model (`claude-sonnet-5-5`, effort `medium`), same prompt caching, same data functions,
same descriptions. Every question asks for a final `ANSWER: ...` line in a fixed format,
graded **in code** against the answer computed from the same data. No LLM judge.

### How the sandbox is built

```
model's code ──► Docker container (--network none, read-only, non-root, cap-drop ALL, 256 MB)
                   crypto.price_history("bitcoin", 30)   ← a stub: it can only write a request
                         │  JSON line over stdin/stdout
                         ▼
host dispatcher ── runs ONLY the 6 known ops (allowlist), checks every argument,
                   max 30 calls / 30 s per run, caps every protocol line, kills the container after
```

The stubs inside the container are only a convenience. The real boundary is the host
dispatcher plus a container with no network: whatever the code does inside the container,
the only thing it can reach outside is the 6 allowed ops. Tests run real Docker containers
to check this (no network, a forged request for an unknown op is refused).

### Results

11 questions in 4 tiers × 3 modes × 3 runs = 99 runs, the modes interleaved in one run
so that API slowness hits all of them equally. CoinGecko data is a **recorded snapshot**
(2026-12-03), so every run sees exactly the same numbers. Results:
`bench/results/2026-12-04_1920.jsonl`.

| tier (example) | classic | code | code-inline | cost saved |
|---|---|---|---|---|
| simple: *"BTC price?"* | $0.0057 | $0.0056 | $0.0057 | none |
| medium: *"BTC vs ETH, 30 days"* | $0.0084 | $0.0068 | $0.0076 | 10–19% |
| multi: *"RSI of today's top 5 movers"* | $0.0172 | $0.0079 | $0.0077 | **54%** |
| hard: *"top-50 movers, best 30-day return ÷ volatility"* | $0.0262 | $0.0103 | $0.0094 | **61–64%** |
| **all** | **$0.0149** | **$0.0077** | **$0.0076** | **49%** |
| correct answers | 33/33 | 33/33 | 33/33 | |

Mean input tokens per run on the hard tier: classic 9,810 · code 4,055 · code-inline 3,099.

**What it shows**

- **Code mode pays off when a lot of data passes between steps.** On simple questions there
  is nothing to save; on hard ones it costs ~60% less, because the price histories never
  enter the model's context.
- **With few tools, put the API in the tool description.** `code-inline` was the cheapest
  and the fastest (median 9.9 s vs 11.1 s classic and 13.8 s `code`). The `search_api` step
  costs a round-trip; it only earns that back when there are many tools to search.
- **Classic tool calling is better than its reputation.** The model called independent tools
  *in parallel* (3 LLM calls, not 6), so code mode only wins clearly where the steps
  *depend* on each other or need arithmetic.

### Limitations (read before quoting the numbers)

- **Accuracy did not separate the modes.** All three got 33/33: the questions, even the
  hard tier, are within what Sonnet 5.5 solves either way. The result is "same accuracy at
  about half the cost", **not** "code mode is smarter".
- **Small and narrow:** 11 questions, 3 runs each, one model, one domain, only 6 tools. With
  dozens of tools the classic mode's tool definitions alone would cost more, so the gap
  would likely grow; that was not measured here.
- **Latency is indicative only.** The API was slow on the day of the final run (simple
  questions took ~13 s vs ~3 s the day before) with outliers up to 37 s; medians are given,
  but the timing differences are within that noise. Cost and tokens are the solid numbers.
- **One grader fix after the pilot:** "current price" in the drawdown question had two
  valid readings (last daily close vs live price); the grader accepts both. The pilot run
  is kept in `bench/results/2026-12-04_1916_pilot-hard.jsonl`.
- **Snapshot data, not live.** Replaying one recorded day makes runs comparable; it does not
  test how either mode handles API errors or rate limits.
- The sandbox runs code the model writes. It is built to be safe (see above), but it is an
  experiment, not a hardened multi-tenant service.

### Run it yourself

Needs Docker and an `ANTHROPIC_API_KEY` in `.env` (costs money: the full benchmark was
about $1.00).

```bash
docker build -t crypto-codemode-sandbox:py3.12 code_mode/sandbox/
uv run python -m code_mode.agent --mode code-inline "RSI of today's top 5 movers?"
uv run python -m code_mode.snapshot record bench/data/snapshot.json      # record data once (slow on the free API)
uv run python -m code_mode.bench bench/data/snapshot.json --expected     # expected answers, no LLM, free
uv run python -m code_mode.bench bench/data/snapshot.json --runs 3 --modes classic,code,code-inline
uv run python -m code_mode.bench bench/data/snapshot.json --report bench/results/<file>.jsonl
```

## Notes & disclaimer

- Educational project for learning the MCP server pattern. **Not financial advice.**
- Data and attribution per the [CoinGecko API terms](https://www.coingecko.com/en/api/documentation).
- License: MIT.
