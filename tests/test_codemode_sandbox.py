"""Isolation tests for the Code Mode sandbox: real Docker, fake data ops (no CoinGecko).

The isolation properties are tested, not assumed. Skipped when Docker or the image is
missing (build it: docker build -t crypto-codemode-sandbox:py3.12 code_mode/sandbox/).
"""

import asyncio
import json
import os
import shutil
import subprocess

import pytest

from code_mode import api, executor


def _image_ready() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", executor.IMAGE],
                          capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _image_ready(), reason="docker or sandbox image missing")

HOST_LOG: list[tuple[str, dict]] = []


async def _overview(coin_id: str) -> dict:
    HOST_LOG.append(("coin_overview", {"coin_id": coin_id}))
    return {"coin_id": coin_id, "price_usd": {"bitcoin": 100.0, "ethereum": 5.0}.get(coin_id, 1.0)}


async def _slow() -> dict:
    await asyncio.sleep(10)
    return {}


async def _boom() -> dict:
    raise RuntimeError("secret detail that must not leak")


FAKE = {
    "coin_overview": api.Op(_overview, (api.Param("coin_id", str),), "fake"),
    "slow": api.Op(_slow, (), "fake"),
    "boom": api.Op(_boom, (), "fake"),
}


def run(code, **kw):
    kw.setdefault("ops", FAKE)
    return asyncio.run(executor.execute(code, **kw))


def _leftover_containers() -> str:
    return subprocess.run(["docker", "ps", "-aq", "--filter", "name=codemode-"],
                          capture_output=True, text=True).stdout.strip()


# ── the happy path ───────────────────────────────────────────────────────────
def test_code_calls_host_and_only_prints_return():
    r = run(
        "total = 0\n"
        "for c in ['bitcoin', 'ethereum']:\n"
        "    total += crypto.coin_overview(c)['price_usd']\n"
        "print('total', total)\n"
    )
    assert r.status == "ok", r
    assert r.stdout.strip() == "total 105.0"    # only the final answer reaches the LLM
    assert r.calls == ["coin_overview", "coin_overview"]


def test_import_crypto_and_positional_or_keyword_args():
    r = run("import crypto\nprint(crypto.coin_overview(coin_id='bitcoin')['price_usd'])")
    assert r.status == "ok" and r.stdout.strip() == "100.0"


def test_exception_in_code_comes_back_as_traceback():
    r = run("print('before')\n1/0")
    assert r.status == "error"
    assert "before" in r.stdout and "ZeroDivisionError" in r.error
    assert "ZeroDivisionError" in r.for_llm()


# ── the host decides ─────────────────────────────────────────────────────────
def test_bad_arguments_refused_by_host():
    r = run("try:\n    crypto.coin_overview(42)\nexcept crypto.CryptoAPIError as e:\n    print(e)")
    assert "coin_id must be str" in r.stdout


def test_forged_call_to_unknown_op_refused():
    """The code bypasses the stubs and writes a raw protocol line itself: the host's
    allowlist still refuses it. The stubs are convenience; the host is the boundary."""
    forged = json.dumps({"type": "call", "op": "os.system", "args": {"cmd": "id"}})
    code = (
        "import sys\n"
        "m = sys.modules['crypto']\n"
        # dig the private channel out of the stub's closure
        "call = [c.cell_contents for c in m.coin_overview.__closure__ if callable(c.cell_contents)][0]\n"
        "cells = [c.cell_contents for c in call.__closure__]\n"
        "p_out = [x for x in cells if getattr(x, 'mode', None) == 'w']\n"
        "p_in = [x for x in cells if getattr(x, 'mode', None) == 'r']\n"
        f"p_out[0].write({forged!r} + '\\n')\n"
        "print(p_in[0].readline())\n"
    )
    r = run(code)
    assert r.status == "ok", r
    assert "unknown function" in r.stdout
    assert all(op == "coin_overview" for op, _ in HOST_LOG)


def test_host_exception_is_reported_without_details():
    r = run("try:\n    crypto.boom()\nexcept crypto.CryptoAPIError as e:\n    print(e)")
    assert "boom failed on the host: RuntimeError" in r.stdout
    assert "secret detail" not in r.stdout


def test_call_budget_stops_the_run():
    r = run("while True:\n    crypto.coin_overview('bitcoin')", max_calls=5)
    assert r.status == "call_limit"
    assert len(r.calls) == 6   # the 6th call is the one refused
    assert _leftover_containers() == ""


# ── the container contains ───────────────────────────────────────────────────
def test_no_network():
    r = run(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('CONNECTED')\n"
        "except OSError as e:\n"
        "    print('blocked', type(e).__name__)\n"
    )
    assert r.status == "ok" and "blocked" in r.stdout and "CONNECTED" not in r.stdout


def test_no_host_secrets_in_env(monkeypatch):
    """Nothing from the host environment crosses into the container. (GPG_KEY, if seen,
    is the python image's PUBLIC release-signing fingerprint, not a secret.)"""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-leak")
    r = run("import os\nprint(sorted(os.environ))\nprint('sk-test' in repr(os.environ))")
    names, leaked = r.stdout.strip().splitlines()
    assert "ANTHROPIC_API_KEY" not in names and "COINGECKO_API_KEY" not in names
    assert leaked == "False"


def test_read_only_root_and_non_root_user():
    r = run(
        "import os\n"
        "print('uid', os.getuid())\n"
        "try:\n"
        "    open('/opt/codemode/x', 'w')\n"
        "    print('WROTE')\n"
        "except OSError as e:\n"
        "    print('ro', type(e).__name__)\n"
    )
    assert "uid 10001" in r.stdout and "ro " in r.stdout and "WROTE" not in r.stdout


def test_timeout_kills_container():
    r = run("while True:\n    pass", timeout=3)
    assert r.status == "timeout"
    assert _leftover_containers() == ""


def test_slow_host_op_hits_the_same_deadline():
    r = run("crypto.slow()", timeout=2)
    assert r.status == "timeout"


def test_fresh_container_each_run():
    run("open('/tmp/marker', 'w').write('x')")
    r = run("import os\nprint(os.path.exists('/tmp/marker'))")
    assert r.stdout.strip() == "False"


def test_huge_output_is_truncated():
    r = run("print('x' * 100_000)")
    assert r.status == "ok" and "truncated" in r.stdout and len(r.stdout) < 25_000
