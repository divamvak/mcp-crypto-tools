"""
runner.py: runs INSIDE the sandbox container (stdlib only, no network).

Protocol: one JSON object per line.
  host -> sandbox  {"code": "...", "spec": {"op": ["param", ...]}}     (first line)
  sandbox -> host  {"type": "call", "op": "...", "args": {...}}
  host -> sandbox  {"result": {...}}  or  {"error": "..."}
  sandbox -> host  {"type": "done", "stdout": "...", "error": null | "traceback"}

The `crypto` module the LLM imports is built here from the host's spec. Its functions
are stubs: they do no I/O of their own, they only ask the host over the pipe.

NOTE: this file is a convenience, not a security boundary. The LLM's code runs in the
same process and could write raw protocol lines itself. That is fine: every request
still goes through the host's allowlist, argument check and call budget. The container
(no network, read-only, non-root) is what contains the code; the host is what decides.
"""

import contextlib
import io
import json
import os
import sys
import traceback
import types

MAX_STDOUT = 20_000  # chars returned to the LLM; the rest is truncated


def _protocol_streams():
    """Move the protocol to private fds; point fd 0/1 at /dev/null so stray native
    writes (or reads) by the LLM's code cannot corrupt the channel by accident."""
    p_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
    p_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    return p_in, p_out


def _build_module(spec, p_in, p_out):
    mod = types.ModuleType("crypto", "Crypto market data. Use search_api to see the API.")

    class CryptoAPIError(Exception):
        """The host refused or could not run the call."""

    def _call(op, params, args, kwargs):
        if len(args) > len(params):
            raise TypeError(f"{op}() takes at most {len(params)} positional argument(s)")
        payload = dict(zip(params, args))
        for k in kwargs:
            if k in payload:
                raise TypeError(f"{op}() got multiple values for argument {k!r}")
        payload.update(kwargs)
        p_out.write(json.dumps({"type": "call", "op": op, "args": payload}) + "\n")
        line = p_in.readline()
        if not line:
            raise CryptoAPIError("host closed the channel")
        msg = json.loads(line)
        if "error" in msg:
            raise CryptoAPIError(msg["error"])
        return msg["result"]

    def make(op, params):
        def stub(*args, **kwargs):
            return _call(op, params, args, kwargs)
        stub.__name__ = op
        stub.__qualname__ = op
        return stub

    for op, params in spec.items():
        setattr(mod, op, make(op, tuple(params)))
    mod.CryptoAPIError = CryptoAPIError
    return mod


def main():
    p_in, p_out = _protocol_streams()
    first = json.loads(p_in.readline())
    crypto = _build_module(first["spec"], p_in, p_out)
    sys.modules["crypto"] = crypto  # so `import crypto` works too

    buf = io.StringIO()
    error = None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = compile(first["code"], "<llm_code>", "exec")
            exec(code, {"__name__": "__main__", "crypto": crypto})
        except BaseException:  # also SystemExit / KeyboardInterrupt from the code
            error = traceback.format_exc(limit=-3)
    out = buf.getvalue()
    if len(out) > MAX_STDOUT:
        out = out[:MAX_STDOUT] + f"\n...[truncated, {len(out)} chars total]"
    p_out.write(json.dumps({"type": "done", "stdout": out, "error": error}) + "\n")


if __name__ == "__main__":
    main()
