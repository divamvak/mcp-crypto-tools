"""
executor.py: run LLM-written code in a throwaway Docker container and serve its
`crypto.*` calls on the host.

    result = await execute("print(crypto.coin_overview('bitcoin')['price_usd'])")

The container has no network at all. Its only way out is the stdin/stdout pipe, and
on the host end of that pipe sits a dispatcher that:
  - runs only ops in the allowlist (api.OPS), with arguments checked by api.bind_args;
  - stops the run after MAX_CALLS calls or TIMEOUT_S seconds;
  - caps every protocol line, so a flood cannot blow up host memory.

One container per execute() call: nothing survives between runs (no state leaks from
one question to the next).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field

from code_mode import api

IMAGE = "crypto-codemode-sandbox:py3.12"
TIMEOUT_S = 30.0
MAX_CALLS = 30
MAX_LINE = 1_000_000  # bytes per protocol line (host-side read limit)
STDERR_CAP = 4_000


@dataclass
class ExecResult:
    status: str  # ok | error | timeout | call_limit | sandbox_error
    stdout: str = ""
    error: str | None = None
    calls: list[str] = field(default_factory=list)

    def for_llm(self) -> str:
        """What the model sees after execute(): output first, then any problem."""
        parts = [self.stdout.rstrip()] if self.stdout.strip() else []
        if self.status != "ok":
            parts.append(f"[{self.status}] {self.error or ''}".rstrip())
        return "\n".join(parts) or "(no output: use print() to return results)"


def docker_cmd(name: str) -> list[str]:
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",                        # no way to phone home
        "--memory", "256m", "--memory-swap", "256m",
        "--pids-limit", "64", "--cpus", "1",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:rw,size=16m",
        "--log-driver", "none",                     # outputs are not kept by dockerd
        IMAGE,
    ]


async def _dispatch(ops: dict[str, api.Op], msg: dict) -> dict:
    op = ops.get(msg.get("op")) if isinstance(msg.get("op"), str) else None
    if op is None:
        return {"error": f"unknown function: {str(msg.get('op'))[:60]!r}"}
    try:
        kwargs = api.bind_args(op, msg.get("args"))
    except api.ArgError as e:
        return {"error": f"{msg['op']}: {e}"}
    try:
        return {"result": await op.fn(**kwargs)}
    except Exception as e:  # network trouble etc.: report it, never crash the host loop
        return {"error": f"{msg['op']} failed on the host: {type(e).__name__}"}


async def execute(code: str, *, ops: dict[str, api.Op] = api.OPS,
                  timeout: float = TIMEOUT_S, max_calls: int = MAX_CALLS) -> ExecResult:
    name = f"codemode-{uuid.uuid4().hex[:12]}"
    try:
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd(name),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=MAX_LINE,
        )
    except FileNotFoundError:
        return ExecResult("sandbox_error", error="docker is not installed")

    stderr_buf = bytearray()

    async def drain_stderr():  # keep reading so a chatty stderr never blocks the child
        while chunk := await proc.stderr.read(4096):
            if len(stderr_buf) < STDERR_CAP:
                stderr_buf.extend(chunk[: STDERR_CAP - len(stderr_buf)])

    drain = asyncio.create_task(drain_stderr())
    result = ExecResult("sandbox_error")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        first = {"code": code, "spec": api.spec(ops)}
        proc.stdin.write((json.dumps(first) + "\n").encode())
        await proc.stdin.drain()
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            line = await asyncio.wait_for(proc.stdout.readline(), remaining)
            if not line:  # container exited without "done" (crash, OOM kill, ...)
                await proc.wait()
                err = stderr_buf.decode(errors="replace").strip()
                hint = f" (build it: docker build -t {IMAGE} code_mode/sandbox/)" \
                    if "Unable to find image" in err else ""
                result = ExecResult("sandbox_error", error=f"sandbox exited with code "
                                    f"{proc.returncode}{hint}: {err[-500:]}", calls=result.calls)
                break
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("not an object")
            if msg.get("type") == "done":
                result.status = "error" if msg.get("error") else "ok"
                result.stdout = str(msg.get("stdout", ""))
                result.error = msg.get("error")
                break
            if msg.get("type") != "call":
                result = ExecResult("sandbox_error", error="protocol violation", calls=result.calls)
                break
            result.calls.append(str(msg.get("op"))[:60])
            if len(result.calls) > max_calls:
                result.status, result.error = "call_limit", f"more than {max_calls} API calls"
                break
            reply = await asyncio.wait_for(_dispatch(ops, msg), max(deadline - loop.time(), 0.01))
            proc.stdin.write((json.dumps(reply) + "\n").encode())
            await proc.stdin.drain()
    except (TimeoutError, asyncio.TimeoutError):
        result.status, result.error = "timeout", f"exceeded {timeout:g}s"
    except (ValueError, json.JSONDecodeError):  # line over MAX_LINE, or not JSON
        result.status, result.error = "sandbox_error", "protocol violation"
    except (BrokenPipeError, ConnectionResetError):
        result.status, result.error = "sandbox_error", "sandbox closed the channel"
    finally:
        await _cleanup(proc, name)
        drain.cancel()
    return result


async def _cleanup(proc: asyncio.subprocess.Process, name: str) -> None:
    """Kill the docker client AND the container: killing only the client can leave the
    container running. `docker rm -f` on an already removed container is harmless."""
    if proc.returncode is None:
        proc.kill()
        rm = await asyncio.create_subprocess_exec(
            "docker", "rm", "--force", name,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        await rm.wait()
        await proc.wait()
