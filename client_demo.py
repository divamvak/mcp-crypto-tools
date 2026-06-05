"""
client_demo.py — A tiny MCP *client* that talks to our server over stdio.

Shows the other half of the protocol: spawn the server as a subprocess, do the
MCP handshake, list the tools, and call one. This is exactly what Claude Desktop /
Claude Code do under the hood.

    uv run client_demo.py
"""

import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# How to launch our server (same command a real client would use).
SERVER = StdioServerParameters(command="uv", args=["run", "server.py"])


def _text(result) -> str:
    """Pull the text payload out of a CallToolResult."""
    return "".join(getattr(c, "text", "") for c in result.content)


async def main() -> None:
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()  # MCP handshake

            tools = await session.list_tools()
            print("Tools advertised by the server:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description.splitlines()[0]}")

            print("\nCalling get_market_overview() ...")
            res = await session.call_tool("get_market_overview", {})
            print(_text(res))

            print("Calling get_technical_indicators(bitcoin) ...")
            res = await session.call_tool("get_technical_indicators", {"coin_id": "bitcoin"})
            print(_text(res))


if __name__ == "__main__":
    asyncio.run(main())
