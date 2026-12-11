"""Demo script that loads tools from the MCP server and calls get_factsheet."""

from __future__ import annotations

import asyncio

from agent.tools import load_mcp_tools


async def main() -> None:
    tools = await load_mcp_tools()
    print("Loaded MCP tools:", [t.name for t in tools])

    get_fs = next(t for t in tools if t.name == "get_factsheet")
    result = await get_fs.ainvoke({"ticker": "PRVEX", "query": "liquidity lockup"})
    print("\n--- get_factsheet('PRVEX') ---")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
