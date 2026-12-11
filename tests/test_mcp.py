"""Integration tests for the FastMCP server over stdio."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def _run_mcp_checks() -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools_resp = await session.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            assert {
                "list_clients",
                "get_portfolio_holdings",
                "list_ips_policies",
                "get_ips_policy",
                "get_factsheet",
            }.issubset(tool_names)

            clients_res = await session.call_tool("list_clients", {})
            clients = [c.text for c in clients_res.content]
            assert isinstance(clients, list)
            assert "CLI-001" in clients

            portfolio_res = await session.call_tool("get_portfolio_holdings", {"client_id": "CLI-001"})
            portfolio = json.loads(portfolio_res.content[0].text)
            assert portfolio["client_id"] == "CLI-001"
            assert len(portfolio["holdings"]) > 0

            policies_res = await session.call_tool("list_ips_policies", {})
            policies = [c.text for c in policies_res.content]
            assert set(["Conservative", "Balanced", "Aggressive"]).issubset(set(policies))

            ips_res = await session.call_tool("get_ips_policy", {"policy_name": "Conservative"})
            ips = json.loads(ips_res.content[0].text)
            assert ips["policy_name"] == "Conservative"
            assert any(c["id"] == "IPS-1.1" for c in ips["clauses"])

            fs_res = await session.call_tool("get_factsheet", {"ticker": "PRVEX"})
            assert "Horizon Private Equity Fund IV" in fs_res.content[0].text

            err_res = await session.call_tool("get_portfolio_holdings", {"client_id": "UNKNOWN-999"})
            assert err_res.isError is True


def test_mcp_server_stdio_all_tools() -> None:
    asyncio.run(_run_mcp_checks())
