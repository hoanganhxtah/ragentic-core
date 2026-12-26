"""MCP Client wrapper — kết nối Banking MCP Server và load tools.

Dùng ``langchain-mcp-adapters`` để biến MCP tools thành LangChain BaseTool.
Graceful fallback: trả ``[]`` nếu server offline — không raise.
"""

from __future__ import annotations

import logging

import httpx
from langchain_core.tools import BaseTool

_log = logging.getLogger(__name__)


def _no_proxy_client_factory(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """Tạo httpx client KHÔNG đi qua system proxy cho lời gọi MCP nội bộ."""
    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        auth=auth,
        trust_env=False,
        follow_redirects=True,
    )


async def load_banking_tools(server_url: str) -> list[BaseTool]:
    """Async: kết nối MCP server, load tools. Trả [] nếu lỗi."""
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        client = MultiServerMCPClient(
            {
                "banking": {
                    "url": server_url,
                    "transport": "streamable_http",
                    "httpx_client_factory": _no_proxy_client_factory,
                }
            }
        )
        tools: list[BaseTool] = await client.get_tools()
        _log.info(
            "[banking_mcp_client] Loaded %d tools from %s | %s",
            len(tools),
            server_url,
            [t.name for t in tools],
        )
        return tools
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "[banking_mcp_client] MCP server not available at %s: %s. "
            "rag_agent will run without banking tools.",
            server_url,
            exc,
        )
        return []
