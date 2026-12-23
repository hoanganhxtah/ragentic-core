"""Per-agent tool registry for the supervisor multi-agent system.

``build_agent_tools_async(retriever)`` loads local tools and MCP tools (if
``MCP_SERVER_URL`` is reachable). If the MCP server is offline, agents fall
back cleanly to local tools only.

``retriever`` is an ``app.retrieval.rag_client.RagClient``.
"""

import os
from typing import Dict, List

from langchain_core.tools import BaseTool

from app.agent.tools.vectordb_tool import make_search_vectordb
from app.agent.tools.web_search_tool import web_search
from app.agent.tools.handoff import handoff_to_rag_agent, handoff_to_web_agent
from app.agent.tools.banking_mcp_client import load_banking_tools
from app.retrieval.rag_client import RagClient


async def build_agent_tools_async(retriever: RagClient) -> Dict[str, List[BaseTool]]:
    """Async version — dùng từ FastAPI lifespan để load MCP tools đúng cách.

    Await ``load_banking_tools()`` trực tiếp, không dùng asyncio.run().
    Graceful fallback: nếu MCP offline, rag_agent chạy với search_vectordb only.
    """
    mcp_server_url = os.getenv("MCP_SERVER_URL", "http://localhost:8003/mcp")
    banking_tools = await load_banking_tools(mcp_server_url)

    # Reports execute at the supervisor, which retains the user's conversation.
    report_tools = [t for t in banking_tools if t.name == "submit_issue_report"]
    rag_tools = [t for t in banking_tools if t.name not in {"submit_issue_report", "get_weather"}]
    _DATETIME_TOOL_NAMES = {"get_datetime_api_v1_get_datetime_get", "get_datetime"}
    weather_tools = [t for t in banking_tools if t.name in _DATETIME_TOOL_NAMES | {"get_weather"}]

    return {
        "supervisor": [handoff_to_rag_agent, handoff_to_web_agent] + report_tools,
        "rag_agent": [make_search_vectordb(retriever)] + rag_tools,
        "web_agent": [web_search] + weather_tools,
    }
