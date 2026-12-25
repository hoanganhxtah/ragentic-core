"""Handoff tools for the supervisor.

Each tool takes a ``task``: a self-contained request for that step. It returns a
``Command`` that jumps to the sub-agent node in the PARENT graph and writes
``task`` into the state, so the sub-agent works on exactly that step and the
validator grades the result against it.

Two subtleties:

1. ``graph=Command.PARENT``: the supervisor runs as a subgraph node, so the goto
   must target the parent graph to reach ``rag_agent`` / ``web_agent``.
2. We re-emit ``state["messages"]`` plus the new ``ToolMessage``. Otherwise the
   supervisor's ``AIMessage(tool_calls=...)`` is dropped from the shared
   history, leaving an orphan tool result that breaks Anthropic/Bedrock.
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

_TASK_DESC = (
    "Nhiệm vụ CỤ THỂ cho bước này, viết thành câu hỏi tự đủ nghĩa "
    "(không cần đọc lịch sử vẫn hiểu), cùng ngôn ngữ với người dùng. "
    "Ví dụ: 'Tỷ lệ hoàn tiền của thẻ tín dụng VNBank StepUp là bao nhiêu?'"
)


def _handoff(target: str, task: str, tool_call_id: str, state: dict) -> Command:
    messages = state["messages"]
    tool_msgs = [
        ToolMessage(
            content=f"Handing off to {target}: {task}",
            name=f"handoff_to_{target}",
            tool_call_id=tool_call_id,
        )
    ]

    # Bedrock/Anthropic require a ToolMessage for every tool_call_id in the
    # last AIMessage. Close any sibling tool calls if the LLM emitted >1.
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    if last_ai and last_ai.tool_calls:
        answered_ids = {
            m.tool_call_id for m in messages if isinstance(m, ToolMessage)
        } | {tool_call_id}
        for tc in last_ai.tool_calls:
            tc_id = tc.get("id")
            if tc_id and tc_id not in answered_ids:
                tool_msgs.append(
                    ToolMessage(
                        content="Deferred: only one handoff executes per step. Call this tool again on the next turn if still needed.",
                        name=tc.get("name") or "handoff",
                        tool_call_id=tc_id,
                    )
                )

    return Command(
        goto=target,
        graph=Command.PARENT,
        update={"messages": messages + tool_msgs, "task": task},
    )


@tool("handoff_to_rag_agent")
def handoff_to_rag_agent(
    task: Annotated[str, _TASK_DESC],
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
) -> Command:
    """Hand off to the RAG agent to look up the INTERNAL knowledge base
    (company documents, policies, products, internal procedures)."""
    return _handoff("rag_agent", task, tool_call_id, state)


@tool("handoff_to_web_agent")
def handoff_to_web_agent(
    task: Annotated[str, _TASK_DESC],
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
) -> Command:
    """Hand off to the Web agent to search the PUBLIC web for external,
    up-to-date, or general information not in the internal knowledge base."""
    return _handoff("web_agent", task, tool_call_id, state)
