"""Supervisor multi-agent graph built with plain LangGraph primitives.

    START -> supervisor
    supervisor --handoff_to_rag_agent(task)--> rag_agent  (Command.PARENT)
    supervisor --handoff_to_web_agent(task)--> web_agent  (Command.PARENT)
    supervisor --(no tool call = final answer)--> END
    rag_agent / web_agent -> validator -> supervisor   (or END at MAX_HOPS)

The handoff writes ``task`` into the state. The sub-agent works on that task
only, and the validator grades its result against the same task. The validator
publishes its verdict as a ``[VALIDATOR] ...`` HumanMessage for the supervisor
to read (this also keeps Human/AI alternation valid for Anthropic/Bedrock).
"""

from __future__ import annotations

import copy
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

from app.agent.state import AgentState, ValidatorOutput
from app.agent.agents.rag_agent import create_rag_agent
from app.agent.agents.web_agent import create_web_agent
from app.agent.agents.supervisor import create_supervisor
from app.agent.agents.validator import create_validator
from app.agent.prompts import VALIDATOR_PROMPT
from app.config.app_settings import agent_settings

_log = logging.getLogger(__name__)

MAX_HOPS = 6  # số lần bàn giao tối đa trước khi buộc kết thúc
VALIDATOR_PREFIX = "[VALIDATOR]"
_SUB_AGENTS = ("rag_agent", "web_agent")


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------


def _extract_text(content) -> str:
    """Normalize message content to plain text.

    Bedrock Converse returns ``[{'type': 'text', 'text': '...'}]``; other
    providers return a string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _strip_thinking_blocks(msg):
    """Drop Bedrock thinking/tool_use blocks, keeping only text parts.

    Those blocks are only valid inside the sub-agent's own context and break
    the supervisor when it reads the shared history.
    """
    if not (isinstance(msg, AIMessage) and isinstance(msg.content, list)):
        return msg
    text_parts = [p for p in msg.content if isinstance(p, dict) and p.get("type") == "text"]
    if not text_parts:
        return msg
    msg = copy.copy(msg)
    msg.content = text_parts if len(text_parts) > 1 else text_parts[0].get("text", "")
    return msg


def is_user_question(msg) -> bool:
    """True for a real user message (not a ``[VALIDATOR]`` guidance line)."""
    return isinstance(msg, HumanMessage) and not _extract_text(msg.content).startswith(VALIDATOR_PREFIX)


def _last_user_question(messages: list) -> str:
    return next((_extract_text(m.content) for m in reversed(messages) if is_user_question(m)), "")


def _current_task(state: dict) -> str:
    """Task from the latest handoff, falling back to the user's question."""
    return state.get("task") or _last_user_question(state.get("messages", []))


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def _make_sub_agent_node(compiled_agent, agent_name: str):
    """Run the sub-agent on the current task only, returning only its final answer.

    Raw ToolMessages stay inside the sub-agent's own Langfuse trace so the
    supervisor context never bloats with raw search/retrieval snippets.
    """

    async def node(state: dict) -> dict:
        task = _current_task(state)
        result = await compiled_agent.ainvoke({"messages": [HumanMessage(content=task)]})
        final_ai = next(
            (
                _strip_thinking_blocks(m)
                for m in reversed(result["messages"][1:])
                if isinstance(m, AIMessage) and not m.tool_calls
            ),
            None,
        )
        produced = [final_ai] if final_ai is not None else []
        hops = state.get("agent_hops", 0) + 1

        tail = _extract_text(final_ai.content) if final_ai else ""
        _log.info(
            "[%s] done | task=%r | new_msgs=%d | hops=%d | tail=%.150s",
            agent_name, task, len(produced), hops, tail[-150:].replace("\n", " "),
        )
        return {"messages": produced, "agent_hops": hops}

    return node


def _make_validator_node(validator, retry_budget: int):
    """Grade the last sub-agent answer against the current task.

    Retries are counted here: a FAIL/AMBIGUOUS grade consumes one retry while the
    budget lasts; after that the supervisor is told to answer best-effort.
    """

    async def node(state: dict) -> dict:
        messages = state.get("messages", [])
        task = _current_task(state)
        answer = next(
            (
                _extract_text(m.content)
                for m in reversed(messages)
                if isinstance(m, AIMessage) and getattr(m, "name", "") in _SUB_AGENTS
            ),
            "",
        )

        out = None
        try:
            out = await validator.ainvoke([
                SystemMessage(content=VALIDATOR_PROMPT),
                HumanMessage(content=f"## Nhiệm vụ\n{task}\n\n## Kết quả\n{answer or '(trống)'}"),
            ])
        except Exception as exc:  # noqa: BLE001
            _log.warning("[validator] LLM call failed → AMBIGUOUS | error=%s", exc)
        if not isinstance(out, ValidatorOutput):
            out = ValidatorOutput(grade="AMBIGUOUS", reason="validator không trả kết quả hợp lệ")

        retry_count = state.get("retry_count", 0)
        guidance = f"{VALIDATOR_PREFIX} Grade={out.grade}"
        if out.grade != "PASS":
            if retry_count < retry_budget:
                retry_count += 1
                guidance += f" | rewritten_query={out.rewritten_query or task} | còn lượt thử"
            else:
                guidance += " | đã hết số lần thử — hãy tổng hợp best-effort và nêu rõ phần thiếu"
        guidance += f" | reason={out.reason}"

        _log.info("[validator] %s | retry=%d/%d", guidance, retry_count, retry_budget)
        return {"messages": [HumanMessage(content=guidance)], "retry_count": retry_count}

    return node


def _route_after_web_agent(state: dict) -> str:
    """Skip validator (#4) and return directly (#5) when web_agent succeeds cleanly."""
    messages = state.get("messages", [])
    answer = next(
        (
            _extract_text(m.content)
            for m in reversed(messages)
            if isinstance(m, AIMessage) and getattr(m, "name", "") == "web_agent"
        ),
        "",
    )
    has_good_answer = len(answer.strip()) >= 80 and "http" in answer
    if not has_good_answer:
        return "validator"

    if state.get("agent_hops", 0) == 1:
        sup_text = next(
            (
                _extract_text(m.content).lower()
                for m in reversed(messages)
                if isinstance(m, AIMessage) and getattr(m, "name", "") == "supervisor"
            ),
            "",
        )
        if "rag_agent" not in sup_text and "tài liệu nội bộ" not in sup_text:
            _log.info("[web_agent] good sourced answer on hop 1 → returning END directly")
            return END

    if state.get("agent_hops", 0) >= MAX_HOPS:
        return END
    # Route through validator so the last message before supervisor is a
    # HumanMessage (Mistral/Bedrock rejects trailing assistant messages).
    return "validator"


def _route_after_validator(state: dict) -> str:
    if state.get("agent_hops", 0) >= MAX_HOPS:
        _log.warning("MAX_HOPS=%d reached → forcing END", MAX_HOPS)
        return END
    return "supervisor"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_supervisor_graph(agent_tools: dict, checkpointer=None):
    """Build and compile the graph.

    Args:
        agent_tools: agent name -> toolset, from ``build_agent_tools_async()``.
        checkpointer: optional LangGraph checkpointer for cross-turn memory.
    """
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", create_supervisor(agent_tools["supervisor"]))
    builder.add_node("rag_agent", _make_sub_agent_node(create_rag_agent(agent_tools["rag_agent"]), "rag_agent"))
    builder.add_node("web_agent", _make_sub_agent_node(create_web_agent(agent_tools["web_agent"]), "web_agent"))
    builder.add_node("validator", _make_validator_node(create_validator(), agent_settings.RETRY_BUDGET))

    builder.add_edge(START, "supervisor")
    # Handoffs jump to sub-agents via Command.PARENT; a final answer ends here.
    builder.add_edge("supervisor", END)
    builder.add_edge("rag_agent", "validator")
    builder.add_conditional_edges("web_agent", _route_after_web_agent, ["validator", "supervisor", END])
    builder.add_conditional_edges("validator", _route_after_validator, ["supervisor", END])

    graph = builder.compile(checkpointer=checkpointer)
    _log.info("Supervisor graph compiled (memory=%s)", "checkpointer" if checkpointer else "none")
    return graph
