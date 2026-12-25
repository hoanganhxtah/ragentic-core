"""Supervisor multi-agent engine.

Dùng ``MemorySaver`` cho conversation memory trong phiên (in-memory, per-process).
Lịch sử chat được lưu vào bảng ``chat_messages`` (PostgreSQL) sau mỗi turn bởi
endpoint — engine trả về ``(answer, api_steps, all_steps, time_response)``.

Thinking / STATUS xử lý theo từng path:
- stream()  → phân tách thành event ``thinking`` / ``token`` riêng; UI tự render
- run()     → strip toàn bộ thinking + [STATUS:] trước khi trả JSON answer
"""

from __future__ import annotations

import json
import logging
import re as _re
import time
from typing import AsyncGenerator, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.config.app_settings import llm_settings
from app.config.env.langfuse_config import build_langfuse_config
from app.agent.tools.registry import build_agent_tools_async
from app.agent.graph import build_supervisor_graph, _extract_text, is_user_question
from app.retrieval.rag_client import RagClient

_log = logging.getLogger(__name__)

# Chỉ dùng trong run() — stream() để UI xử lý presentation
_THINKING_RE = _re.compile(r"<thinking>.*?</thinking>", _re.DOTALL | _re.IGNORECASE)
_THINK_TAG_RE = _re.compile(r"</?thinking>", _re.IGNORECASE)
_MAX_TAG_LEN = len("</thinking>")
_STATUS_RE   = _re.compile(r"\[STATUS:\s*\w+\]", _re.IGNORECASE)
_BR_RE       = _re.compile(r"<br\s*/?>", _re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    """Dùng cho run() — strip thinking blocks, [STATUS:], và <br> tags khỏi final answer JSON."""
    if not text:
        return ""
    text = _THINKING_RE.sub("", text)
    text = _STATUS_RE.sub("", text)
    text = _BR_RE.sub("\n", text)
    return text.strip()


def _is_trivial(text: str) -> bool:
    """Trả True nếu text quá ngắn/vô nghĩa để làm câu trả lời cuối.

    Supervisor đôi khi chỉ emit dấu chấm hoặc một từ đơn sau khi sub-agent
    đã trả lời đầy đủ. Những message đó không nên được dùng làm final answer.
    Ngưỡng 10 ký tự bao gồm cả trường hợp "OK.", "Xong.", "." v.v.
    """
    return len(text.strip()) < 10


def _initial_state(question: str) -> dict:
    """Input mỗi turn: câu hỏi mới + reset các bộ đếm/task của turn."""
    return {
        "messages": [HumanMessage(content=question)],
        "agent_hops": 0,
        "retry_count": 0,
        "task": None,
    }


def _current_turn(all_msgs: list) -> list:
    """Messages từ câu hỏi user cuối cùng trở đi (bỏ lịch sử cũ của MemorySaver)."""
    start = max((i for i, m in enumerate(all_msgs) if is_user_question(m)), default=0)
    return all_msgs[start:]


def _final_answer(all_msgs: list) -> str:
    """Câu trả lời cuối của TURN HIỆN TẠI.

    Thứ tự ưu tiên: supervisor không trivial → bất kỳ agent nào không trivial
    → supervisor dù trivial. Chỉ xét turn hiện tại, nên không bao giờ trả nhầm
    câu trả lời của lượt trước.
    """
    finals = [
        (getattr(m, "name", None) in ("supervisor", "", None), _strip_thinking(_extract_text(m.content)))
        for m in reversed(_current_turn(all_msgs))
        if isinstance(m, AIMessage) and not m.tool_calls
    ]
    supervisor = [text for is_sup, text in finals if is_sup]
    return (
        next((t for t in supervisor if not _is_trivial(t)), None)
        or next((t for _, t in finals if not _is_trivial(t)), None)
        or next((t for t in supervisor if t), "")
    )


def _build_steps_for_turn(all_msgs: list) -> list:
    """Xây dựng danh sách steps chỉ cho TURN HIỆN TẠI.

    - ToolMessage được gán cho agent đã gọi tool (AIMessage trước nó),
      không dùng msg.name vì ToolMessage.name = tên tool, không phải tên agent.
    - HumanMessage ``[VALIDATOR]`` → step type "validate"; câu hỏi user bị bỏ qua.
    """
    steps: list = []
    last_ai_agent = ""   # agent gọi tool gần nhất — dùng để gán cho ToolMessage

    for msg in _current_turn(all_msgs):
        if isinstance(msg, HumanMessage):
            if not is_user_question(msg):
                steps.append({
                    "type": "validate",
                    "agent": "validator",
                    "tool": "",
                    "content": _extract_text(msg.content),
                })
            continue

        agent_name = getattr(msg, "name", "") or ""

        if isinstance(msg, AIMessage) and msg.tool_calls:
            last_ai_agent = agent_name
            for call in msg.tool_calls:
                steps.append({
                    "type": "tool_call",
                    "tool": call.get("name", ""),
                    "agent": agent_name,
                    "content": str(call.get("args", "")),
                })
        elif isinstance(msg, ToolMessage):
            # ToolMessage.name = tên tool (không phải agent) — dùng last_ai_agent
            steps.append({
                "type": "observation",
                "tool": getattr(msg, "name", "") or "",
                "agent": last_ai_agent,
                "content": str(msg.content),
            })
        elif isinstance(msg, AIMessage):
            last_ai_agent = agent_name
            steps.append({
                "type": "reason",
                "tool": "",
                "agent": agent_name,
                "content": str(msg.content),
            })

    return steps


class _ThinkingTagStripper:
    """Strip <thinking> and </thinking> tags across streamed chunks (case-insensitive)."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, text: str) -> str:
        cleaned = _THINK_TAG_RE.sub("", self._buf + text)
        cut = len(cleaned)
        lt = cleaned.rfind("<", max(0, len(cleaned) - _MAX_TAG_LEN + 1))
        if lt != -1:
            tail = cleaned[lt:].lower()
            if "<thinking>".startswith(tail) or "</thinking>".startswith(tail):
                cut = lt
        self._buf = cleaned[cut:]
        return cleaned[:cut]

    def flush(self) -> str:
        out, self._buf = _THINK_TAG_RE.sub("", self._buf), ""
        return out


class ReActAgentEngine:
    """Supervisor multi-agent engine với MemorySaver cho trong-phiên memory.

    Khởi tạo qua async factory ``await ReActAgentEngine.create(retriever)``
    để load đầy đủ tools (kể cả MCP nếu khả dụng).

    Engine dùng ``RagClient`` gọi HTTP tới ``rag_service``.
    """

    def __init__(self, retriever: Optional[RagClient] = None, agent_tools=None):
        if agent_tools is None:
            raise ValueError(
                "agent_tools is required; use `await ReActAgentEngine.create()` instead."
            )
        self.retriever = retriever if retriever is not None else RagClient()
        self.agent_tools = agent_tools
        checkpointer = MemorySaver()
        self.graph = build_supervisor_graph(self.agent_tools, checkpointer=checkpointer)

        _log.info(
            "Agent engine initialized (provider=%s | model=%s | memory=MemorySaver | tools=%s)",
            llm_settings.PROVIDER,
            llm_settings.MODEL,
            [t.name for tools in self.agent_tools.values() for t in tools],
        )

    @classmethod
    async def create(cls, retriever: Optional[RagClient] = None) -> "ReActAgentEngine":
        """Async factory — dùng từ FastAPI lifespan để load MCP tools đúng cách.

        Ví dụ:
            agent_engine = await ReActAgentEngine.create(retriever=retriever)
        """
        if retriever is None:
            retriever = RagClient()

        agent_tools = await build_agent_tools_async(retriever)
        return cls(retriever=retriever, agent_tools=agent_tools)

    # ─────────────────────────────────────────────────────────────────────────
    # run() — non-stream, trả (answer, steps, time_response)
    # Backend strip thinking + status vì UI chỉ nhận string cuối.
    # ─────────────────────────────────────────────────────────────────────────
    async def run(
        self,
        question: str,
        thread_id: str = "default",
        include_steps: bool = False,
        user_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> tuple[str, list, list, float, Optional[str]]:
        """Run a single turn and return (answer, api_steps, all_steps, time_response).

        Returns:
            answer:        Final answer string (thinking and status markers stripped).
            api_steps:     Steps list returned to API caller (only when include_steps=True).
            all_steps:     Full steps list (always built, used for DB persistence).
            time_response: Elapsed time in seconds (float, 3 decimals).
        """
        if not question or not question.strip():
            raise ValueError("question must be non-empty")

        config, effective_trace_id = build_langfuse_config(thread_id, user_id=user_id, trace_id=trace_id)
        t0 = time.perf_counter()
        result = await self.graph.ainvoke(_initial_state(question), config=config)
        time_response = round(time.perf_counter() - t0, 3)
        msgs = result["messages"]

        # all_steps luôn được build (lưu DB); api_steps chỉ trả khi include_steps=True
        all_steps = _build_steps_for_turn(msgs)
        api_steps = all_steps if include_steps else []
        return (_final_answer(msgs), api_steps, all_steps, time_response, effective_trace_id)

    # ─────────────────────────────────────────────────────────────────────────
    # stream() — SSE.
    # Kiến trúc (xác nhận qua log): supervisor KHÔNG stream câu trả lời cuối —
    # nó chỉ reasoning + handoff. Câu trả lời thật là message cuối cùng trong
    # graph state (giống run()). Vì vậy:
    #   - Mọi text model stream → event "thinking" (hiển thị reasoning live)
    #   - Kết thúc → trích câu trả lời cuối từ state → event "token" + "done"
    # ─────────────────────────────────────────────────────────────────────────
    async def stream(
        self,
        question: str,
        thread_id: str = "default",
        include_steps: bool = False,
        user_id: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> AsyncGenerator[dict, None]:
        """Yield structured event dicts for SSE streaming.

        Event types:
        - ``thinking``  : reasoning live (supervisor + sub-agents)
        - ``token``     : câu trả lời cuối (trích từ state khi kết thúc)
        - ``step``      : tool call / result (khi include_steps=True)
        - ``done``      : {"answer": str, "time_response": float, "_all_steps": list}
        - ``error``     : {"detail": str}
        """
        if not question or not question.strip():
            yield {"type": "error", "detail": "question must be non-empty"}
            return

        config, effective_trace_id = build_langfuse_config(thread_id, user_id=user_id, trace_id=trace_id)
        t0 = time.perf_counter()

        strippers: dict[str, _ThinkingTagStripper] = {}

        try:
            async for event in self.graph.astream_events(
                _initial_state(question), config=config, version="v2",
            ):
                kind          = event.get("event", "")
                name          = event.get("name", "")
                metadata      = event.get("metadata", {})
                checkpoint_ns = metadata.get("checkpoint_ns", "")
                node          = metadata.get("langgraph_node", "")

                is_supervisor = checkpoint_ns.startswith("supervisor:")

                # ── Step trace (tool calls) — chỉ của sub-agents ──────────
                if kind == "on_tool_start" and include_steps and not is_supervisor:
                    tool_input = event.get("data", {}).get("input", {})
                    yield {
                        "type": "step",
                        "status": "tool_start",
                        "agent": name,
                        "tool": name,
                        "content": json.dumps(tool_input, ensure_ascii=False),
                    }

                elif kind == "on_tool_end" and include_steps and not is_supervisor:
                    output = event.get("data", {}).get("output", "")
                    yield {
                        "type": "step",
                        "status": "tool_end",
                        "agent": name,
                        "tool": name,
                        "content": str(output)[:500] if output else "",
                    }

                # ── Reasoning streaming → thinking ────────────────────────
                elif kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    if not (chunk and hasattr(chunk, "content")):
                        continue
                    if getattr(chunk, "tool_calls", None) or getattr(chunk, "tool_call_chunks", None):
                        continue

                    text = _extract_text(chunk.content)
                    if not text:
                        continue

                    stripper = strippers.setdefault(checkpoint_ns, _ThinkingTagStripper())
                    clean = _STATUS_RE.sub("", stripper.feed(text))
                    if clean.strip():
                        agent = "supervisor" if is_supervisor else (node or "agent")
                        yield {"type": "thinking", "content": clean, "agent": agent}

            # Flush buffer còn sót
            for stripper in strippers.values():
                clean = _STATUS_RE.sub("", stripper.flush())
                if clean.strip():
                    yield {"type": "thinking", "content": clean, "agent": "agent"}

            # ── Câu trả lời cuối lấy từ graph state (giống run()) ─────────
            all_msgs = self.graph.get_state(config).values.get("messages", [])
            final_answer = _final_answer(all_msgs)
            if final_answer:
                yield {"type": "token", "content": final_answer, "agent": "supervisor"}

            # Build steps chỉ cho turn hiện tại (độc lập với include_steps)
            all_steps = _build_steps_for_turn(all_msgs)

            yield {
                "type": "done",
                "answer": final_answer,
                "time_response": round(time.perf_counter() - t0, 3),
                "trace_id": effective_trace_id,
                "_all_steps": all_steps,   # internal field — API layer pops before SSE
            }

        except Exception as exc:
            _log.exception("stream() error | thread_id=%s", thread_id)
            yield {"type": "error", "detail": str(exc)}
