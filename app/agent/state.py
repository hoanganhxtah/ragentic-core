"""LangGraph state shared by supervisor, sub-agents and validator.

``AgentState`` is the internal graph state (TypedDict). The HTTP contract lives
in ``app/schemas/agent.py``.
"""

from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Grade = Literal["PASS", "FAIL", "AMBIGUOUS"]


class ValidatorOutput(BaseModel):
    """Structured output of the validator LLM (via ``with_structured_output``)."""

    grade: Grade = Field(
        description="PASS = liên quan và đủ thông tin; FAIL = không liên quan/không có thông tin; "
        "AMBIGUOUS = liên quan một phần, thiếu dữ kiện quan trọng hoặc không chắc chắn."
    )
    rewritten_query: Optional[str] = Field(
        default=None,
        description="Chỉ khi FAIL/AMBIGUOUS: câu truy vấn cải thiện để tra cứu lại. PASS thì để trống.",
    )
    reason: str = Field(default="", description="Lý do ngắn gọn cho grade.")


class AgentState(TypedDict):
    # Shared message channel — the reducer appends each node's new messages.
    messages: Annotated[list, add_messages]

    # Supervisor -> sub-agent handoffs this turn. Bounded by MAX_HOPS (graph.py).
    agent_hops: int

    # Retries consumed this turn after a FAIL/AMBIGUOUS grade. Bounded by RETRY_BUDGET.
    retry_count: int

    # The task the supervisor passed in its latest handoff (``task`` argument).
    # Sub-agents work on this, and the validator grades the result against it.
    task: Optional[str]
