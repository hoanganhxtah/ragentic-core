from typing import List, Optional

from pydantic import BaseModel, Field


class AgentStep(BaseModel):
    type: str
    tool: str = ""
    agent: str = ""
    content: str


class AgentRequest(BaseModel):
    question: str
    thread_id: str = "default"   # conversation ID — LangGraph dùng để load/save checkpoint
    user_id: Optional[str] = None
    channel: Optional[str] = None
    channel_id: Optional[str] = None
    session_id: Optional[str] = None
    include_steps: bool = False
    trace_id: Optional[str] = None   # optional custom Langfuse trace id


class AgentResponse(BaseModel):
    user_id: Optional[str] = None
    channel: Optional[str] = None
    channel_id: Optional[str] = None
    thread_id: Optional[str] = None
    session_id: Optional[str] = None
    answer: str
    steps: List[AgentStep] = Field(default_factory=list)
    trace_id: Optional[str] = None
