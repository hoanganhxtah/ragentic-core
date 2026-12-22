"""Repository cho bảng chat_messages — convention theo DB-service."""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config.env.postgres_config import get_async_session_factory
from app.entity.postgres_models import ChatMessage

_log = logging.getLogger(__name__)


class ChatMessageRepository:

    async def save_turn_with_steps(
        self,
        thread_id: str,
        question: str,
        answer: str,
        steps: List[Dict[str, Any]],
        time_response: float,
    ) -> None:
        """Lưu toàn bộ 1 turn trong 1 transaction:
        user message + tất cả agent steps (reasoning/tool_call/observation) + final assistant answer.

        Args:
            thread_id:     Session ID.
            question:      Câu hỏi gốc của user.
            answer:        Câu trả lời cuối của supervisor.
            steps:         List steps từ engine.run() — mỗi phần tử có:
                           {type, tool, agent, content}
            time_response: Thời gian xử lý toàn bộ turn (giây).
        """
        try:
            session_factory: async_sessionmaker[AsyncSession] = get_async_session_factory()
            async with session_factory() as session:
                now = datetime.now(timezone.utc)

                # 1. User message
                session.add(ChatMessage(
                    thread_id=thread_id,
                    role="user",
                    content=question,
                    created_at=now,
                    updated_at=now,
                ))

                # 2. Agent steps — reasoning, tool_call, observation
                # step.type: "reason" | "tool_call" | "observation" (từ engine.run())
                _STEP_TYPE_MAP = {
                    "reason":      "reasoning",
                    "tool_call":   "tool_call",
                    "observation": "observation",
                }
                for step in steps:
                    raw_type  = step.get("type", "")
                    tool      = step.get("tool", "") or None
                    content   = step.get("content", "")
                    agent     = step.get("agent", "") or None
                    if not content:
                        continue
                    session.add(ChatMessage(
                        thread_id=thread_id,
                        role="agent_step",
                        content=content,
                        agent=agent,
                        step_type=_STEP_TYPE_MAP.get(raw_type, raw_type) or None,
                        tool_name=tool,
                        created_at=now,
                        updated_at=now,
                    ))

                # 3. Final assistant answer
                session.add(ChatMessage(
                    thread_id=thread_id,
                    role="assistant",
                    content=answer,
                    agent="supervisor",
                    time_response=time_response,
                    created_at=now,
                    updated_at=now,
                ))

                await session.commit()
                _log.debug(
                    "Saved turn | thread_id=%s | steps=%d",
                    thread_id, len(steps),
                )
        except Exception as e:
            _log.error("Error saving turn with steps | thread_id=%s: %s", thread_id, e, exc_info=True)
            raise
