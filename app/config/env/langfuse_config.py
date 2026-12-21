"""Langfuse tracing configuration and lightweight LangGraph helpers."""

from __future__ import annotations

import logging
from typing import Optional

from pydantic_settings import BaseSettings

_log = logging.getLogger(__name__)
_client = None


class LangfuseSettings(BaseSettings):
    """Langfuse credentials and toggle (reads LANGFUSE_* from .env)."""

    ENABLED: bool = False
    PUBLIC_KEY: str = ""
    SECRET_KEY: str = ""
    HOST: str = "https://cloud.langfuse.com"

    class Config:
        env_prefix = "LANGFUSE_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"

    @property
    def is_ready(self) -> bool:
        return self.ENABLED and bool(self.PUBLIC_KEY) and bool(self.SECRET_KEY)


def init_langfuse(settings: LangfuseSettings) -> None:
    """Initialize global Langfuse client if enabled and keys are configured."""
    global _client
    if not settings.ENABLED:
        _log.info("Langfuse tracing disabled (LANGFUSE_ENABLED=false)")
        return
    if not settings.is_ready:
        _log.warning("Langfuse enabled but missing PUBLIC_KEY/SECRET_KEY — tracing skipped")
        return
    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.PUBLIC_KEY,
            secret_key=settings.SECRET_KEY,
            host=settings.HOST,
        )
        _log.info("Langfuse tracing ready (host=%s)", settings.HOST)
    except Exception as exc:
        _client = None
        _log.warning("Failed to initialize Langfuse (%s) — tracing skipped", exc)


def flush_langfuse() -> None:
    """Flush buffered traces on shutdown (best-effort)."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as exc:
        _log.warning("Langfuse flush failed: %s", exc)


def build_langfuse_config(
    thread_id: str,
    user_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> tuple[dict, Optional[str]]:
    """Build LangGraph runnable config with optional Langfuse callback.

    Returns ``(config, effective_trace_id)``. When Langfuse is inactive,
    returns the plain thread config and ``None``.
    """
    config: dict = {"configurable": {"thread_id": thread_id}}
    if _client is None:
        return config, None

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        effective_trace_id = trace_id or Langfuse.create_trace_id()
        handler = CallbackHandler(trace_context={"trace_id": effective_trace_id})
        metadata = {
            "langfuse_session_id": thread_id,
            "langfuse_trace_name": "agent_turn",
        }
        if user_id:
            metadata["langfuse_user_id"] = user_id

        config["callbacks"] = [handler]
        config["metadata"] = metadata
        return config, effective_trace_id
    except Exception as exc:
        _log.warning("Failed to build Langfuse callback (%s) — running untraced", exc)
        return config, None
