"""Validator factory.

The validator grades a sub-agent's result against the task it was given. It is a
single LLM call with structured output (no agent loop, no tools, no text
parsing): the model returns a ``ValidatorOutput`` directly.
"""

from __future__ import annotations

from app.agent.state import ValidatorOutput
from app.llm.llm_factory import get_chat_model


def create_validator():
    """Return a runnable: list[BaseMessage] -> ValidatorOutput | None."""
    return get_chat_model().with_structured_output(ValidatorOutput)
