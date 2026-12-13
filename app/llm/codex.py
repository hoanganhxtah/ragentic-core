"""Direct ChatGPT Codex Responses API adapter for LangChain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_openai import ChatOpenAI

DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
DEFAULT_CODEX_AUTH_FILE = Path.home() / ".codex" / "auth.json"


def load_codex_credentials(
    access_token: str | None = None,
    account_id: str | None = None,
    auth_file: str | Path | None = None,
) -> tuple[str, str]:
    """Return ``(access_token, account_id)`` from env args or ``~/.codex/auth.json``."""
    if (tok := (access_token or "").strip()) and (acc := (account_id or "").strip()):
        return tok, acc

    path = Path(auth_file).expanduser() if auth_file else DEFAULT_CODEX_AUTH_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Codex auth file not found at {path}. Run `codex login` or set CODEX_ACCESS_TOKEN & CODEX_ACCOUNT_ID."
        )

    tokens = (json.loads(path.read_text(encoding="utf-8")) or {}).get("tokens") or {}
    tok = str(tokens.get("access_token") or "").strip()
    acc = str(tokens.get("account_id") or "").strip()
    if not tok or not acc:
        raise ValueError(f"Invalid Codex auth.json at {path}: missing access_token or account_id.")
    return tok, acc


def _item_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c["text"]) for c in content if isinstance(c, dict) and c.get("text"))
    return ""


class ChatCodex(ChatOpenAI):
    """``ChatOpenAI`` adapted for ``chatgpt.com/backend-api/codex``."""

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        instructions = [str(payload["instructions"])] if payload.get("instructions") else []
        filtered: list[Any] = []

        for item in payload.get("input") or []:
            if isinstance(item, dict) and item.get("role") in ("system", "developer"):
                if text := _item_text(item.get("content")).strip():
                    instructions.append(text)
            else:
                filtered.append(item)

        payload["input"] = filtered or [{"role": "user", "content": ""}]
        payload["instructions"] = "\n\n".join(instructions).strip() or "You are a helpful assistant."
        payload["stream"] = True
        payload["store"] = False
        payload.pop("temperature", None)
        payload.pop("max_output_tokens", None)
        return payload
