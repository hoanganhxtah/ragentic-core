"""Centralized environment-backed settings for ``agent_service``."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config.env.langfuse_config import LangfuseSettings


def _env_config(prefix: str = "") -> SettingsConfigDict:
    return SettingsConfigDict(
        env_prefix=prefix,
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


class ApplicationSettings(BaseSettings):
    APP_NAME: str = "Super-RAgentic Bot"
    APP_VERSION: str = "0.1.0"
    APP_SUMMARY: str = "Multi-Agentic AI Assistant API"
    APP_DESCRIPTION: str = "A production-ready Agent API supporting multi-agent"

    model_config = _env_config("APP_")


class ServerSettings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8001
    RELOAD: bool = True
    CONTEXT_PATH: str = "/api/v1"

    model_config = _env_config("SERVER_")


class LLMSettings(BaseSettings):
    PROVIDER: str = "gemini"
    MODEL: str = "gemini-2.0-flash-lite"
    TEMPERATURE: float = 0.1
    MAX_TOKENS: int = 2048
    BASE_URL: str | None = None
    API_KEY: str | None = None

    model_config = _env_config("LLM_")


class APIKeySettings(BaseSettings):
    GEMINI_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    AWS_ACCESS_KEY_ID: str | None = None
    AWS_SECRET_ACCESS_KEY: str | None = None
    AWS_SESSION_TOKEN: str | None = None
    AWS_REGION: str = "us-east-1"
    CODEX_ACCESS_TOKEN: str | None = None
    CODEX_ACCOUNT_ID: str | None = None
    CODEX_AUTH_FILE: str | None = None

    model_config = _env_config()


class WebSearchSettings(BaseSettings):
    MAX_RESULTS: int = 5
    MAX_RETRIES: int = 2
    RETRY_BACKOFF_SECONDS: float = 1.0
    TAVILY_API_KEY: str | None = None

    model_config = _env_config("WEB_SEARCH_")


class AgentSettings(BaseSettings):
    RETRY_BUDGET: int = 1
    WEB_SCORE_THRESHOLD: float = 0.5

    model_config = _env_config("AGENT_")


class RAGClientSettings(BaseSettings):
    SERVICE_URL: str = "http://localhost:8002"
    CONTEXT_PATH: str = "/api/v1"
    TIMEOUT: float = 10.0
    MAX_RETRIES: int = 1

    model_config = _env_config("RAG_CLIENT_")

    @property
    def retrieve_url(self) -> str:
        base = self.SERVICE_URL.rstrip("/")
        path = self.CONTEXT_PATH.strip("/")
        return f"{base}/{path}/retrieve" if path else f"{base}/retrieve"

    @property
    def stats_url(self) -> str:
        base = self.SERVICE_URL.rstrip("/")
        path = self.CONTEXT_PATH.strip("/")
        return f"{base}/{path}/stats" if path else f"{base}/stats"


# ---------------------------------------------------------------------------
# Singleton instances — import these directly wherever needed
# ---------------------------------------------------------------------------

app_settings = ApplicationSettings()
server_settings = ServerSettings()
llm_settings = LLMSettings()
api_key_settings = APIKeySettings()
web_search_settings = WebSearchSettings()
agent_settings = AgentSettings()
rag_client_settings = RAGClientSettings()
langfuse_settings = LangfuseSettings()
