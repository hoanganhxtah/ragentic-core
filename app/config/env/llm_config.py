# LLM Configuration
from pydantic_settings import BaseSettings
from pydantic import Field


class LLMSettings(BaseSettings):
    """
    LLM provider configuration settings

    Attributes:
    -----------
    PROVIDER: str
        LLM provider name (gemini, openai, groq, anthropic)
    MODEL: str
        Model name to use for inference
    TEMPERATURE: float
        Sampling temperature for generation
    MAX_TOKENS: int
        Maximum number of tokens to generate
    BASE_URL: str | None
        Optional base URL for OpenAI-compatible endpoints (vLLM, TGI, etc.)
    API_KEY: str | None
        Generic LLM API key (alternative to provider-specific keys)
    """

    PROVIDER: str = "gemini"
    MODEL: str = "gemini-2.0-flash-lite"
    TEMPERATURE: float = 0.1
    MAX_TOKENS: int = 2048
    BASE_URL: str | None = None
    API_KEY: str | None = None

    class Config:
        env_prefix = "LLM_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


class APIKeySettings(BaseSettings):
    """
    Provider-specific API keys

    Attributes:
    -----------
    GEMINI_API_KEY: str | None
        Google Gemini API key
    OPENAI_API_KEY: str | None
        OpenAI API key (also used for GitHub Models, etc.)
    ANTHROPIC_API_KEY: str | None
        Anthropic Claude API key
    GROQ_API_KEY: str | None
        Groq API key
    AWS_ACCESS_KEY_ID: str | None
        AWS access key for Bedrock
    AWS_SECRET_ACCESS_KEY: str | None
        AWS secret key for Bedrock
    AWS_SESSION_TOKEN: str | None
        AWS session token (required when using temporary credentials / SSO)
    AWS_REGION: str
        AWS region where Bedrock is enabled (default: us-east-1)
    """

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

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"
