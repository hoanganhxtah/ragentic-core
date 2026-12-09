# Web Search Configuration
from pydantic_settings import BaseSettings


class WebSearchSettings(BaseSettings):
    """
    Web search provider configuration settings

    Attributes:
    -----------
    PROVIDER: str
        Web search provider name ("tavily" default | "duckduckgo" | "serpapi")
    MAX_RESULTS: int
        Maximum number of search results to return
    MAX_RETRIES: int
        Number of times to retry the search on transient/connection errors
    RETRY_BACKOFF_SECONDS: float
        Base seconds to wait between retries (multiplied by attempt number)
    HTTP_PROXY: str | None
        HTTP proxy URL (e.g. http://127.0.0.1:3128). Applied as HTTP_PROXY
        env var when the Tavily client is first created.
    HTTPS_PROXY: str | None
        HTTPS proxy URL (e.g. http://127.0.0.1:3128). Applied as HTTPS_PROXY
        env var when the Tavily client is first created.
    TAVILY_API_KEY: str | None
        Tavily API key (required when PROVIDER is "tavily")
    SERPAPI_API_KEY: str | None
        SerpAPI API key (required when PROVIDER is "serpapi")
    """

    PROVIDER: str = "tavily"
    MAX_RESULTS: int = 5
    MAX_RETRIES: int = 2
    RETRY_BACKOFF_SECONDS: float = 1.0
    HTTP_PROXY: str | None = None
    HTTPS_PROXY: str | None = None
    TAVILY_API_KEY: str | None = None
    SERPAPI_API_KEY: str | None = None

    class Config:
        env_prefix = "WEB_SEARCH_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"
