# Agent orchestration configuration
from pydantic_settings import BaseSettings


class AgentSettings(BaseSettings):
    """
    Agent orchestration configuration settings.

    Reads environment variables with the ``AGENT_`` prefix from ``.env``.

    Attributes:
    -----------
    RETRY_BUDGET: int
        Maximum number of retry attempts allowed per turn when the Validator
        grades a result as FAIL or AMBIGUOUS. Keeps the graph bounded.
        Default 1 (range 1..2 per design). Override via ``AGENT_RETRY_BUDGET``.
    WEB_SCORE_THRESHOLD: float
        Minimum Tavily relevance score (0..1) a web result must have to be
        kept before being passed to the Validator. Results without a score
        field are always kept. Default 0.5. Override via
        ``AGENT_WEB_SCORE_THRESHOLD``.
    """

    RETRY_BUDGET: int = 1
    WEB_SCORE_THRESHOLD: float = 0.5

    class Config:
        env_prefix = "AGENT_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"
