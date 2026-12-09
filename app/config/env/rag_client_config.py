# RAG Service client configuration
from pydantic_settings import BaseSettings


class RAGClientSettings(BaseSettings):
    """Cấu hình để ``app/`` gọi ``rag_service`` (HTTP client, không mở vector
    store nào trực tiếp — xem ``app/retrieval/remote.py``).

    Attributes:
    -----------
    SERVICE_URL: str
        Base URL của rag_service (không có context path).
    CONTEXT_PATH: str
        Prefix REST API của rag_service. Phải khớp RAG_SERVICE_CONTEXT_PATH.
    TIMEOUT: float
        Timeout mỗi request retrieve, tính bằng giây. Retrieval nằm trong vòng
        lặp của agent nên phải fail nhanh: LLM đang chờ, và người dùng đang chờ
        LLM.
    MAX_RETRIES: int
        Số lần thử lại khi lỗi network/5xx. Mặc định 1 — retry nhiều lần chỉ làm
        người dùng chờ lâu hơn trước khi nhận được thông báo lỗi.
    """

    SERVICE_URL: str = "http://localhost:8002"
    CONTEXT_PATH: str = "/api/v1"
    TIMEOUT: float = 10.0
    MAX_RETRIES: int = 1

    class Config:
        env_prefix = "RAG_CLIENT_"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"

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
