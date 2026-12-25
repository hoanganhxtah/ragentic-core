"""HTTP client for ``rag_service`` (retrieve + stats)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from app.config.app_settings import rag_client_settings

_log = logging.getLogger(__name__)

# Sentinel: keep all hits without score filtering (serialized as 0.0 for rag_service).
NO_THRESHOLD: float = float("-inf")


@dataclass(frozen=True)
class RetrievedDoc:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: Optional[float] = None


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    documents: list[RetrievedDoc]
    raw_count: int
    best_score: Optional[float]
    threshold: float
    took_ms: float

    @property
    def is_empty(self) -> bool:
        return not self.documents


class RagClient:
    """Reusable HTTP client to ``rag_service``.

    Infrastructure failures return an empty ``RetrievalResult`` instead of
    raising so the agent loop can fall back (e.g., web search) without crashing.
    """

    def __init__(
        self,
        retrieve_url: Optional[str] = None,
        stats_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        self._retrieve_url = retrieve_url or rag_client_settings.retrieve_url
        self._stats_url = stats_url or rag_client_settings.stats_url
        self._timeout = timeout if timeout is not None else rag_client_settings.TIMEOUT
        self._max_retries = (
            max_retries if max_retries is not None else rag_client_settings.MAX_RETRIES
        )
        # trust_env=False prevents system proxies from blocking internal/loopback calls.
        self._client = httpx.Client(timeout=self._timeout, trust_env=False)
        _log.info(
            "RagClient ready (url=%s | timeout=%.1fs | retries=%d)",
            self._retrieve_url,
            self._timeout,
            self._max_retries,
        )

    def _post_retrieve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with retry on 5xx, timeout, and transport errors only."""
        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(self._retrieve_url, json=payload)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise
                last_error = exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc

            if attempt < self._max_retries:
                _log.warning(
                    "RagClient: attempt %d failed (%s) — retrying",
                    attempt + 1,
                    last_error,
                )
        raise last_error  # type: ignore[misc]

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> RetrievalResult:
        payload: dict[str, Any] = {"query": query}
        if top_k is not None:
            payload["top_k"] = top_k
        if score_threshold is not None:
            payload["score_threshold"] = (
                0.0 if score_threshold == NO_THRESHOLD else score_threshold
            )

        start = time.perf_counter()
        try:
            body = self._post_retrieve(payload)
        except Exception as exc:  # noqa: BLE001
            took_ms = round((time.perf_counter() - start) * 1000, 2)
            _log.warning(
                "RagClient: rag_service unreachable at %s (%s) — returning empty result.",
                self._retrieve_url,
                exc,
            )
            return RetrievalResult(
                query=query,
                documents=[],
                raw_count=0,
                best_score=None,
                threshold=score_threshold if score_threshold is not None else 0.0,
                took_ms=took_ms,
            )

        documents = [
            RetrievedDoc(
                content=item.get("content", ""),
                metadata=item.get("metadata") or {},
                score=item.get("score"),
            )
            for item in body.get("results", [])
        ]
        return RetrievalResult(
            query=body.get("query", query),
            documents=documents,
            raw_count=body.get("raw_count", len(documents)),
            best_score=body.get("best_score"),
            threshold=body.get("threshold", 0.0),
            took_ms=body.get("took_ms", round((time.perf_counter() - start) * 1000, 2)),
        )

    def stats(self) -> dict[str, Any]:
        """Fetch stats from ``rag_service``. Returns dict with ``error`` on failure."""
        try:
            response = self._client.get(self._stats_url)
            response.raise_for_status()
            return {**response.json(), "mode": "remote"}
        except Exception as exc:  # noqa: BLE001
            _log.warning("RagClient: failed to fetch stats: %s", exc)
            return {
                "mode": "remote",
                "error": str(exc),
                "service_url": self._stats_url,
            }

    def close(self) -> None:
        """Close underlying HTTP client pool."""
        self._client.close()
