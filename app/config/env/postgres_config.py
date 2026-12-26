"""PostgreSQL settings and SQLAlchemy async engine lifecycle.

Prefix ``DB_POSTGRES_*`` matches DB-service convention.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

log = logging.getLogger(__name__)

_engine: Optional[AsyncEngine] = None
_async_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


class PostgresSettings(BaseSettings):
    DB_POSTGRES_URL: str | None = None
    DB_POSTGRES_HOST: str = "localhost"
    DB_POSTGRES_PORT: int = 5432
    DB_POSTGRES_DATABASE: str = "postgres"
    DB_POSTGRES_USERNAME: str = "postgres"
    DB_POSTGRES_PASSWORD: str = "postgres"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    def get_sqlalchemy_url(self) -> str:
        if self.DB_POSTGRES_URL and self.DB_POSTGRES_URL.startswith("postgresql"):
            if self.DB_POSTGRES_URL.startswith("postgresql+"):
                return self.DB_POSTGRES_URL
            return self.DB_POSTGRES_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
        return (
            f"postgresql+asyncpg://{self.DB_POSTGRES_USERNAME}"
            f":{self.DB_POSTGRES_PASSWORD}"
            f"@{self.DB_POSTGRES_HOST}:{self.DB_POSTGRES_PORT}/{self.DB_POSTGRES_DATABASE}"
        )


def get_async_session_factory() -> async_sessionmaker[AsyncSession]:
    if _async_session_factory is None:
        raise RuntimeError(
            "PostgreSQL session factory not initialized. Call init_postgres_pool() first."
        )
    return _async_session_factory


async def init_postgres_pool() -> AsyncEngine:
    """Create the shared SQLAlchemy async engine and verify connectivity."""
    global _engine, _async_session_factory

    settings = PostgresSettings()
    log.info(
        "Connecting to PostgreSQL at %s:%d/%s ...",
        settings.DB_POSTGRES_HOST,
        settings.DB_POSTGRES_PORT,
        settings.DB_POSTGRES_DATABASE,
    )

    engine = create_async_engine(
        settings.get_sqlalchemy_url(),
        pool_size=10,
        max_overflow=20,
    )
    try:
        async with engine.connect() as conn:
            version = await conn.scalar(text("SELECT version()"))
            log.info("Connected to PostgreSQL: %s", (version or "")[:60])
    except Exception:
        await engine.dispose()
        raise

    _engine = engine
    _async_session_factory = async_sessionmaker(engine, expire_on_commit=False)
    log.info("SQLAlchemy async session factory initialized")
    return engine


async def close_postgres_pool() -> None:
    """Dispose the shared SQLAlchemy engine on shutdown."""
    global _engine, _async_session_factory
    if _engine is not None:
        await _engine.dispose()
        log.info("PostgreSQL engine disposed.")
        _engine = None
        _async_session_factory = None
