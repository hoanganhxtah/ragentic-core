"""PostgreSQL settings — convention theo DB-service.

asyncpg pool + SQLAlchemy async engine + session factory.
Prefix DB_POSTGRES_* dùng chung với DB-service.
"""

import logging
from typing import Optional

import asyncpg
from asyncpg.pool import Pool
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

log = logging.getLogger(__name__)

pool: Optional[Pool] = None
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

    def get_asyncpg_dsn(self) -> str:
        if self.DB_POSTGRES_URL and self.DB_POSTGRES_URL.startswith("postgresql"):
            return self.DB_POSTGRES_URL
        return (
            f"postgresql://{self.DB_POSTGRES_USERNAME}:{self.DB_POSTGRES_PASSWORD}"
            f"@{self.DB_POSTGRES_HOST}:{self.DB_POSTGRES_PORT}/{self.DB_POSTGRES_DATABASE}"
        )

    def get_sqlalchemy_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.DB_POSTGRES_USERNAME}"
            f":{self.DB_POSTGRES_PASSWORD}"
            f"@{self.DB_POSTGRES_HOST}:{self.DB_POSTGRES_PORT}/{self.DB_POSTGRES_DATABASE}"
        )


def get_async_session_factory() -> async_sessionmaker[AsyncSession]:
    if _async_session_factory is None:
        raise RuntimeError("PostgreSQL session factory not initialized. Call init_postgres_pool() first.")
    return _async_session_factory


async def init_postgres_pool() -> Pool:
    global pool, _async_session_factory

    settings = PostgresSettings()
    log.info(
        "Connecting to PostgreSQL at %s:%d/%s ...",
        settings.DB_POSTGRES_HOST,
        settings.DB_POSTGRES_PORT,
        settings.DB_POSTGRES_DATABASE,
    )

    pool = await asyncpg.create_pool(
        host=settings.DB_POSTGRES_HOST,
        port=settings.DB_POSTGRES_PORT,
        database=settings.DB_POSTGRES_DATABASE,
        user=settings.DB_POSTGRES_USERNAME,
        password=settings.DB_POSTGRES_PASSWORD,
        min_size=2,
        max_size=10,
        command_timeout=60,
    )

    async with pool.acquire() as conn:
        version = await conn.fetchval("SELECT version()")
        log.info("Connected to PostgreSQL: %s", version[:60])

    # SQLAlchemy async engine dùng cho ORM (asyncpg driver)
    engine = create_async_engine(settings.get_sqlalchemy_url(), pool_size=10, max_overflow=20)
    _async_session_factory = async_sessionmaker(engine, expire_on_commit=False)
    log.info("SQLAlchemy async session factory initialized")

    return pool


async def close_postgres_pool() -> None:
    global pool
    if pool:
        await pool.close()
        log.info("PostgreSQL pool closed.")
        pool = None
