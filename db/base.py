import logging
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

import config

logger = logging.getLogger(__name__)

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        if not config.DB_URL:
            raise RuntimeError(
                "DB_URL is not configured. Set it in .env or "
                "leave PostgreSQL features disabled."
            )
        _engine = create_async_engine(config.DB_URL, echo=False, pool_pre_ping=True)
    return _engine


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    factory = async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    from db import models  # noqa: F401 — ensure models are registered on Base
    async with get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("db: tables created / verified")
