"""
Camada de persistência com SQLAlchemy 2.0.

Define os modelos de banco (tabelas) e repositórios para
armazenar candles, snapshots, trades e métricas.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


# ── Base ORM ─────────────────────────────────────────────────────


class Base(DeclarativeBase):
    pass


# ── Modelos de Tabela ────────────────────────────────────────────


class CandleRow(Base):
    """Candle OHLCV persistido."""

    __tablename__ = "candles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_id: Mapped[str] = mapped_column(String(128), index=True)
    token_id: Mapped[str] = mapped_column(String(128), index=True)
    interval: Mapped[str] = mapped_column(String(8), index=True)  # 1m, 5m, 1h
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float, default=0.0)
    trade_count: Mapped[int] = mapped_column(Integer, default=0)


class OrderBookRow(Base):
    """Snapshot de orderbook (L1-L5)."""

    __tablename__ = "orderbook_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_id: Mapped[str] = mapped_column(String(128), index=True)
    token_id: Mapped[str] = mapped_column(String(128), index=True)
    outcome: Mapped[str] = mapped_column(String(8))
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    best_bid: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    best_ask: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mid_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    spread: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    bid_depth_5: Mapped[float] = mapped_column(Float, default=0.0)  # soma size dos 5 melhores bids
    ask_depth_5: Mapped[float] = mapped_column(Float, default=0.0)
    # Níveis L1-L5 como JSON string para flexibilidade
    bids_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    asks_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class TradeRow(Base):
    """Trade executado pelo bot."""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trade_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    order_id: Mapped[str] = mapped_column(String(128), index=True)
    market_id: Mapped[str] = mapped_column(String(128), index=True)
    token_id: Mapped[str] = mapped_column(String(128))
    outcome: Mapped[str] = mapped_column(String(8))
    side: Mapped[str] = mapped_column(String(8))
    price: Mapped[float] = mapped_column(Float)
    size: Mapped[float] = mapped_column(Float)
    fee: Mapped[float] = mapped_column(Float, default=0.0)
    strategy: Mapped[str] = mapped_column(String(64), default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)


class MetricRow(Base):
    """Métricas de performance (P&L, drawdown, etc.)."""

    __tablename__ = "metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    metric_name: Mapped[str] = mapped_column(String(64), index=True)
    value: Mapped[float] = mapped_column(Float)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


# ── Database Manager ─────────────────────────────────────────────


class Database:
    """
    Gerencia conexão ao banco e operações CRUD.

    Uso:
        db = Database()
        await db.init()
        async with db.session() as s:
            await db.save_candle(s, candle_row)
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._engine = create_async_engine(
            self.settings.database_url,
            echo=False,
            pool_pre_ping=True,
        )
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    async def init(self) -> None:
        """Cria tabelas se não existirem."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Banco de dados inicializado: %s", self.settings.database_url)

    def session(self) -> AsyncSession:
        """Retorna nova sessão async."""
        return self._session_factory()

    async def close(self) -> None:
        """Fecha o engine."""
        await self._engine.dispose()

    # ── Candles ──────────────────────────────────────────────────

    async def save_candle(self, session: AsyncSession, candle: CandleRow) -> None:
        session.add(candle)
        await session.commit()

    async def save_candles_batch(
        self, session: AsyncSession, candles: list[CandleRow]
    ) -> None:
        session.add_all(candles)
        await session.commit()

    async def get_candles(
        self,
        session: AsyncSession,
        token_id: str,
        interval: str = "1m",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> list[CandleRow]:
        stmt = (
            select(CandleRow)
            .where(CandleRow.token_id == token_id)
            .where(CandleRow.interval == interval)
        )
        if start:
            stmt = stmt.where(CandleRow.timestamp >= start)
        if end:
            stmt = stmt.where(CandleRow.timestamp <= end)
        stmt = stmt.order_by(CandleRow.timestamp.desc()).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    # ── Orderbook Snapshots ──────────────────────────────────────

    async def save_orderbook_snapshot(
        self, session: AsyncSession, snapshot: OrderBookRow
    ) -> None:
        session.add(snapshot)
        await session.commit()

    async def get_orderbook_history(
        self,
        session: AsyncSession,
        token_id: str,
        limit: int = 100,
    ) -> list[OrderBookRow]:
        stmt = (
            select(OrderBookRow)
            .where(OrderBookRow.token_id == token_id)
            .order_by(OrderBookRow.timestamp.desc())
            .limit(limit)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    # ── Trades ───────────────────────────────────────────────────

    async def save_trade(self, session: AsyncSession, trade: TradeRow) -> None:
        session.add(trade)
        await session.commit()

    async def get_trades(
        self,
        session: AsyncSession,
        market_id: Optional[str] = None,
        strategy: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 500,
    ) -> list[TradeRow]:
        stmt = select(TradeRow)
        if market_id:
            stmt = stmt.where(TradeRow.market_id == market_id)
        if strategy:
            stmt = stmt.where(TradeRow.strategy == strategy)
        if start:
            stmt = stmt.where(TradeRow.timestamp >= start)
        if end:
            stmt = stmt.where(TradeRow.timestamp <= end)
        stmt = stmt.order_by(TradeRow.timestamp.desc()).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    # ── Metrics ──────────────────────────────────────────────────

    async def save_metric(self, session: AsyncSession, metric: MetricRow) -> None:
        session.add(metric)
        await session.commit()

    async def get_metrics(
        self,
        session: AsyncSession,
        metric_name: str,
        start: Optional[datetime] = None,
        limit: int = 1000,
    ) -> list[MetricRow]:
        stmt = select(MetricRow).where(MetricRow.metric_name == metric_name)
        if start:
            stmt = stmt.where(MetricRow.timestamp >= start)
        stmt = stmt.order_by(MetricRow.timestamp.desc()).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())
