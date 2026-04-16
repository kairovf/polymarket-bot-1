"""
Tipos compartilhados do sistema Polymarket Bot.

Define as estruturas de dados fundamentais usadas por todos os módulos:
sinais, estados de mercado, ordens, snapshots de orderbook, etc.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────


class Side(str, Enum):
    """Lado da operação."""
    BUY = "buy"
    SELL = "sell"


class Outcome(str, Enum):
    """Outcome de um mercado binário."""
    YES = "YES"
    NO = "NO"


class OrderStatus(str, Enum):
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"


class SignalType(str, Enum):
    """Tipo de sinal gerado por uma estratégia."""
    MARKET_MAKING = "market_making"
    ORDER_FLOW = "order_flow"
    ARBITRAGE = "arbitrage"
    VALUE_BET = "value_bet"
    LLM_SIGNAL = "llm_signal"


# ── Orderbook ────────────────────────────────────────────────────


class PriceLevel(BaseModel):
    """Um nível de preço no orderbook."""
    price: float = Field(ge=0, le=1, description="Preço (0-1 para mercados binários)")
    size: float = Field(ge=0, description="Tamanho em USDC")


class OrderBookSnapshot(BaseModel):
    """Snapshot do orderbook em um instante."""
    market_id: str
    token_id: str
    outcome: Outcome
    timestamp: datetime
    bids: list[PriceLevel] = Field(default_factory=list, description="Bids (L1-L5+)")
    asks: list[PriceLevel] = Field(default_factory=list, description="Asks (L1-L5+)")

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0].price if self.asks else None

    @property
    def mid_price(self) -> Optional[float]:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None

    @property
    def spread_bps(self) -> Optional[float]:
        """Spread em basis points relativo ao mid price."""
        mid = self.mid_price
        sprd = self.spread
        if mid and mid > 0 and sprd is not None:
            return (sprd / mid) * 10_000
        return None


# ── Market State ─────────────────────────────────────────────────


class MarketInfo(BaseModel):
    """Metadados de um mercado Polymarket."""
    market_id: str
    condition_id: str
    question: str
    description: str = ""
    category: str = ""
    end_date: Optional[datetime] = None
    token_ids: dict[Outcome, str] = Field(default_factory=dict)
    active: bool = True
    volume_24h: float = 0.0
    liquidity: float = 0.0


class MarketState(BaseModel):
    """
    Estado completo de um mercado em um instante.

    Agrega orderbook, preços, volume e features pré-computadas.
    Passado para as estratégias como input principal.
    """
    info: MarketInfo
    timestamp: datetime
    books: dict[Outcome, OrderBookSnapshot] = Field(default_factory=dict)

    # Preços consolidados
    yes_price: Optional[float] = None
    no_price: Optional[float] = None

    # Volume recente
    volume_1m: float = 0.0
    volume_5m: float = 0.0
    volume_1h: float = 0.0

    # Features pré-computadas (populadas por core/features.py)
    features: dict[str, float] = Field(default_factory=dict)

    @property
    def implied_prob(self) -> Optional[float]:
        """Probabilidade implícita de YES baseada no mid price."""
        yes_book = self.books.get(Outcome.YES)
        if yes_book and yes_book.mid_price is not None:
            return yes_book.mid_price
        return self.yes_price

    @property
    def arb_gap(self) -> Optional[float]:
        """
        Diferença YES + NO - 1.
        Se > 0: overpriced (possível vender ambos).
        Se < 0: underpriced (possível comprar ambos).
        """
        if self.yes_price is not None and self.no_price is not None:
            return self.yes_price + self.no_price - 1.0
        return None


# ── Signals ──────────────────────────────────────────────────────


class Signal(BaseModel):
    """
    Sinal gerado por uma estratégia.

    Representa uma intenção de operação que será filtrada pelo risk
    manager e convertida em ordem pelo execution engine.
    """
    strategy: str = Field(description="Nome da estratégia que gerou o sinal")
    signal_type: SignalType
    market_id: str
    token_id: str
    outcome: Outcome
    side: Side
    price: float = Field(ge=0, le=1, description="Preço-alvo")
    size: float = Field(gt=0, description="Tamanho desejado em USDC")
    confidence: float = Field(ge=0, le=1, description="Confiança do sinal (0-1)")
    edge: float = Field(default=0.0, description="Edge estimado (prob_modelo - preço)")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    ttl_seconds: int = Field(default=120, description="Time-to-live do sinal")
    metadata: dict = Field(default_factory=dict, description="Dados extras da estratégia")


# ── Orders ───────────────────────────────────────────────────────


class OrderRequest(BaseModel):
    """Pedido de ordem a ser enviado ao CLOB."""
    signal: Signal
    market_id: str
    token_id: str
    side: Side
    price: float
    size: float
    max_slippage_bps: int = 50
    order_type: str = "GTC"  # Good Till Cancel


class OrderResult(BaseModel):
    """Resultado de uma ordem enviada."""
    order_id: str
    status: OrderStatus
    filled_size: float = 0.0
    filled_price: float = 0.0
    remaining_size: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    error: Optional[str] = None


# ── Candle ───────────────────────────────────────────────────────


class Candle(BaseModel):
    """Candle OHLCV."""
    market_id: str
    token_id: str
    interval: str  # "1m", "5m", "1h"
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    trade_count: int = 0


# ── Position ─────────────────────────────────────────────────────


class Position(BaseModel):
    """Posição aberta em um mercado."""
    market_id: str
    token_id: str
    outcome: Outcome
    side: Side
    size: float = 0.0
    avg_entry_price: float = 0.0
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0

    @property
    def market_value(self) -> float:
        return self.size * self.current_price

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl


# ── Trade ────────────────────────────────────────────────────────


class Trade(BaseModel):
    """Trade executado."""
    trade_id: str
    order_id: str
    market_id: str
    token_id: str
    outcome: Outcome
    side: Side
    price: float
    size: float
    fee: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    strategy: str = ""
