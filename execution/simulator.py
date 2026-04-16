"""
Simulador de execução para backtest.

Simula fills com profundidade de orderbook (slippage realista,
preenchimento parcial), especialmente para mercados de pouca liquidez.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from core.types import (
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    PriceLevel,
    Side,
)

logger = logging.getLogger(__name__)


@dataclass
class FillSimConfig:
    """Configuração do simulador de fills."""

    base_slippage_bps: int = 10      # Slippage base em bps
    partial_fill_prob: float = 0.1   # Probabilidade de fill parcial
    partial_fill_min: float = 0.3    # Mínimo fill se parcial (30%)
    fee_rate: float = 0.02           # Taxa (2%)
    use_book_depth: bool = True      # Simular com profundidade real


class ExecutionSimulator:
    """
    Simula execução contra um orderbook para backtest realista.

    Se use_book_depth=True: caminha pelos níveis do book para calcular
    preço médio de execução (slippage realista).
    Se False: aplica slippage fixo (mais rápido).
    """

    def __init__(self, config: Optional[FillSimConfig] = None) -> None:
        self.config = config or FillSimConfig()

    def simulate_fill(
        self,
        request: OrderRequest,
        book: Optional[OrderBookSnapshot] = None,
    ) -> OrderResult:
        """
        Simula execução de uma ordem contra o orderbook.

        Args:
            request: Ordem a executar.
            book: Snapshot do orderbook (opcional para fill simples).

        Returns:
            OrderResult simulado com preço e tamanho de fill.
        """
        from datetime import datetime

        if self.config.use_book_depth and book:
            return self._fill_with_book(request, book)
        return self._fill_simple(request)

    def _fill_with_book(
        self,
        request: OrderRequest,
        book: OrderBookSnapshot,
    ) -> OrderResult:
        """
        Simula fill caminhando pelos níveis do orderbook.

        Para BUY: consome asks do melhor ao pior
        Para SELL: consome bids do melhor ao pior
        """
        from datetime import datetime

        levels = book.asks if request.side == Side.BUY else book.bids
        if not levels:
            return OrderResult(
                order_id=f"sim_nofill",
                status=OrderStatus.REJECTED,
                timestamp=datetime.utcnow(),
                error="No liquidity on book",
            )

        remaining = request.size
        total_cost = 0.0
        filled = 0.0

        for level in levels:
            if remaining <= 0:
                break

            # Verifica slippage máximo
            if request.side == Side.BUY and level.price > request.price * (1 + request.max_slippage_bps / 10_000):
                break
            if request.side == Side.SELL and level.price < request.price * (1 - request.max_slippage_bps / 10_000):
                break

            fill_at_level = min(remaining, level.size)
            total_cost += fill_at_level * level.price
            filled += fill_at_level
            remaining -= fill_at_level

        if filled <= 0:
            return OrderResult(
                order_id=f"sim_nofill",
                status=OrderStatus.REJECTED,
                timestamp=datetime.utcnow(),
                error="Price outside slippage tolerance",
            )

        avg_price = total_cost / filled if filled > 0 else 0.0

        status = OrderStatus.FILLED if remaining <= 0 else OrderStatus.PARTIALLY_FILLED

        return OrderResult(
            order_id=f"sim_book_{id(request)}",
            status=status,
            filled_size=round(filled, 4),
            filled_price=round(avg_price, 6),
            remaining_size=round(remaining, 4),
            timestamp=datetime.utcnow(),
        )

    def _fill_simple(self, request: OrderRequest) -> OrderResult:
        """Fill simples com slippage fixo."""
        from datetime import datetime

        slip = request.price * self.config.base_slippage_bps / 10_000
        if request.side == Side.BUY:
            fill_price = request.price + slip
        else:
            fill_price = request.price - slip
        fill_price = max(0.001, min(0.999, fill_price))

        return OrderResult(
            order_id=f"sim_{id(request)}",
            status=OrderStatus.FILLED,
            filled_size=request.size,
            filled_price=round(fill_price, 6),
            remaining_size=0.0,
            timestamp=datetime.utcnow(),
        )

    def estimate_slippage(
        self,
        side: Side,
        size: float,
        book: OrderBookSnapshot,
    ) -> float:
        """
        Estima slippage para um tamanho de ordem.

        Retorna slippage em bps relativo ao mid price.
        """
        mid = book.mid_price
        if not mid or mid <= 0:
            return 0.0

        levels = book.asks if side == Side.BUY else book.bids
        remaining = size
        total_cost = 0.0
        filled = 0.0

        for level in levels:
            if remaining <= 0:
                break
            f = min(remaining, level.size)
            total_cost += f * level.price
            filled += f
            remaining -= f

        if filled <= 0:
            return float("inf")

        avg_price = total_cost / filled
        slippage = abs(avg_price - mid) / mid * 10_000
        return round(slippage, 1)
