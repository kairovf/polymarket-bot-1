"""
Motor de Execução de Ordens.

Recebe OrderRequests do RiskManager e os executa no CLOB:
- Envia ordens limit/market
- Gerencia ordens abertas (timeout, cancelamento)
- Trata fills parciais e reenvio
- Respeita slippage máximo
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from config.settings import Settings, TradingMode, get_settings
from core.types import (
    OrderRequest,
    OrderResult,
    OrderStatus,
    Side,
    Trade,
)
from data.clob_client import PolymarketCLOB

logger = logging.getLogger(__name__)


class OrderManager:
    """
    Gerencia o ciclo de vida das ordens.

    Responsabilidades:
    - Enviar ordens ao CLOB (modo LIVE) ou simular (PAPER)
    - Rastrear ordens abertas
    - Cancelar ordens expiradas
    - Registrar trades executados
    """

    def __init__(
        self,
        clob: PolymarketCLOB,
        settings: Optional[Settings] = None,
    ) -> None:
        self.clob = clob
        self.settings = settings or get_settings()
        self._open_orders: dict[str, _TrackedOrder] = {}
        self._trades: list[Trade] = []
        self._order_counter: int = 0

    async def execute(self, request: OrderRequest) -> OrderResult:
        """
        Executa um OrderRequest.

        Em modo LIVE: envia ao CLOB.
        Em modo PAPER/BACKTEST: simula fill instantâneo.
        """
        if self.settings.trading_mode == TradingMode.LIVE:
            return await self._execute_live(request)
        else:
            return self._execute_simulated(request)

    async def execute_batch(self, requests: list[OrderRequest]) -> list[OrderResult]:
        """Executa múltiplos requests."""
        results = []
        for req in requests:
            result = await self.execute(req)
            results.append(result)
            # Pequeno delay entre ordens para não sobrecarregar API
            if self.settings.is_live:
                await asyncio.sleep(0.1)
        return results

    async def _execute_live(self, request: OrderRequest) -> OrderResult:
        """Envia ordem real ao CLOB."""
        logger.info(
            "LIVE ORDER: %s %s %.2f @ %.4f (market=%s)",
            request.side.value, request.token_id[:8],
            request.size, request.price, request.market_id[:8],
        )

        result = await self.clob.create_and_post_order(
            token_id=request.token_id,
            side=request.side,
            price=request.price,
            size=request.size,
        )

        # Rastreia ordem aberta
        if result.status in (OrderStatus.OPEN, OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED):
            self._open_orders[result.order_id] = _TrackedOrder(
                order_id=result.order_id,
                request=request,
                result=result,
                created_at=datetime.utcnow(),
                ttl_seconds=request.signal.ttl_seconds,
            )

        # Registra trade se filled
        if result.status == OrderStatus.FILLED:
            self._record_trade(request, result)

        return result

    def _execute_simulated(self, request: OrderRequest) -> OrderResult:
        """Simula execução (paper/backtest)."""
        self._order_counter += 1
        order_id = f"sim_{self._order_counter}"

        # Simula fill instantâneo com slippage de 1 bps
        slippage = request.price * 0.0001
        if request.side == Side.BUY:
            fill_price = request.price + slippage
        else:
            fill_price = request.price - slippage
        fill_price = max(0.01, min(0.99, fill_price))

        result = OrderResult(
            order_id=order_id,
            status=OrderStatus.FILLED,
            filled_size=request.size,
            filled_price=round(fill_price, 4),
            remaining_size=0.0,
            timestamp=datetime.utcnow(),
        )

        self._record_trade(request, result)

        logger.debug(
            "SIM ORDER: %s %s %.2f @ %.4f → filled @ %.4f",
            request.side.value, request.token_id[:8],
            request.size, request.price, fill_price,
        )

        return result

    def _record_trade(self, request: OrderRequest, result: OrderResult) -> None:
        """Registra trade executado."""
        import uuid

        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            order_id=result.order_id,
            market_id=request.market_id,
            token_id=request.token_id,
            outcome=request.signal.outcome,
            side=request.side,
            price=result.filled_price,
            size=result.filled_size,
            fee=result.filled_size * 0.02,  # ~2% fee estimado
            timestamp=result.timestamp,
            strategy=request.signal.strategy,
        )
        self._trades.append(trade)

    # ── Gestão de Ordens Abertas ─────────────────────────────────

    async def cancel_expired_orders(self) -> int:
        """Cancela ordens que excederam seu TTL."""
        now = datetime.utcnow()
        cancelled = 0

        expired_ids = [
            oid for oid, tracked in self._open_orders.items()
            if (now - tracked.created_at).total_seconds() > tracked.ttl_seconds
        ]

        for oid in expired_ids:
            if self.settings.is_live:
                success = await self.clob.cancel_order(oid)
                if success:
                    cancelled += 1
            else:
                cancelled += 1
            self._open_orders.pop(oid, None)

        if cancelled > 0:
            logger.info("Canceladas %d ordens expiradas", cancelled)
        return cancelled

    async def cancel_all(self) -> int:
        """Cancela todas as ordens abertas (emergência)."""
        if self.settings.is_live:
            await self.clob.cancel_all_orders()

        count = len(self._open_orders)
        self._open_orders.clear()
        logger.info("Todas as %d ordens canceladas", count)
        return count

    async def cancel_market_orders(self, market_id: str) -> int:
        """Cancela todas as ordens de um mercado específico."""
        to_cancel = [
            oid for oid, t in self._open_orders.items()
            if t.request.market_id == market_id
        ]
        for oid in to_cancel:
            if self.settings.is_live:
                await self.clob.cancel_order(oid)
            self._open_orders.pop(oid, None)
        return len(to_cancel)

    # ── Consultas ────────────────────────────────────────────────

    @property
    def open_orders(self) -> list[dict]:
        """Retorna ordens abertas para dashboard."""
        return [
            {
                "order_id": t.order_id,
                "market_id": t.request.market_id,
                "side": t.request.side.value,
                "price": t.request.price,
                "size": t.request.size,
                "strategy": t.request.signal.strategy,
                "age_seconds": (datetime.utcnow() - t.created_at).total_seconds(),
            }
            for t in self._open_orders.values()
        ]

    @property
    def recent_trades(self) -> list[Trade]:
        """Retorna trades recentes."""
        return self._trades[-100:]

    @property
    def trade_count(self) -> int:
        return len(self._trades)

    def get_trades_by_strategy(self, strategy: str) -> list[Trade]:
        return [t for t in self._trades if t.strategy == strategy]


class _TrackedOrder:
    """Ordem rastreada internamente."""

    __slots__ = ("order_id", "request", "result", "created_at", "ttl_seconds")

    def __init__(
        self,
        order_id: str,
        request: OrderRequest,
        result: OrderResult,
        created_at: datetime,
        ttl_seconds: int,
    ) -> None:
        self.order_id = order_id
        self.request = request
        self.result = result
        self.created_at = created_at
        self.ttl_seconds = ttl_seconds
