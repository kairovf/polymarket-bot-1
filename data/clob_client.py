"""
Cliente CLOB para Polymarket.

Wrapper sobre py-clob-client que expõe métodos async-friendly
para listar mercados, obter orderbooks, enviar/cancelar ordens.
"""

from __future__ import annotations

import asyncio
import logging
from functools import cached_property
from typing import Any, Optional

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import (
    ApiCreds,
    OrderArgs,
    OrderType,
)

from config.settings import Settings, get_settings
from core.types import (
    MarketInfo,
    OrderBookSnapshot,
    OrderResult,
    OrderStatus,
    Outcome,
    PriceLevel,
    Side,
)

logger = logging.getLogger(__name__)


class PolymarketCLOB:
    """
    Wrapper assíncrono sobre py-clob-client.

    Usa asyncio.to_thread para não bloquear o event loop,
    já que py-clob-client é síncrono.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Optional[ClobClient] = None

    @cached_property
    def client(self) -> ClobClient:
        """Inicializa o ClobClient (lazy)."""
        s = self.settings
        creds = ApiCreds(
            api_key=s.poly_api_key,
            api_secret=s.poly_api_secret,
            api_passphrase=s.poly_api_passphrase,
        )
        c = ClobClient(
            host=s.poly_clob_host,
            key=s.poly_private_key,
            chain_id=s.poly_chain_id,
            creds=creds,
        )
        logger.info("ClobClient inicializado em %s (chain %d)", s.poly_clob_host, s.poly_chain_id)
        return c

    # ── Mercados ─────────────────────────────────────────────────

    async def get_markets(self, next_cursor: str = "") -> tuple[list[dict[str, Any]], str]:
        """
        Lista mercados paginados do CLOB.
        Retorna (lista_de_mercados_raw, next_cursor).
        """
        resp = await asyncio.to_thread(self.client.get_markets, next_cursor=next_cursor)
        data = resp if isinstance(resp, dict) else {"data": resp, "next_cursor": ""}
        return data.get("data", []), data.get("next_cursor", "")

    async def get_all_markets(self, max_pages: int = 20) -> list[dict[str, Any]]:
        """Itera páginas e retorna todos os mercados disponíveis."""
        all_markets: list[dict[str, Any]] = []
        cursor = ""
        for _ in range(max_pages):
            markets, cursor = await self.get_markets(next_cursor=cursor)
            if not markets:
                break
            all_markets.extend(markets)
            if not cursor or cursor == "LTE":
                break
        logger.info("Coletados %d mercados do CLOB", len(all_markets))
        return all_markets

    async def get_market(self, condition_id: str) -> dict[str, Any]:
        """Obtém dados de um mercado específico."""
        return await asyncio.to_thread(self.client.get_market, condition_id)

    @staticmethod
    def parse_market_info(raw: dict[str, Any]) -> MarketInfo:
        """Converte dict raw do CLOB para MarketInfo tipado."""
        tokens = raw.get("tokens", [])
        token_map: dict[Outcome, str] = {}
        for t in tokens:
            outcome_str = t.get("outcome", "").upper()
            if outcome_str in ("YES", "NO"):
                token_map[Outcome(outcome_str)] = t.get("token_id", "")

        from datetime import datetime

        end_date = None
        if raw.get("end_date_iso"):
            try:
                end_date = datetime.fromisoformat(raw["end_date_iso"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                pass

        return MarketInfo(
            market_id=raw.get("condition_id", ""),
            condition_id=raw.get("condition_id", ""),
            question=raw.get("question", ""),
            description=raw.get("description", ""),
            category=raw.get("category", ""),
            end_date=end_date,
            token_ids=token_map,
            active=raw.get("active", True),
            volume_24h=float(raw.get("volume_num_24hr", 0) or 0),
            liquidity=float(raw.get("liquidity_num", 0) or 0),
        )

    # ── Orderbook ────────────────────────────────────────────────

    async def get_orderbook(self, token_id: str) -> dict[str, Any]:
        """Obtém orderbook de um token."""
        return await asyncio.to_thread(self.client.get_order_book, token_id)

    async def get_orderbook_snapshot(
        self, market_id: str, token_id: str, outcome: Outcome
    ) -> OrderBookSnapshot:
        """Obtém e parseia orderbook como OrderBookSnapshot tipado."""
        from datetime import datetime

        raw = await self.get_orderbook(token_id)

        def parse_levels(levels: list) -> list[PriceLevel]:
            result = []
            for level in levels[:10]:  # máximo 10 níveis
                price = float(level.get("price", 0))
                size = float(level.get("size", 0))
                if price > 0 and size > 0:
                    result.append(PriceLevel(price=price, size=size))
            return result

        bids = parse_levels(raw.get("bids", []))
        asks = parse_levels(raw.get("asks", []))

        return OrderBookSnapshot(
            market_id=market_id,
            token_id=token_id,
            outcome=outcome,
            timestamp=datetime.utcnow(),
            bids=sorted(bids, key=lambda x: x.price, reverse=True),
            asks=sorted(asks, key=lambda x: x.price),
        )

    # ── Preço ────────────────────────────────────────────────────

    async def get_price(self, token_id: str, side: Side) -> Optional[float]:
        """Obtém melhor preço para um lado."""
        try:
            resp = await asyncio.to_thread(
                self.client.get_price, token_id, side.value.upper()
            )
            return float(resp.get("price", 0)) if resp else None
        except Exception as e:
            logger.warning("Erro ao obter preço token=%s: %s", token_id, e)
            return None

    # ── Ordens ───────────────────────────────────────────────────

    async def create_and_post_order(
        self,
        token_id: str,
        side: Side,
        price: float,
        size: float,
        order_type: str = "GTC",
    ) -> OrderResult:
        """
        Cria e envia uma ordem ao CLOB.
        Retorna OrderResult com status.
        """
        from datetime import datetime

        try:
            order_args = OrderArgs(
                token_id=token_id,
                price=price,
                size=size,
                side=side.value.upper(),
            )
            signed = await asyncio.to_thread(
                self.client.create_order, order_args
            )
            resp = await asyncio.to_thread(self.client.post_order, signed, order_type)

            order_id = resp.get("orderID", resp.get("id", "unknown"))
            status_str = resp.get("status", "").lower()

            status_map = {
                "matched": OrderStatus.FILLED,
                "live": OrderStatus.OPEN,
                "delayed": OrderStatus.PENDING,
            }
            status = status_map.get(status_str, OrderStatus.OPEN)

            logger.info(
                "Ordem enviada: %s %s %.4f @ %.4f → %s",
                side.value, token_id[:8], size, price, status.value,
            )

            return OrderResult(
                order_id=order_id,
                status=status,
                filled_size=size if status == OrderStatus.FILLED else 0.0,
                filled_price=price if status == OrderStatus.FILLED else 0.0,
                remaining_size=0.0 if status == OrderStatus.FILLED else size,
                timestamp=datetime.utcnow(),
            )

        except Exception as e:
            logger.error("Erro ao enviar ordem: %s", e)
            return OrderResult(
                order_id="error",
                status=OrderStatus.REJECTED,
                timestamp=datetime.utcnow(),
                error=str(e),
            )

    async def cancel_order(self, order_id: str) -> bool:
        """Cancela uma ordem aberta."""
        try:
            await asyncio.to_thread(self.client.cancel, order_id)
            logger.info("Ordem cancelada: %s", order_id)
            return True
        except Exception as e:
            logger.warning("Erro ao cancelar ordem %s: %s", order_id, e)
            return False

    async def cancel_all_orders(self) -> bool:
        """Cancela todas as ordens abertas."""
        try:
            await asyncio.to_thread(self.client.cancel_all)
            logger.info("Todas as ordens canceladas")
            return True
        except Exception as e:
            logger.error("Erro ao cancelar todas as ordens: %s", e)
            return False

    async def get_open_orders(self) -> list[dict[str, Any]]:
        """Lista ordens abertas."""
        try:
            resp = await asyncio.to_thread(self.client.get_orders)
            return resp if isinstance(resp, list) else resp.get("data", [])
        except Exception as e:
            logger.error("Erro ao listar ordens: %s", e)
            return []

    # ── Trades ───────────────────────────────────────────────────

    async def get_trades(
        self, market_id: Optional[str] = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Lista trades recentes."""
        try:
            kwargs: dict[str, Any] = {}
            if market_id:
                kwargs["market"] = market_id
            resp = await asyncio.to_thread(self.client.get_trades, **kwargs)
            data = resp if isinstance(resp, list) else resp.get("data", [])
            return data[:limit]
        except Exception as e:
            logger.error("Erro ao listar trades: %s", e)
            return []
