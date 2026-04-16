"""
WebSocket feed para dados em tempo real da Polymarket.

Conecta aos WebSockets do CLOB para receber atualizações de
preços, orderbook e trades em tempo real.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Coroutine, Optional

import websockets
from websockets.exceptions import ConnectionClosed

from config.settings import Settings, get_settings
from core.types import (
    MarketState,
    OrderBookSnapshot,
    Outcome,
    PriceLevel,
)

logger = logging.getLogger(__name__)

# Tipo para callbacks de atualização
UpdateCallback = Callable[[str, dict[str, Any]], Coroutine[Any, Any, None]]


class WebSocketFeed:
    """
    Feed WebSocket para dados em tempo real do Polymarket CLOB.

    Gerencia reconexão automática e distribui updates via callbacks.
    """

    # Endpoints conhecidos do Polymarket
    WS_BASE = "wss://ws-subscriptions-clob.polymarket.com/ws"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._running = False
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._subscriptions: dict[str, set[str]] = defaultdict(set)  # channel -> {asset_ids}
        self._callbacks: dict[str, list[UpdateCallback]] = defaultdict(list)
        self._orderbooks: dict[str, OrderBookSnapshot] = {}  # token_id -> snapshot
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 60.0
        self._task: Optional[asyncio.Task] = None

    # ── Subscrição ───────────────────────────────────────────────

    def subscribe_orderbook(self, token_ids: list[str]) -> None:
        """Registra tokens para receber updates de orderbook."""
        for tid in token_ids:
            self._subscriptions["market"].add(tid)

    def on_update(self, channel: str, callback: UpdateCallback) -> None:
        """Registra callback para receber updates de um canal."""
        self._callbacks[channel].append(callback)

    # ── Conexão ──────────────────────────────────────────────────

    async def start(self) -> None:
        """Inicia o feed WebSocket com reconexão automática."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("WebSocket feed iniciado")

    async def stop(self) -> None:
        """Para o feed."""
        self._running = False
        if self._ws:
            await self._ws.close()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("WebSocket feed parado")

    async def _run_loop(self) -> None:
        """Loop principal com reconexão automática."""
        while self._running:
            try:
                async with websockets.connect(
                    self.WS_BASE,
                    ping_interval=30,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    self._ws = ws
                    self._reconnect_delay = 1.0
                    logger.info("WebSocket conectado a %s", self.WS_BASE)

                    # Envia subscrições
                    await self._send_subscriptions(ws)

                    # Loop de mensagens
                    async for raw_msg in ws:
                        if not self._running:
                            break
                        await self._handle_message(raw_msg)

            except ConnectionClosed as e:
                logger.warning("WebSocket desconectado: %s", e)
            except Exception as e:
                logger.error("Erro no WebSocket: %s", e)

            if self._running:
                logger.info(
                    "Reconectando em %.1fs...", self._reconnect_delay
                )
                await asyncio.sleep(self._reconnect_delay)
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self._max_reconnect_delay
                )

    async def _send_subscriptions(
        self, ws: websockets.WebSocketClientProtocol
    ) -> None:
        """Envia mensagens de subscrição para todos os tokens registrados."""
        for channel, asset_ids in self._subscriptions.items():
            if not asset_ids:
                continue

            # Polymarket aceita subscrição em batches
            batch = list(asset_ids)
            msg = {
                "type": "subscribe",
                "channel": channel,
                "assets_ids": batch,
            }
            await ws.send(json.dumps(msg))
            logger.info(
                "Subscrito ao canal '%s' com %d assets", channel, len(batch)
            )

    # ── Processamento de Mensagens ───────────────────────────────

    async def _handle_message(self, raw: str | bytes) -> None:
        """Parseia e distribui uma mensagem do WebSocket."""
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            data = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.debug("Mensagem inválida: %s", e)
            return

        msg_type = data.get("type", data.get("event_type", ""))
        channel = data.get("channel", "")

        # Atualiza orderbook interno
        if msg_type in ("book", "price_change", "last_trade_price"):
            await self._update_orderbook(data)

        # Dispara callbacks
        for cb in self._callbacks.get(channel, []):
            try:
                await cb(channel, data)
            except Exception as e:
                logger.error("Erro em callback %s: %s", cb.__name__, e)

        # Callbacks genéricos
        for cb in self._callbacks.get("*", []):
            try:
                await cb(channel, data)
            except Exception as e:
                logger.error("Erro em callback genérico: %s", e)

    async def _update_orderbook(self, data: dict[str, Any]) -> None:
        """Atualiza o orderbook local com dados do WebSocket."""
        asset_id = data.get("asset_id", "")
        if not asset_id:
            return

        market_id = data.get("market", data.get("condition_id", ""))

        # Parse bids e asks do update
        def parse_levels(levels: list) -> list[PriceLevel]:
            result = []
            for lvl in levels:
                if isinstance(lvl, dict):
                    p = float(lvl.get("price", 0))
                    s = float(lvl.get("size", 0))
                elif isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
                    p, s = float(lvl[0]), float(lvl[1])
                else:
                    continue
                if p > 0 and s > 0:
                    result.append(PriceLevel(price=p, size=s))
            return result

        bids_raw = data.get("bids", [])
        asks_raw = data.get("asks", [])

        if bids_raw or asks_raw:
            # Determina outcome pelo token
            outcome = Outcome.YES  # default; idealmente mapear via market info

            existing = self._orderbooks.get(asset_id)
            new_bids = parse_levels(bids_raw) if bids_raw else (existing.bids if existing else [])
            new_asks = parse_levels(asks_raw) if asks_raw else (existing.asks if existing else [])

            snapshot = OrderBookSnapshot(
                market_id=market_id,
                token_id=asset_id,
                outcome=outcome,
                timestamp=datetime.utcnow(),
                bids=sorted(new_bids, key=lambda x: x.price, reverse=True),
                asks=sorted(new_asks, key=lambda x: x.price),
            )
            self._orderbooks[asset_id] = snapshot

    # ── Acesso ao Estado ─────────────────────────────────────────

    def get_orderbook(self, token_id: str) -> Optional[OrderBookSnapshot]:
        """Retorna o último snapshot do orderbook de um token."""
        return self._orderbooks.get(token_id)

    def get_all_orderbooks(self) -> dict[str, OrderBookSnapshot]:
        """Retorna todos os orderbooks ativos."""
        return dict(self._orderbooks)

    def get_mid_price(self, token_id: str) -> Optional[float]:
        """Retorna mid price de um token."""
        book = self._orderbooks.get(token_id)
        return book.mid_price if book else None

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._ws.open
