"""
Entrypoint para Paper Trading.

Conecta ao feed ao vivo do Polymarket, roda estratégias em tempo real,
mas NÃO envia ordens reais. Registra P&L "virtual" e métricas.

Uso:
    python -m scripts.run_paper
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import datetime
from pathlib import Path

# Adiciona root ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import TradingMode, get_settings
from core.features import FeatureEngine
from core.types import MarketState, Outcome, Signal
from data.candle_builder import MultiMarketCandleBuilder
from data.clob_client import PolymarketCLOB
from data.market_filter import MarketFilter
from data.storage import Database
from data.websocket_feed import WebSocketFeed
from dashboards.alerts import AlertManager
from execution.order_manager import OrderManager
from risk.manager import RiskManager
from strategies.arbitrage import ArbitrageStrategy
from strategies.market_making import MarketMakingStrategy
from strategies.orderflow import OrderFlowStrategy
from strategies.value_bet import ValueBetStrategy

logger = logging.getLogger("polymarket_bot")


class PaperTradingBot:
    """
    Bot de paper trading que roda o pipeline completo em tempo real
    sem enviar ordens reais.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        # Force paper mode
        self.settings.trading_mode = TradingMode.PAPER

        self.clob = PolymarketCLOB(self.settings)
        self.ws_feed = WebSocketFeed(self.settings)
        self.db = Database(self.settings)
        self.market_filter = MarketFilter(self.settings)
        self.features = FeatureEngine()
        self.risk = RiskManager(self.settings)
        self.order_manager = OrderManager(self.clob, self.settings)
        self.alerts = AlertManager(self.settings)
        self.candle_builder = MultiMarketCandleBuilder()

        # Estratégias
        self.strategies = [
            MarketMakingStrategy({"order_size": 5.0}),
            OrderFlowStrategy({"order_size": 3.0}),
            ValueBetStrategy({"order_size": 5.0}),
            ArbitrageStrategy({"order_size": 10.0}),
        ]

        self._running = False
        self._markets = {}
        self._cycle_count = 0

    async def start(self) -> None:
        """Inicia o bot."""
        logger.info("=" * 50)
        logger.info("  POLYMARKET BOT – PAPER TRADING")
        logger.info("=" * 50)
        logger.info(self.settings.summary())

        # Inicializa banco
        self.settings.ensure_directories()
        await self.db.init()

        # Carrega mercados
        await self._load_markets()

        # Inicia WebSocket
        token_ids = []
        for m in self._markets.values():
            token_ids.extend(m.token_ids.values())
        self.ws_feed.subscribe_orderbook(token_ids)

        # Callback de updates
        self.ws_feed.on_update("*", self._on_ws_update)
        await self.ws_feed.start()

        # Notifica
        await self.alerts.on_startup("paper")

        self._running = True
        logger.info("Bot iniciado com %d mercados e %d estratégias",
                     len(self._markets), len(self.strategies))

        # Loop principal
        await self._main_loop()

    async def _load_markets(self) -> None:
        """Carrega e filtra mercados do CLOB."""
        logger.info("Carregando mercados...")
        raw_markets = await self.clob.get_all_markets()
        parsed = [self.clob.parse_market_info(m) for m in raw_markets]
        filtered = self.market_filter.filter_markets(parsed)
        self._markets = {m.market_id: m for m in filtered}
        logger.info("%d mercados selecionados", len(self._markets))

    async def _main_loop(self) -> None:
        """Loop principal de trading."""
        while self._running:
            try:
                self._cycle_count += 1
                await self._trading_cycle()
                await asyncio.sleep(10)  # 10s entre ciclos

                # Cancela ordens expiradas a cada 6 ciclos (~1 min)
                if self._cycle_count % 6 == 0:
                    await self.order_manager.cancel_expired_orders()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Erro no ciclo principal: %s", e, exc_info=True)
                await self.alerts.on_connection_error("main_loop", str(e))
                await asyncio.sleep(30)

    async def _trading_cycle(self) -> None:
        """Um ciclo completo: features → sinais → risk → execução."""
        all_signals: list[Signal] = []

        for market_id, info in self._markets.items():
            # Constrói MarketState
            state = self._build_market_state(market_id, info)
            if state is None:
                continue

            # Gera sinais de todas as estratégias
            for strategy in self.strategies:
                try:
                    signals = strategy.generate_signals(state)
                    all_signals.extend(signals)
                except Exception as e:
                    logger.debug("Erro em %s para %s: %s",
                                 strategy.name, market_id[:8], e)

        if not all_signals:
            return

        # Risk filter
        approved = self.risk.process_signals(all_signals)

        # Executa (paper mode: simulado)
        if approved:
            results = await self.order_manager.execute_batch(approved)
            logger.info(
                "Ciclo %d: %d sinais → %d aprovados → %d executados",
                self._cycle_count, len(all_signals), len(approved), len(results),
            )

    def _build_market_state(self, market_id, info) -> MarketState | None:
        """Constrói MarketState a partir do feed."""
        books = {}
        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = info.token_ids.get(outcome)
            if not token_id:
                continue
            book = self.ws_feed.get_orderbook(token_id)
            if book:
                books[outcome] = book

        if not books:
            return None

        # Compute features para YES
        yes_token = info.token_ids.get(Outcome.YES)
        features_dict = {}
        if yes_token and Outcome.YES in books:
            fs = self.features.compute(yes_token, books[Outcome.YES], info.end_date)
            features_dict = fs.to_dict()

        yes_mid = books[Outcome.YES].mid_price if Outcome.YES in books else None
        no_mid = books[Outcome.NO].mid_price if Outcome.NO in books else None

        return MarketState(
            info=info,
            timestamp=datetime.utcnow(),
            books=books,
            yes_price=yes_mid,
            no_price=no_mid,
            features=features_dict,
        )

    async def stop(self) -> None:
        """Para o bot."""
        self._running = False
        await self.ws_feed.stop()
        await self.order_manager.cancel_all()
        await self.alerts.on_shutdown()
        await self.db.close()
        logger.info("Bot parado")


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    bot = PaperTradingBot()

    # Graceful shutdown
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.stop()))

    await bot.start()


if __name__ == "__main__":
    asyncio.run(main())
