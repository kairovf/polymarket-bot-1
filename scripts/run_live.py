"""
Entrypoint para Live Trading.

⚠️  ATENÇÃO: Este modo envia ordens REAIS ao Polymarket CLOB.
    Use com cuidado e apenas com capital que você pode perder.

Uso:
    python -m scripts.run_live

Pré-requisitos:
    - .env configurado com chave privada e API creds
    - TRADING_MODE=live no .env
    - Fundos USDC na carteira Polygon
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import TradingMode, get_settings
from core.features import FeatureEngine
from core.types import MarketState, Outcome, Signal
from data.candle_builder import MultiMarketCandleBuilder
from data.clob_client import PolymarketCLOB
from data.market_filter import MarketFilter
from data.storage import Database
from data.websocket_feed import WebSocketFeed
from dashboards.alerts import AlertManager, AlertLevel
from execution.order_manager import OrderManager
from risk.manager import RiskManager
from strategies.arbitrage import ArbitrageStrategy
from strategies.market_making import MarketMakingStrategy
from strategies.orderflow import OrderFlowStrategy
from strategies.value_bet import ValueBetStrategy

logger = logging.getLogger("polymarket_bot")


class LiveTradingBot:
    """
    Bot de live trading.

    Idêntico ao PaperTradingBot, exceto:
    - Ordens são enviadas realmente ao CLOB
    - Proteções de risco mais agressivas
    - Logs detalhados de cada operação
    - Modo de emergência encerra tudo
    """

    def __init__(self) -> None:
        self.settings = get_settings()

        # Validação obrigatória para live
        if self.settings.trading_mode != TradingMode.LIVE:
            raise RuntimeError(
                "TRADING_MODE deve ser 'live' no .env para usar run_live.py! "
                f"Atual: {self.settings.trading_mode.value}"
            )
        if not self.settings.poly_private_key:
            raise RuntimeError("POLY_PRIVATE_KEY é obrigatório para modo live!")
        if not self.settings.poly_api_key:
            raise RuntimeError("API credentials são obrigatórias para modo live!")

        self.clob = PolymarketCLOB(self.settings)
        self.ws_feed = WebSocketFeed(self.settings)
        self.db = Database(self.settings)
        self.market_filter = MarketFilter(self.settings)
        self.features = FeatureEngine()
        self.risk = RiskManager(self.settings)
        self.order_manager = OrderManager(self.clob, self.settings)
        self.alerts = AlertManager(self.settings)
        self.candle_builder = MultiMarketCandleBuilder()

        # Estratégias (conservadoras para live)
        self.strategies = [
            MarketMakingStrategy({
                "order_size": 3.0,
                "max_inventory": 30.0,
                "target_spread_bps": 400,
            }),
            ArbitrageStrategy({
                "order_size": 10.0,
                "min_arb_gap_pct": 0.03,
            }),
            ValueBetStrategy({
                "order_size": 3.0,
                "min_edge_pct": 0.15,
            }),
        ]

        self._running = False
        self._markets = {}
        self._cycle_count = 0

    async def start(self) -> None:
        logger.critical("=" * 50)
        logger.critical("  ⚡ POLYMARKET BOT – LIVE TRADING ⚡")
        logger.critical("=" * 50)
        logger.info(self.settings.summary())

        self.settings.ensure_directories()
        await self.db.init()
        await self._load_markets()

        token_ids = []
        for m in self._markets.values():
            token_ids.extend(m.token_ids.values())
        self.ws_feed.subscribe_orderbook(token_ids)
        self.ws_feed.on_update("*", self._on_ws_update)
        await self.ws_feed.start()

        await self.alerts.on_startup("LIVE")

        self._running = True
        await self._main_loop()

    async def _load_markets(self) -> None:
        raw = await self.clob.get_all_markets()
        parsed = [self.clob.parse_market_info(m) for m in raw]
        filtered = self.market_filter.filter_markets(parsed)
        self._markets = {m.market_id: m for m in filtered}
        logger.info("%d mercados LIVE selecionados", len(self._markets))

    async def _on_ws_update(self, channel: str, data: dict) -> None:
        """Callback do WebSocket."""
        pass

    async def _main_loop(self) -> None:
        while self._running:
            try:
                # Verifica emergência
                if self.risk.is_emergency:
                    logger.critical("EMERGÊNCIA: cancelando tudo")
                    await self.order_manager.cancel_all()
                    await self.alerts.on_emergency("Risk limits breached")
                    await asyncio.sleep(60)
                    continue

                self._cycle_count += 1
                await self._trading_cycle()
                await asyncio.sleep(15)  # Ciclo mais lento em live

                if self._cycle_count % 4 == 0:
                    await self.order_manager.cancel_expired_orders()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Erro no ciclo LIVE: %s", e, exc_info=True)
                await self.alerts.on_connection_error("main_loop", str(e))
                # Em live, pausa mais longo em erro
                await asyncio.sleep(60)

    async def _trading_cycle(self) -> None:
        all_signals: list[Signal] = []

        for market_id, info in self._markets.items():
            state = self._build_market_state(market_id, info)
            if state is None:
                continue

            for strategy in self.strategies:
                try:
                    signals = strategy.generate_signals(state)
                    all_signals.extend(signals)
                except Exception as e:
                    logger.debug("Erro em %s: %s", strategy.name, e)

        if not all_signals:
            return

        approved = self.risk.process_signals(all_signals)

        if approved:
            results = await self.order_manager.execute_batch(approved)
            for req, res in zip(approved, results):
                if res.filled_size > 0:
                    await self.alerts.on_trade(
                        strategy=req.signal.strategy,
                        side=req.side.value,
                        size=res.filled_size,
                        price=res.filled_price,
                        market=req.market_id,
                    )
            logger.info(
                "LIVE ciclo %d: %d sinais → %d aprovados → %d fills",
                self._cycle_count, len(all_signals), len(approved),
                sum(1 for r in results if r.filled_size > 0),
            )

    def _build_market_state(self, market_id, info) -> MarketState | None:
        books = {}
        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = info.token_ids.get(outcome)
            if token_id:
                book = self.ws_feed.get_orderbook(token_id)
                if book:
                    books[outcome] = book
        if not books:
            return None

        yes_token = info.token_ids.get(Outcome.YES)
        features_dict = {}
        if yes_token and Outcome.YES in books:
            fs = self.features.compute(yes_token, books[Outcome.YES], info.end_date)
            features_dict = fs.to_dict()

        return MarketState(
            info=info,
            timestamp=datetime.utcnow(),
            books=books,
            yes_price=books.get(Outcome.YES, None) and books[Outcome.YES].mid_price,
            no_price=books.get(Outcome.NO, None) and books[Outcome.NO].mid_price,
            features=features_dict,
        )

    async def stop(self) -> None:
        self._running = False
        logger.critical("Parando bot LIVE – cancelando todas as ordens...")
        await self.order_manager.cancel_all()
        await self.ws_feed.stop()
        await self.alerts.on_shutdown()
        await self.db.close()
        logger.info("Bot LIVE parado com segurança")


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    bot = LiveTradingBot()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.stop()))

    await bot.start()


if __name__ == "__main__":
    asyncio.run(main())
