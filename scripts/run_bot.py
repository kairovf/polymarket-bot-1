"""
Loop principal do bot (Paper Trading e Live).

Orquestra todos os módulos:
1. Inicializa conexões (CLOB, DB, WebSocket)
2. Filtra e seleciona mercados
3. Loop: coleta dados → features → estratégias → risco → execução
4. Monitora e atualiza dashboard

Uso:
    python scripts/run_paper.py    # Paper trading
    python scripts/run_live.py     # Live trading (requer .env configurado)
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Adiciona raiz do projeto ao path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import Settings, TradingMode, get_settings
from core.features import FeatureEngine
from core.types import MarketState, Outcome, Signal
from dashboards.alerts import AlertManager
from data.candle_builder import MultiMarketCandleBuilder
from data.clob_client import PolymarketCLOB
from data.market_filter import MarketFilter
from data.storage import Database
from data.websocket_feed import WebSocketFeed
from execution.order_manager import OrderManager
from risk.manager import RiskManager
from strategies.arbitrage import ArbitrageStrategy
from strategies.base import Strategy
from strategies.market_making import MarketMakingStrategy
from strategies.orderflow import OrderFlowStrategy
from strategies.value_bet import ValueBetStrategy

logger = logging.getLogger(__name__)

# ── Configuração de logging ──────────────────────────────────────


def setup_logging(settings: Settings) -> None:
    log_fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers = [logging.StreamHandler()]

    log_path = Path(settings.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(log_path))

    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format=log_fmt,
        handlers=handlers,
    )


# ── Bot Principal ────────────────────────────────────────────────


class TradingBot:
    """
    Orquestrador principal do bot de trading.

    Gerencia o ciclo de vida completo:
    init → connect → loop(collect → analyze → trade) → shutdown
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._running = False

        # Módulos
        self.clob = PolymarketCLOB(self.settings)
        self.ws_feed = WebSocketFeed(self.settings)
        self.db = Database(self.settings)
        self.market_filter = MarketFilter(self.settings)
        self.feature_engine = FeatureEngine()
        self.risk = RiskManager(self.settings)
        self.order_manager = OrderManager(self.clob, self.settings)
        self.alerts = AlertManager(self.settings)
        self.candle_builder = MultiMarketCandleBuilder()

        # Estratégias
        self.strategies: list[Strategy] = [
            MarketMakingStrategy(),
            OrderFlowStrategy(),
            ArbitrageStrategy(),
            ValueBetStrategy(),
        ]

        # Estado
        self._markets: list = []
        self._market_states: dict[str, MarketState] = {}
        self._cycle_count: int = 0

    async def start(self) -> None:
        """Inicializa e inicia o bot."""
        mode = self.settings.trading_mode.value
        logger.info("=" * 60)
        logger.info("  POLYMARKET BOT – Modo: %s", mode.upper())
        logger.info("=" * 60)
        logger.info(self.settings.summary())

        # Safety check
        if self.settings.is_live:
            logger.warning("⚠️  MODO LIVE – Ordens reais serão enviadas!")
            if not self.settings.poly_private_key:
                logger.error("Private key não configurada! Abortando.")
                return

        self.settings.ensure_directories()
        await self.db.init()

        self._running = True
        await self.alerts.on_startup(mode)

        try:
            # Coleta mercados
            await self._refresh_markets()

            # Inicia WebSocket feed
            if self._markets:
                token_ids = []
                for m in self._markets:
                    token_ids.extend(m.token_ids.values())
                self.ws_feed.subscribe_orderbook(token_ids)
                await self.ws_feed.start()

            # Loop principal
            await self._main_loop()

        except KeyboardInterrupt:
            logger.info("Shutdown solicitado (Ctrl+C)")
        except Exception as e:
            logger.critical("Erro fatal: %s", e, exc_info=True)
            await self.alerts.on_emergency(str(e))
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        """Desliga graciosamente."""
        logger.info("Iniciando shutdown...")
        self._running = False

        # Cancela ordens abertas
        if self.settings.is_live:
            await self.order_manager.cancel_all()

        await self.ws_feed.stop()
        await self.db.close()
        await self.alerts.on_shutdown()
        logger.info("Bot desligado.")

    async def _main_loop(self) -> None:
        """Loop principal de trading."""
        cycle_interval = 10  # segundos entre ciclos

        while self._running:
            try:
                self._cycle_count += 1
                await self._trading_cycle()

                # Cancela ordens expiradas
                await self.order_manager.cancel_expired_orders()

                # Refresh mercados a cada 100 ciclos
                if self._cycle_count % 100 == 0:
                    await self._refresh_markets()

                await asyncio.sleep(cycle_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Erro no ciclo %d: %s", self._cycle_count, e)
                await asyncio.sleep(5)

    async def _trading_cycle(self) -> None:
        """Um ciclo completo de trading."""
        all_signals: list[Signal] = []
        volumes: dict[str, float] = {}
        vols: dict[str, float] = {}

        for market_info in self._markets:
            try:
                state = await self._build_market_state(market_info)
                if not state:
                    continue

                self._market_states[market_info.market_id] = state
                volumes[market_info.market_id] = market_info.volume_24h

                # Gera sinais de cada estratégia
                for strat in self.strategies:
                    try:
                        sigs = strat.generate_signals(state)
                        all_signals.extend(sigs)
                    except Exception as e:
                        logger.debug("Erro %s em %s: %s", strat.name, market_info.market_id[:8], e)

            except Exception as e:
                logger.debug("Erro ao processar mercado %s: %s", market_info.market_id[:8], e)

        if not all_signals:
            return

        # Risk filter
        positions = {k: v for k, v in self.risk._positions.items()}
        self.risk.update_portfolio(
            positions=positions,
            daily_pnl=0.0,  # TODO: calcular P&L real
            current_equity=self.settings.max_total_exposure,
        )

        approved = self.risk.process_signals(
            all_signals,
            market_volumes=volumes,
            market_volatilities=vols,
        )

        # Executa
        if approved:
            results = await self.order_manager.execute_batch(approved)
            logger.info(
                "Ciclo %d: %d sinais → %d aprovados → %d executados",
                self._cycle_count, len(all_signals), len(approved), len(results),
            )

    async def _build_market_state(self, market_info) -> Optional[MarketState]:
        """Constrói MarketState a partir de dados atuais."""
        books = {}
        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = market_info.token_ids.get(outcome)
            if not token_id:
                continue

            # Tenta pegar do WebSocket feed primeiro
            ws_book = self.ws_feed.get_orderbook(token_id)
            if ws_book:
                books[outcome] = ws_book
            else:
                # Fallback para REST
                try:
                    book = await self.clob.get_orderbook_snapshot(
                        market_info.market_id, token_id, outcome
                    )
                    books[outcome] = book
                except Exception:
                    pass

        if not books:
            return None

        # Preços
        yes_book = books.get(Outcome.YES)
        no_book = books.get(Outcome.NO)
        yes_price = yes_book.mid_price if yes_book else None
        no_price = no_book.mid_price if no_book else None

        # Features
        features_dict = {}
        if yes_book:
            yes_token = market_info.token_ids.get(Outcome.YES, "")
            if yes_token and yes_book.mid_price:
                self.feature_engine.update_price(yes_token, yes_book.mid_price)
                fs = self.feature_engine.compute(
                    yes_token, yes_book, market_info.end_date
                )
                features_dict = fs.to_dict()

        return MarketState(
            info=market_info,
            timestamp=datetime.utcnow(),
            books=books,
            yes_price=yes_price,
            no_price=no_price,
            features=features_dict,
        )

    async def _refresh_markets(self) -> None:
        """Atualiza lista de mercados monitorados."""
        try:
            raw_markets = await self.clob.get_all_markets(max_pages=10)
            parsed = [self.clob.parse_market_info(m) for m in raw_markets]
            self._markets = self.market_filter.filter_markets(parsed)
            logger.info("Monitorando %d mercados", len(self._markets))
        except Exception as e:
            logger.error("Erro ao atualizar mercados: %s", e)


# ── Entrypoints ──────────────────────────────────────────────────


async def run_paper() -> None:
    """Inicia em modo paper trading."""
    settings = get_settings()
    settings.trading_mode = TradingMode.PAPER
    setup_logging(settings)
    bot = TradingBot(settings)
    await bot.start()


async def run_live() -> None:
    """Inicia em modo live."""
    settings = get_settings()
    settings.trading_mode = TradingMode.LIVE
    setup_logging(settings)
    bot = TradingBot(settings)
    await bot.start()


if __name__ == "__main__":
    asyncio.run(run_paper())
