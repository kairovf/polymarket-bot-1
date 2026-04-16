"""
Motor de Backtest Offline.

Simula o sistema completo usando dados históricos:
1. Carrega candles e snapshots do banco
2. Reconstrói MarketState para cada timestep
3. Roda estratégias → risk → execution (simulada)
4. Calcula performance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from backtest.analytics import PerformanceAnalyzer, PerformanceMetrics
from config.settings import Settings, get_settings
from core.features import FeatureEngine
from core.types import (
    Candle,
    MarketInfo,
    MarketState,
    OrderBookSnapshot,
    Outcome,
    PriceLevel,
    Signal,
    Trade,
)
from execution.simulator import ExecutionSimulator, FillSimConfig
from risk.manager import RiskManager
from strategies.base import Strategy

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuração do backtest."""

    initial_capital: float = 1000.0
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    slippage_bps: int = 10
    fee_rate: float = 0.02
    use_book_depth: bool = False  # True se tiver snapshots de book


@dataclass
class BacktestResult:
    """Resultado completo de um backtest."""

    config: BacktestConfig
    metrics: PerformanceMetrics
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    signals_generated: int = 0
    signals_approved: int = 0


class BacktestEngine:
    """
    Motor de backtest que roda o pipeline completo offline.

    Fluxo por timestep:
    1. Atualiza MarketState com dados históricos
    2. Computa features
    3. Roda estratégias → sinais
    4. Risk manager filtra sinais
    5. Simulador executa ordens
    6. Atualiza portfolio
    """

    def __init__(
        self,
        strategies: list[Strategy],
        settings: Optional[Settings] = None,
        config: Optional[BacktestConfig] = None,
    ) -> None:
        self.strategies = strategies
        self.settings = settings or get_settings()
        self.config = config or BacktestConfig()
        self.risk = RiskManager(self.settings)
        self.features = FeatureEngine()
        self.simulator = ExecutionSimulator(
            FillSimConfig(
                base_slippage_bps=self.config.slippage_bps,
                fee_rate=self.config.fee_rate,
                use_book_depth=self.config.use_book_depth,
            )
        )
        self.analyzer = PerformanceAnalyzer(self.config.initial_capital)

        self._equity = self.config.initial_capital
        self._equity_curve: list[float] = [self._equity]
        self._positions: dict[str, float] = {}
        self._trades: list[Trade] = []
        self._signals_total = 0
        self._signals_approved = 0

    def run(
        self,
        market_info: MarketInfo,
        candles: list[Candle],
        books: Optional[list[OrderBookSnapshot]] = None,
    ) -> BacktestResult:
        """
        Roda backtest para um mercado.

        Args:
            market_info: Metadados do mercado.
            candles: Série de candles históricas (ordenadas por timestamp).
            books: Snapshots de orderbook opcionais (mesmo timestamp das candles).

        Returns:
            BacktestResult com trades e métricas.
        """
        logger.info(
            "Iniciando backtest: %s (%d candles)",
            market_info.question[:60], len(candles),
        )

        sorted_candles = sorted(candles, key=lambda c: c.timestamp)

        for i, candle in enumerate(sorted_candles):
            # Aplica filtro de data
            if self.config.start_date and candle.timestamp < self.config.start_date:
                continue
            if self.config.end_date and candle.timestamp > self.config.end_date:
                continue

            # Constrói MarketState
            state = self._build_state(market_info, candle, books, i)

            # Atualiza feature engine
            token_id = candle.token_id
            self.features.update_price(token_id, candle.close, candle.timestamp)

            # Computa features
            book = state.books.get(Outcome.YES)
            if book:
                fs = self.features.compute(
                    token_id, book, market_info.end_date
                )
                state.features = fs.to_dict()

            # Gera sinais de todas as estratégias
            all_signals: list[Signal] = []
            for strat in self.strategies:
                try:
                    sigs = strat.generate_signals(state)
                    all_signals.extend(sigs)
                except Exception as e:
                    logger.debug("Erro em %s: %s", strat.name, e)

            self._signals_total += len(all_signals)

            # Risk manager filtra
            self.risk.update_portfolio(
                self._positions, self._daily_pnl(), self._equity
            )
            approved = self.risk.process_signals(all_signals)
            self._signals_approved += len(approved)

            # Executa ordens simuladas
            for req in approved:
                book_for_sim = state.books.get(req.signal.outcome)
                result = self.simulator.simulate_fill(req, book_for_sim)

                if result.filled_size > 0:
                    trade = Trade(
                        trade_id=f"bt_{len(self._trades)}",
                        order_id=result.order_id,
                        market_id=req.market_id,
                        token_id=req.token_id,
                        outcome=req.signal.outcome,
                        side=req.side,
                        price=result.filled_price,
                        size=result.filled_size,
                        fee=result.filled_size * self.config.fee_rate,
                        timestamp=candle.timestamp,
                        strategy=req.signal.strategy,
                    )
                    self._trades.append(trade)
                    self._update_position(trade)

            # Atualiza equity
            self._equity_curve.append(self._equity)

        # Calcula métricas finais
        metrics = self.analyzer.analyze(self._trades, self._equity_curve)

        result = BacktestResult(
            config=self.config,
            metrics=metrics,
            trades=self._trades,
            equity_curve=self._equity_curve,
            signals_generated=self._signals_total,
            signals_approved=self._signals_approved,
        )

        logger.info("\n%s", metrics.summary())
        return result

    def _build_state(
        self,
        info: MarketInfo,
        candle: Candle,
        books: Optional[list[OrderBookSnapshot]],
        index: int,
    ) -> MarketState:
        """Constrói MarketState a partir de candle (e opcionalmente book)."""
        # Orderbook sintético a partir da candle
        price = candle.close
        spread = max(0.01, price * 0.02)  # spread de 2% sintético

        yes_book = OrderBookSnapshot(
            market_id=info.market_id,
            token_id=candle.token_id,
            outcome=Outcome.YES,
            timestamp=candle.timestamp,
            bids=[
                PriceLevel(price=max(0.01, price - spread / 2), size=100),
                PriceLevel(price=max(0.01, price - spread), size=200),
            ],
            asks=[
                PriceLevel(price=min(0.99, price + spread / 2), size=100),
                PriceLevel(price=min(0.99, price + spread), size=200),
            ],
        )

        # Usa book real se disponível
        if books and index < len(books):
            yes_book = books[index]

        return MarketState(
            info=info,
            timestamp=candle.timestamp,
            books={Outcome.YES: yes_book},
            yes_price=price,
            no_price=1.0 - price,
            volume_1m=candle.volume,
            features={},
        )

    def _update_position(self, trade: Trade) -> None:
        """Atualiza posição e equity após trade."""
        key = trade.token_id
        current = self._positions.get(key, 0.0)

        if trade.side.value == "buy":
            self._positions[key] = current + trade.size
            self._equity -= trade.size * trade.price + trade.fee
        else:
            self._positions[key] = current - trade.size
            self._equity += trade.size * trade.price - trade.fee

    def _daily_pnl(self) -> float:
        """P&L do 'dia' atual (simplificado para backtest)."""
        if len(self._equity_curve) < 2:
            return 0.0
        return self._equity_curve[-1] - self._equity_curve[-2]
