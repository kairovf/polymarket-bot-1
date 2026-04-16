"""
CLI para rodar backtests.

Uso:
    python -m backtest.runner --strategy market_making --candles data/candles.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from backtest.analytics import PerformanceAnalyzer
from backtest.engine import BacktestConfig, BacktestEngine
from core.types import Candle, MarketInfo, Outcome

logger = logging.getLogger(__name__)


def generate_sample_data(
    n_candles: int = 500,
    market_id: str = "sample_market",
    token_id: str = "sample_token",
) -> tuple[MarketInfo, list[Candle]]:
    """
    Gera dados sintéticos para testar o backtest.

    Simula um mercado binário com random walk no preço.
    """
    import numpy as np

    np.random.seed(42)

    info = MarketInfo(
        market_id=market_id,
        condition_id=market_id,
        question="Will event X happen?",
        description="Sample market for backtesting",
        category="test",
        end_date=datetime(2025, 12, 31),
        token_ids={Outcome.YES: token_id, Outcome.NO: f"{token_id}_no"},
        active=True,
        volume_24h=50000.0,
        liquidity=10000.0,
    )

    candles = []
    price = 0.5  # start at 50%
    base_time = datetime(2025, 1, 1)

    for i in range(n_candles):
        # Random walk com drift
        change = np.random.normal(0, 0.01)  # ~1% vol por candle
        price = max(0.05, min(0.95, price + change))
        vol = abs(np.random.normal(100, 30))

        o = price - abs(np.random.normal(0, 0.005))
        h = price + abs(np.random.normal(0, 0.008))
        l = price - abs(np.random.normal(0, 0.008))
        c = price

        from datetime import timedelta

        candles.append(Candle(
            market_id=market_id,
            token_id=token_id,
            interval="5m",
            timestamp=base_time + timedelta(minutes=5 * i),
            open=round(max(0.01, min(0.99, o)), 4),
            high=round(max(0.01, min(0.99, h)), 4),
            low=round(max(0.01, min(0.99, l)), 4),
            close=round(max(0.01, min(0.99, c)), 4),
            volume=round(vol, 2),
            trade_count=int(abs(np.random.normal(10, 5))),
        ))

    return info, candles


def run_backtest_sample() -> None:
    """Roda backtest com dados sintéticos e todas as estratégias."""
    from strategies.market_making import MarketMakingStrategy
    from strategies.orderflow import OrderFlowStrategy
    from strategies.value_bet import ValueBetStrategy
    from strategies.arbitrage import ArbitrageStrategy

    print("=" * 50)
    print("  POLYMARKET BOT – BACKTEST SAMPLE")
    print("=" * 50)

    # Estratégias
    strategies = [
        MarketMakingStrategy({"order_size": 5.0, "max_inventory": 50.0}),
        OrderFlowStrategy({"order_size": 3.0, "obi_threshold": 0.2}),
        ValueBetStrategy({"order_size": 5.0, "min_edge_pct": 0.08}),
    ]

    # Dados
    info, candles = generate_sample_data(n_candles=1000)

    # Backtest
    config = BacktestConfig(
        initial_capital=1000.0,
        slippage_bps=15,
        fee_rate=0.02,
    )

    engine = BacktestEngine(strategies=strategies, config=config)
    result = engine.run(info, candles)

    # Resultado
    print(f"\nSignals generated: {result.signals_generated}")
    print(f"Signals approved:  {result.signals_approved}")
    print(f"Trades executed:   {len(result.trades)}")
    print(f"\nEquity: ${result.equity_curve[0]:.2f} → ${result.equity_curve[-1]:.2f}")

    # P&L por estratégia
    if result.metrics.pnl_by_strategy:
        print("\nP&L by Strategy:")
        for strat, pnl in result.metrics.pnl_by_strategy.items():
            trades = result.metrics.trades_by_strategy.get(strat, 0)
            wr = result.metrics.win_rate_by_strategy.get(strat, 0)
            print(f"  {strat:20s}: ${pnl:+8.2f} ({trades} trades, {wr:.0%} win rate)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_backtest_sample()
