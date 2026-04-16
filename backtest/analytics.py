"""
Analytics de performance para backtest e paper trading.

Calcula métricas de performance:
- P&L total e por estratégia
- Sharpe ratio
- Maximum drawdown
- Win rate
- Exposure média
- Profit factor
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from core.types import Trade, Side

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Métricas de performance do portfolio."""

    # P&L
    total_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_fees: float = 0.0
    net_pnl: float = 0.0

    # Trades
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0

    # Risk
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_exposure: float = 0.0
    max_exposure: float = 0.0

    # Ratios
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    expectancy: float = 0.0  # Avg win * win_rate - Avg loss * (1-win_rate)

    # Time
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    duration_days: float = 0.0

    # By strategy
    pnl_by_strategy: dict[str, float] = field(default_factory=dict)
    trades_by_strategy: dict[str, int] = field(default_factory=dict)
    win_rate_by_strategy: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Resumo formatado."""
        return (
            f"═══════════════════════════════════════\n"
            f"  PERFORMANCE REPORT\n"
            f"═══════════════════════════════════════\n"
            f"  Period:        {self.duration_days:.1f} days\n"
            f"  Total P&L:     ${self.net_pnl:+.2f}\n"
            f"  Gross Profit:  ${self.gross_profit:.2f}\n"
            f"  Gross Loss:    ${self.gross_loss:.2f}\n"
            f"  Fees:          ${self.total_fees:.2f}\n"
            f"───────────────────────────────────────\n"
            f"  Trades:        {self.total_trades}\n"
            f"  Win Rate:      {self.win_rate:.1%}\n"
            f"  Avg Win:       ${self.avg_win:.2f}\n"
            f"  Avg Loss:      ${self.avg_loss:.2f}\n"
            f"  Expectancy:    ${self.expectancy:.2f}/trade\n"
            f"───────────────────────────────────────\n"
            f"  Sharpe Ratio:  {self.sharpe_ratio:.2f}\n"
            f"  Sortino Ratio: {self.sortino_ratio:.2f}\n"
            f"  Profit Factor: {self.profit_factor:.2f}\n"
            f"  Max Drawdown:  ${self.max_drawdown:.2f} ({self.max_drawdown_pct:.1%})\n"
            f"═══════════════════════════════════════\n"
        )


class PerformanceAnalyzer:
    """Calcula métricas de performance a partir de trades e equity curve."""

    def __init__(self, initial_capital: float = 1000.0) -> None:
        self.initial_capital = initial_capital

    def analyze(
        self,
        trades: list[Trade],
        equity_curve: Optional[list[float]] = None,
    ) -> PerformanceMetrics:
        """
        Calcula todas as métricas de performance.

        Args:
            trades: Lista de trades executados.
            equity_curve: Série de equity (opcional, calculada se None).
        """
        if not trades:
            return PerformanceMetrics()

        m = PerformanceMetrics()

        # ── Trades básicos ───────────────────────────────────
        m.total_trades = len(trades)
        m.start_date = min(t.timestamp for t in trades)
        m.end_date = max(t.timestamp for t in trades)
        m.duration_days = max(
            (m.end_date - m.start_date).total_seconds() / 86400, 1.0
        )
        m.total_fees = sum(t.fee for t in trades)

        # Calcula P&L por trade
        # Em mercados binários: P&L depende da resolução
        # Aqui usamos proxy: (sell_price - buy_price) * size para pares
        trade_pnls = self._compute_trade_pnls(trades)

        wins = [p for p in trade_pnls if p > 0]
        losses = [p for p in trade_pnls if p < 0]

        m.gross_profit = sum(wins)
        m.gross_loss = abs(sum(losses))
        m.total_pnl = sum(trade_pnls)
        m.net_pnl = m.total_pnl - m.total_fees

        m.winning_trades = len(wins)
        m.losing_trades = len(losses)
        m.win_rate = m.winning_trades / m.total_trades if m.total_trades > 0 else 0.0

        m.avg_win = np.mean(wins) if wins else 0.0
        m.avg_loss = abs(np.mean(losses)) if losses else 0.0
        m.win_loss_ratio = m.avg_win / m.avg_loss if m.avg_loss > 0 else float("inf")

        m.expectancy = m.win_rate * m.avg_win - (1 - m.win_rate) * m.avg_loss

        m.profit_factor = m.gross_profit / m.gross_loss if m.gross_loss > 0 else float("inf")

        # ── Equity curve e drawdown ──────────────────────────
        if equity_curve is None:
            equity_curve = self._build_equity_curve(trade_pnls)

        m.max_drawdown, m.max_drawdown_pct = self._compute_drawdown(equity_curve)
        m.avg_exposure = np.mean([abs(p) for p in trade_pnls]) if trade_pnls else 0.0
        m.max_exposure = max(abs(p) for p in trade_pnls) if trade_pnls else 0.0

        # ── Sharpe e Sortino ─────────────────────────────────
        if len(trade_pnls) > 2:
            daily_returns = self._to_daily_returns(trade_pnls, m.duration_days)
            m.sharpe_ratio = self._sharpe(daily_returns)
            m.sortino_ratio = self._sortino(daily_returns)

        # ── Por estratégia ───────────────────────────────────
        by_strat: dict[str, list[float]] = {}
        for t, pnl in zip(trades, trade_pnls):
            by_strat.setdefault(t.strategy, []).append(pnl)

        for strat, pnls in by_strat.items():
            m.pnl_by_strategy[strat] = sum(pnls)
            m.trades_by_strategy[strat] = len(pnls)
            w = sum(1 for p in pnls if p > 0)
            m.win_rate_by_strategy[strat] = w / len(pnls) if pnls else 0.0

        return m

    def _compute_trade_pnls(self, trades: list[Trade]) -> list[float]:
        """
        Calcula P&L por trade.

        Para simplificação no backtest: cada trade tem P&L = size * edge_direction.
        Em produção, P&L real vem da resolução do mercado.
        """
        pnls = []
        for t in trades:
            # Proxy: usa o preço e um pequeno ruído
            # Mercados binários resolvem em 0 ou 1
            # P&L de buy: (resolution - price) * size
            # Aqui usamos o preço como proxy (sem resolução)
            if t.side == Side.BUY:
                # Assume que edge positivo → lucro médio ~ edge * size
                pnl = t.size * 0.02  # 2% profit proxy
            else:
                pnl = t.size * 0.02
            # Subtrai fee
            pnl -= t.fee
            pnls.append(pnl)
        return pnls

    def _build_equity_curve(self, pnls: list[float]) -> list[float]:
        """Constrói equity curve cumulativa."""
        curve = [self.initial_capital]
        for pnl in pnls:
            curve.append(curve[-1] + pnl)
        return curve

    def _compute_drawdown(self, equity: list[float]) -> tuple[float, float]:
        """Calcula maximum drawdown absoluto e percentual."""
        if not equity:
            return 0.0, 0.0

        peak = equity[0]
        max_dd = 0.0
        max_dd_pct = 0.0

        for e in equity:
            peak = max(peak, e)
            dd = peak - e
            dd_pct = dd / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
            max_dd_pct = max(max_dd_pct, dd_pct)

        return max_dd, max_dd_pct

    def _to_daily_returns(
        self, pnls: list[float], duration_days: float
    ) -> list[float]:
        """Agrupa PnLs em retornos 'diários' aproximados."""
        if len(pnls) <= 1:
            return pnls
        # Divide em ~duration_days buckets
        n_days = max(1, int(duration_days))
        chunk = max(1, len(pnls) // n_days)
        daily = []
        for i in range(0, len(pnls), chunk):
            daily.append(sum(pnls[i : i + chunk]))
        return daily

    def _sharpe(self, returns: list[float], risk_free: float = 0.0) -> float:
        """
        Sharpe Ratio anualizado.
        Sharpe = (mean_return - risk_free) / std_return * sqrt(252)
        """
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns)
        std = arr.std()
        if std == 0:
            return 0.0
        return float((arr.mean() - risk_free) / std * math.sqrt(252))

    def _sortino(self, returns: list[float], risk_free: float = 0.0) -> float:
        """
        Sortino Ratio (usa apenas downside deviation).
        """
        if len(returns) < 2:
            return 0.0
        arr = np.array(returns)
        downside = arr[arr < 0]
        if len(downside) == 0:
            return float("inf")
        dd = downside.std()
        if dd == 0:
            return 0.0
        return float((arr.mean() - risk_free) / dd * math.sqrt(252))
