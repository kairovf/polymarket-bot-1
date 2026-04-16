"""
Limites de risco.

Define e verifica limites de exposição, perda e drawdown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class RiskState:
    """Estado atual de risco do portfolio."""

    total_exposure: float = 0.0            # Exposição total (USDC)
    exposure_by_market: dict[str, float] = field(default_factory=dict)
    exposure_by_category: dict[str, float] = field(default_factory=dict)
    long_exposure: float = 0.0
    short_exposure: float = 0.0
    daily_pnl: float = 0.0
    peak_equity: float = 0.0
    current_equity: float = 0.0
    drawdown: float = 0.0                  # Drawdown atual (fração)
    drawdown_usd: float = 0.0
    open_orders_count: int = 0
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class LimitCheck:
    """Resultado da verificação de limites."""

    allowed: bool = True
    reason: str = ""
    max_allowed_size: float = float("inf")

    def __bool__(self) -> bool:
        return self.allowed


class RiskLimits:
    """
    Verifica limites de risco antes de permitir uma operação.

    Limites verificados:
    1. Exposição por mercado
    2. Exposição total
    3. Perda diária
    4. Drawdown máximo
    5. Spread / volatilidade anormais
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.state = RiskState()
        self._daily_trades: list[tuple[datetime, float]] = []  # (ts, pnl)

    def update_state(
        self,
        exposure_by_market: dict[str, float],
        daily_pnl: float,
        current_equity: float,
        peak_equity: float,
    ) -> None:
        """Atualiza estado de risco global."""
        self.state.exposure_by_market = exposure_by_market
        self.state.total_exposure = sum(abs(v) for v in exposure_by_market.values())
        self.state.long_exposure = sum(v for v in exposure_by_market.values() if v > 0)
        self.state.short_exposure = abs(sum(v for v in exposure_by_market.values() if v < 0))
        self.state.daily_pnl = daily_pnl
        self.state.current_equity = current_equity
        self.state.peak_equity = max(peak_equity, current_equity)

        if self.state.peak_equity > 0:
            self.state.drawdown = (self.state.peak_equity - current_equity) / self.state.peak_equity
            self.state.drawdown_usd = self.state.peak_equity - current_equity
        self.state.last_updated = datetime.utcnow()

    def check_order(
        self,
        market_id: str,
        size: float,
        side: str,
        spread_bps: float = 0.0,
        volatility: float = 0.0,
    ) -> LimitCheck:
        """
        Verifica se uma nova ordem é permitida pelos limites de risco.

        Returns:
            LimitCheck com allowed=True/False e motivo.
        """
        s = self.settings

        # 1. Drawdown
        if self.state.drawdown >= s.max_drawdown_pct:
            return LimitCheck(
                allowed=False,
                reason=f"Max drawdown atingido: {self.state.drawdown:.1%} >= {s.max_drawdown_pct:.1%}",
                max_allowed_size=0,
            )

        # 2. Perda diária
        if self.state.daily_pnl <= -s.max_daily_loss:
            return LimitCheck(
                allowed=False,
                reason=f"Perda diária máxima: ${self.state.daily_pnl:.2f} <= -${s.max_daily_loss:.2f}",
                max_allowed_size=0,
            )

        # 3. Exposição total
        new_total = self.state.total_exposure + size
        if new_total > s.max_total_exposure:
            remaining = max(0, s.max_total_exposure - self.state.total_exposure)
            if remaining <= 0:
                return LimitCheck(
                    allowed=False,
                    reason=f"Exposição total excedida: ${new_total:.0f} > ${s.max_total_exposure:.0f}",
                    max_allowed_size=0,
                )
            return LimitCheck(
                allowed=True,
                reason=f"Tamanho reduzido para respeitar exposição total",
                max_allowed_size=remaining,
            )

        # 4. Exposição por mercado
        current_market_exp = abs(self.state.exposure_by_market.get(market_id, 0))
        new_market_exp = current_market_exp + size
        if new_market_exp > s.max_position_per_market:
            remaining = max(0, s.max_position_per_market - current_market_exp)
            if remaining <= 0:
                return LimitCheck(
                    allowed=False,
                    reason=f"Exposição máxima por mercado: ${new_market_exp:.0f} > ${s.max_position_per_market:.0f}",
                    max_allowed_size=0,
                )
            return LimitCheck(
                allowed=True,
                reason="Tamanho reduzido para respeitar limite por mercado",
                max_allowed_size=remaining,
            )

        # 5. Spread anormal (risco de execução)
        if spread_bps > 1000:  # > 10%
            return LimitCheck(
                allowed=False,
                reason=f"Spread anormalmente largo: {spread_bps:.0f} bps",
                max_allowed_size=0,
            )

        return LimitCheck(allowed=True)

    def should_reduce_risk(self) -> bool:
        """Retorna True se o sistema deve reduzir risco automaticamente."""
        s = self.settings
        # Reduz se drawdown > 70% do máximo
        if self.state.drawdown > s.max_drawdown_pct * 0.7:
            return True
        # Reduz se perda diária > 70% do máximo
        if self.state.daily_pnl < -s.max_daily_loss * 0.7:
            return True
        return False

    def emergency_stop(self) -> bool:
        """Retorna True se deve parar completamente (emergência)."""
        s = self.settings
        return (
            self.state.drawdown >= s.max_drawdown_pct
            or self.state.daily_pnl <= -s.max_daily_loss
        )

    @property
    def risk_summary(self) -> dict:
        """Resumo de risco para dashboard."""
        return {
            "total_exposure": self.state.total_exposure,
            "long_exposure": self.state.long_exposure,
            "short_exposure": self.state.short_exposure,
            "daily_pnl": self.state.daily_pnl,
            "drawdown_pct": self.state.drawdown,
            "drawdown_usd": self.state.drawdown_usd,
            "markets_active": len(self.state.exposure_by_market),
            "emergency": self.emergency_stop(),
            "reducing_risk": self.should_reduce_risk(),
        }
