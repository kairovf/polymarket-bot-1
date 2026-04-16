"""
Risk Manager central.

Recebe sinais das estratégias e filtra/ajusta com base em:
- Limites de exposição (RiskLimits)
- Dimensionamento de posição (PositionSizer)
- Estado atual do portfolio

Fluxo:
    Strategies → Signals → RiskManager.process() → Filtered OrderRequests
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from config.settings import Settings, get_settings
from core.types import OrderRequest, Signal, Side
from risk.limits import RiskLimits, RiskState
from risk.position_sizer import PositionSizer

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Gerenciador de risco central.

    Responsabilidades:
    1. Filtra sinais que violam limites
    2. Ajusta tamanho das ordens (Kelly + liquidez + vol)
    3. Monitora drawdown e perda diária
    4. Dispara modo de emergência se necessário
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.limits = RiskLimits(self.settings)
        self.sizer = PositionSizer(self.settings)
        self._bankroll: float = self.settings.max_total_exposure
        self._daily_pnl: float = 0.0
        self._peak_equity: float = self._bankroll
        self._positions: dict[str, float] = {}  # market_id → net exposure
        self._emergency_mode: bool = False

    @property
    def is_emergency(self) -> bool:
        return self._emergency_mode

    def update_portfolio(
        self,
        positions: dict[str, float],
        daily_pnl: float,
        current_equity: float,
    ) -> None:
        """
        Atualiza estado do portfolio.
        Chamado periodicamente pelo loop principal.
        """
        self._positions = positions
        self._daily_pnl = daily_pnl
        self._peak_equity = max(self._peak_equity, current_equity)
        self._bankroll = current_equity

        self.limits.update_state(
            exposure_by_market=positions,
            daily_pnl=daily_pnl,
            current_equity=current_equity,
            peak_equity=self._peak_equity,
        )

        if self.limits.emergency_stop():
            if not self._emergency_mode:
                logger.critical(
                    "🚨 MODO DE EMERGÊNCIA ATIVADO! Drawdown=%.1f%%, P&L diário=$%.2f",
                    self.limits.state.drawdown * 100,
                    daily_pnl,
                )
                self._emergency_mode = True

    def process_signals(
        self,
        signals: list[Signal],
        market_volumes: Optional[dict[str, float]] = None,
        market_volatilities: Optional[dict[str, float]] = None,
    ) -> list[OrderRequest]:
        """
        Filtra e converte sinais em OrderRequests respeitando limites.

        Args:
            signals: Sinais gerados pelas estratégias.
            market_volumes: Volume 24h por market_id (para sizing de liquidez).
            market_volatilities: Volatilidade por market_id (para sizing de vol).

        Returns:
            Lista de OrderRequests aprovados pelo risk manager.
        """
        if self._emergency_mode:
            logger.warning("Modo de emergência: todos os sinais rejeitados")
            return []

        volumes = market_volumes or {}
        vols = market_volatilities or {}

        approved: list[OrderRequest] = []

        # Ordena por confiança (prioriza sinais mais fortes)
        sorted_signals = sorted(signals, key=lambda s: s.confidence, reverse=True)

        for signal in sorted_signals:
            # 1. Verifica edge mínimo
            if signal.edge < self.settings.min_edge_pct:
                logger.debug(
                    "Sinal rejeitado (edge baixo): %s edge=%.3f < %.3f",
                    signal.strategy, signal.edge, self.settings.min_edge_pct,
                )
                continue

            # 2. Verifica limites
            spread_bps = signal.metadata.get("spread_bps", 0.0)
            vol = vols.get(signal.market_id, 0.0)

            check = self.limits.check_order(
                market_id=signal.market_id,
                size=signal.size,
                side=signal.side.value,
                spread_bps=spread_bps,
                volatility=vol,
            )

            if not check.allowed:
                logger.debug("Sinal rejeitado (limite): %s – %s", signal.strategy, check.reason)
                continue

            # 3. Ajusta tamanho
            target_size = signal.size

            # Aplica limite de tamanho do risk check
            if check.max_allowed_size < target_size:
                target_size = check.max_allowed_size

            # Kelly sizing
            if signal.edge > 0 and signal.price > 0:
                kelly = self.sizer.kelly_binary(
                    model_prob=signal.price + signal.edge if signal.side == Side.BUY else signal.price - signal.edge,
                    market_price=signal.price,
                    bankroll=self._bankroll,
                )
                if kelly > 0:
                    target_size = min(target_size, kelly)

            # Ajuste de liquidez
            adv = volumes.get(signal.market_id, 10000.0)
            target_size = self.sizer.liquidity_adjusted_size(target_size, adv)

            # Ajuste de volatilidade
            if vol > 0:
                target_size = self.sizer.volatility_adjusted_size(target_size, vol)

            # Modo de redução de risco
            if self.limits.should_reduce_risk():
                target_size *= 0.5
                logger.info("Risco elevado: tamanho reduzido 50%%")

            # Tamanho mínimo
            if target_size < 1.0:
                continue

            # 4. Cria OrderRequest
            order = OrderRequest(
                signal=signal,
                market_id=signal.market_id,
                token_id=signal.token_id,
                side=signal.side,
                price=signal.price,
                size=round(target_size, 2),
                max_slippage_bps=self.settings.max_slippage_bps,
            )
            approved.append(order)

        logger.info(
            "Risk: %d/%d sinais aprovados (exposure=$%.0f, daily_pnl=$%.2f)",
            len(approved), len(signals),
            self.limits.state.total_exposure, self._daily_pnl,
        )

        return approved

    def reset_daily(self) -> None:
        """Reset de contadores diários (chamado na virada do dia)."""
        self._daily_pnl = 0.0
        self._emergency_mode = False
        logger.info("Contadores diários resetados")

    def force_emergency(self) -> None:
        """Força modo de emergência (botão de pânico)."""
        self._emergency_mode = True
        logger.critical("🚨 Emergência forçada manualmente!")

    def clear_emergency(self) -> None:
        """Limpa modo de emergência."""
        self._emergency_mode = False
        logger.info("Modo de emergência desativado")

    @property
    def risk_summary(self) -> dict:
        """Resumo completo para dashboard."""
        return {
            **self.limits.risk_summary,
            "bankroll": self._bankroll,
            "emergency_mode": self._emergency_mode,
            "positions_count": len(self._positions),
        }
