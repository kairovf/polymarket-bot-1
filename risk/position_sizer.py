"""
Dimensionamento de posições.

Implementa:
- Kelly fracionário (quarter/half Kelly)
- Sizing baseado em edge e volatilidade
- Respeito à liquidez do mercado

Fórmula de Kelly para aposta binária:
    f* = (p * b - q) / b
    onde p = probabilidade de ganhar, q = 1-p, b = odds

Com fração de Kelly (f_kelly):
    size = f_kelly * f* * bankroll

Ref: Kelly (1956), Thorp (2006) "The Kelly Criterion in Blackjack, Sports Betting and the Stock Market"
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class PositionSizer:
    """Calcula tamanho ótimo de posição."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def kelly_size(
        self,
        edge: float,
        odds: float,
        bankroll: float,
        *,
        kelly_fraction: Optional[float] = None,
        max_bet_pct: float = 0.05,
    ) -> float:
        """
        Calcula tamanho via Kelly fracionário.

        Args:
            edge: Vantagem estimada (ex: 0.10 = 10%).
            odds: Payout se ganhar (ex: 1.0 para bet binário).
            bankroll: Capital total disponível.
            kelly_fraction: Fração de Kelly (default: config).
            max_bet_pct: Máximo como % do bankroll.

        Returns:
            Tamanho da aposta em USDC.

        Kelly para mercados binários Polymarket:
            Preço = p_implícito; se modelo diz p_real > p_implícito:
            edge = p_real - p_implícito
            odds = (1 / p_implícito) - 1
            f* = (p_real * odds - (1-p_real)) / odds
        """
        frac = kelly_fraction or self.settings.kelly_fraction

        if edge <= 0 or odds <= 0 or bankroll <= 0:
            return 0.0

        # Kelly para aposta binária: f* = edge / odds
        # Derivação: f* = (p*b - q) / b onde edge = p - (1/b+1)
        kelly_full = edge / odds
        kelly_full = max(0.0, kelly_full)  # nunca negativo

        # Aplica fração de Kelly
        kelly_adj = kelly_full * frac

        # Limita ao máximo por aposta
        kelly_adj = min(kelly_adj, max_bet_pct)

        size = kelly_adj * bankroll
        return round(size, 2)

    def kelly_binary(
        self,
        model_prob: float,
        market_price: float,
        bankroll: float,
        *,
        kelly_fraction: Optional[float] = None,
    ) -> float:
        """
        Kelly simplificado para mercado binário Polymarket.

        Args:
            model_prob: Probabilidade estimada pelo modelo.
            market_price: Preço de mercado (probabilidade implícita).
            bankroll: Capital disponível.

        Returns:
            Tamanho em USDC.
        """
        if market_price <= 0 or market_price >= 1:
            return 0.0
        if model_prob <= market_price:
            return 0.0  # sem edge para comprar

        # Para compra de YES a market_price:
        # Se ganhar: recebe 1, pagou market_price → lucro = 1 - market_price
        # Se perder: perde market_price
        # odds = (1 - market_price) / market_price
        odds = (1 - market_price) / market_price
        edge = model_prob - market_price

        return self.kelly_size(edge, odds, bankroll, kelly_fraction=kelly_fraction)

    def liquidity_adjusted_size(
        self,
        base_size: float,
        avg_daily_volume: float,
        *,
        max_pct_adv: Optional[float] = None,
    ) -> float:
        """
        Ajusta tamanho para respeitar liquidez do mercado.

        Nunca ultrapassa max_pct_adv do volume médio diário.
        """
        max_pct = max_pct_adv or self.settings.max_order_size_pct_adv
        max_size = avg_daily_volume * max_pct
        return min(base_size, max_size)

    def volatility_adjusted_size(
        self,
        base_size: float,
        current_vol: float,
        baseline_vol: float = 0.05,
    ) -> float:
        """
        Reduz tamanho quando volatilidade está acima do normal.

        Fator = baseline_vol / max(current_vol, baseline_vol)
        Se vol é 2x a baseline → tamanho é 50%.
        """
        if current_vol <= 0:
            return base_size
        factor = baseline_vol / max(current_vol, baseline_vol)
        return round(base_size * factor, 2)

    def compute_optimal_size(
        self,
        edge: float,
        market_price: float,
        bankroll: float,
        avg_daily_volume: float,
        current_vol: float = 0.0,
    ) -> float:
        """
        Pipeline completo de sizing: Kelly → liquidez → volatilidade.

        Retorna tamanho final ajustado por todos os fatores.
        """
        if market_price <= 0 or market_price >= 1:
            return 0.0

        # 1. Kelly
        odds = (1 - market_price) / market_price if market_price < 1 else 0
        kelly = self.kelly_size(edge, odds, bankroll) if odds > 0 else 0.0

        if kelly <= 0:
            return 0.0

        # 2. Ajuste de liquidez
        liq_adj = self.liquidity_adjusted_size(kelly, avg_daily_volume)

        # 3. Ajuste de volatilidade
        vol_adj = self.volatility_adjusted_size(liq_adj, current_vol)

        # 4. Mínimo operacional
        final = max(1.0, vol_adj) if vol_adj > 0.5 else 0.0

        return round(final, 2)
