"""
Estratégia de Market Making com controle de estoque.

Coloca ordens de compra e venda ao redor do mid price,
ajustando o spread e posição com base no inventário.

Inspirado em:
- Avellaneda & Stoikov (2008): "High-frequency trading in a limit order book"
- Guéant, Lehalle & Fernandez-Tapia (2012): "Optimal Market Making"

O market maker ganha o spread e gerencia risco via:
1. Ajuste de cotações quando inventário fica desequilibrado
2. Alargamento do spread quando volatilidade aumenta
3. Respeito a limites de posição máxima
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Optional

from core.types import (
    MarketState,
    Outcome,
    Side,
    Signal,
    SignalType,
)
from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# Parâmetros default
DEFAULT_PARAMS = {
    "target_spread_bps": 300,     # Spread-alvo em bps (3%)
    "min_spread_bps": 100,        # Spread mínimo (1%)
    "max_spread_bps": 1000,       # Spread máximo (10%)
    "order_size": 10.0,           # Tamanho base da ordem (USDC)
    "max_inventory": 100.0,       # Inventário máximo por lado (USDC)
    "inventory_skew": 0.5,        # Quanto o inventário influencia o skew (0-1)
    "volatility_mult": 2.0,       # Multiplicador de vol para spread
    "refresh_interval_s": 30,     # Intervalo de refresh das cotações
    "min_depth_ratio": 0.1,       # Profundidade mínima para operar
}


class MarketMakingStrategy(BaseStrategy):
    """
    Market Making com controle de inventário estilo Avellaneda-Stoikov.

    Lógica:
    1. Calcula spread ótimo = max(target_spread, f(volatility))
    2. Ajusta bid/ask com skew baseado no inventário
       - Se inventário longo: baixa o ask para vender mais
       - Se inventário curto: sobe o bid para comprar mais
    3. Gera par de sinais (buy + sell) ao redor do mid ajustado
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        merged = {**DEFAULT_PARAMS, **(params or {})}
        super().__init__(name="market_making", params=merged)
        self._inventory: dict[str, float] = {}  # token_id → posição líquida
        self._last_refresh: dict[str, datetime] = {}

    def set_inventory(self, token_id: str, position: float) -> None:
        """Atualiza inventário externo (chamado pelo risk manager)."""
        self._inventory[token_id] = position

    def generate_signals(self, state: MarketState) -> list[Signal]:
        if not self.enabled:
            return []

        signals: list[Signal] = []

        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = state.info.token_ids.get(outcome)
            if not token_id:
                continue

            book = state.books.get(outcome)
            if not book or book.best_bid is None or book.best_ask is None:
                continue

            # Verifica profundidade mínima
            bid_depth = sum(b.size for b in book.bids[:3])
            ask_depth = sum(a.size for a in book.asks[:3])
            if bid_depth == 0 or ask_depth == 0:
                continue
            if min(bid_depth, ask_depth) / max(bid_depth, ask_depth) < self.params["min_depth_ratio"]:
                continue

            mid = book.mid_price
            if not mid or mid <= 0.01 or mid >= 0.99:
                continue  # evita extremos

            # ── Calcula spread ótimo ─────────────────────────
            vol = state.features.get("volatility_ewma", 0.0)
            base_spread_pct = self.params["target_spread_bps"] / 10_000
            vol_spread = vol * self.params["volatility_mult"]
            spread_pct = max(
                base_spread_pct,
                vol_spread,
                self.params["min_spread_bps"] / 10_000,
            )
            spread_pct = min(spread_pct, self.params["max_spread_bps"] / 10_000)
            half_spread = spread_pct / 2

            # ── Skew por inventário ──────────────────────────
            # Inventário positivo = comprado demais → skew para vender
            inventory = self._inventory.get(token_id, 0.0)
            max_inv = self.params["max_inventory"]
            inv_ratio = inventory / max_inv if max_inv > 0 else 0.0
            inv_ratio = max(-1.0, min(1.0, inv_ratio))  # clamp

            skew = inv_ratio * self.params["inventory_skew"] * half_spread

            # ── Preços de cotação ────────────────────────────
            bid_price = mid - half_spread - skew
            ask_price = mid + half_spread - skew

            # Clamp para [0.01, 0.99]
            bid_price = max(0.01, min(0.99, bid_price))
            ask_price = max(0.01, min(0.99, ask_price))

            # Garante bid < ask
            if bid_price >= ask_price:
                continue

            # ── Tamanho ──────────────────────────────────────
            order_size = self.params["order_size"]
            # Reduz tamanho se perto do limite de inventário
            remaining_capacity = max_inv - abs(inventory)
            if remaining_capacity < order_size:
                order_size = max(1.0, remaining_capacity)

            # ── Gera sinais ──────────────────────────────────
            confidence = max(0.3, 1.0 - abs(inv_ratio))  # menos confiante quando desequilibrado

            # Bid (compra)
            if inventory < max_inv:
                signals.append(self._make_signal(
                    signal_type=SignalType.MARKET_MAKING,
                    market_id=state.info.market_id,
                    token_id=token_id,
                    outcome=outcome,
                    side=Side.BUY,
                    price=round(bid_price, 4),
                    size=order_size,
                    confidence=confidence,
                    edge=half_spread,
                    ttl_seconds=self.params["refresh_interval_s"],
                    metadata={
                        "mid": mid,
                        "spread_pct": spread_pct,
                        "inventory": inventory,
                        "skew": skew,
                    },
                ))

            # Ask (venda)
            if inventory > -max_inv:
                signals.append(self._make_signal(
                    signal_type=SignalType.MARKET_MAKING,
                    market_id=state.info.market_id,
                    token_id=token_id,
                    outcome=outcome,
                    side=Side.SELL,
                    price=round(ask_price, 4),
                    size=order_size,
                    confidence=confidence,
                    edge=half_spread,
                    ttl_seconds=self.params["refresh_interval_s"],
                    metadata={
                        "mid": mid,
                        "spread_pct": spread_pct,
                        "inventory": inventory,
                        "skew": skew,
                    },
                ))

        return signals
