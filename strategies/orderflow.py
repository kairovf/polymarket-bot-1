"""
Estratégia de Order Flow / Desequilíbrio do Livro.

Usa desequilíbrios no orderbook e fluxo de ordens recentes
como preditores de movimento de curto prazo.

Lógica central:
- OBI alto (muita pressão de compra) → preço tende a subir → compra
- Fluxo líquido de ordens agressivas confirma a direção
- Horizonte curto (minutos) com tamanho pequeno relativo à liquidez

Referências:
- Cont, Kukanov & Stoikov (2014)
- Bouchaud, Farmer & Lillo (2009): "How Markets Slowly Digest Changes in Supply and Demand"
"""

from __future__ import annotations

import logging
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

DEFAULT_PARAMS = {
    "obi_threshold": 0.3,          # OBI mínimo para gerar sinal (0-1)
    "flow_threshold": 0.2,         # Fluxo líquido mínimo (0-1)
    "min_spread_bps": 50,          # Spread mínimo para operar
    "max_spread_bps": 500,         # Spread máximo (muito largo = risco)
    "order_size": 5.0,             # Tamanho base (USDC)
    "max_position": 50.0,          # Posição máxima (USDC)
    "confidence_obi_weight": 0.6,  # Peso do OBI na confiança
    "confidence_flow_weight": 0.4, # Peso do fluxo na confiança
    "ttl_seconds": 60,             # TTL do sinal
    "use_microprice": True,        # Usar microprice em vez de mid
    "price_offset_bps": 20,        # Offset do preço para melhorar fill
}


class OrderFlowStrategy(BaseStrategy):
    """
    Estratégia baseada em desequilíbrio do orderbook e fluxo de ordens.

    Sinais são gerados quando:
    1. OBI (L3 ou L5) excede threshold → indica pressão direcional
    2. Fluxo de ordens agressivas confirma a mesma direção
    3. Spread está dentro de limites aceitáveis

    A confiança do sinal é combinação ponderada de OBI e flow.
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        merged = {**DEFAULT_PARAMS, **(params or {})}
        super().__init__(name="orderflow", params=merged)
        self._positions: dict[str, float] = {}

    def set_position(self, token_id: str, size: float) -> None:
        self._positions[token_id] = size

    def generate_signals(self, state: MarketState) -> list[Signal]:
        if not self.enabled:
            return []

        signals: list[Signal] = []
        features = state.features

        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = state.info.token_ids.get(outcome)
            if not token_id:
                continue

            book = state.books.get(outcome)
            if not book or book.best_bid is None or book.best_ask is None:
                continue

            # Verifica spread
            spread_bps = features.get("spread_bps", 0)
            if spread_bps < self.params["min_spread_bps"]:
                continue  # spread muito apertado, sem edge
            if spread_bps > self.params["max_spread_bps"]:
                continue  # spread muito largo, risco de execução

            # ── Sinais de OBI ────────────────────────────────
            obi = features.get("obi_l3", 0.0)
            wobi = features.get("weighted_obi", 0.0)
            combined_obi = 0.6 * obi + 0.4 * wobi

            # ── Sinais de fluxo ──────────────────────────────
            net_flow = features.get("net_order_flow", 0.0)
            buy_ratio = features.get("aggressive_buy_ratio", 0.5)

            # Verifica se ambos os sinais são direcionais
            obi_thresh = self.params["obi_threshold"]
            flow_thresh = self.params["flow_threshold"]

            # Determina direção
            bullish = combined_obi > obi_thresh and net_flow > flow_thresh
            bearish = combined_obi < -obi_thresh and net_flow < -flow_thresh

            if not bullish and not bearish:
                continue

            side = Side.BUY if bullish else Side.SELL

            # ── Posição atual ────────────────────────────────
            current_pos = self._positions.get(token_id, 0.0)
            max_pos = self.params["max_position"]

            # Não acumula mais na mesma direção
            if side == Side.BUY and current_pos >= max_pos:
                continue
            if side == Side.SELL and current_pos <= -max_pos:
                continue

            # ── Preço ────────────────────────────────────────
            if self.params["use_microprice"]:
                ref_price = features.get("microprice", book.mid_price or 0.0)
            else:
                ref_price = book.mid_price or 0.0

            offset = self.params["price_offset_bps"] / 10_000
            if side == Side.BUY:
                price = ref_price + offset  # paga um pouco mais para garantir fill
            else:
                price = ref_price - offset

            price = max(0.01, min(0.99, round(price, 4)))

            # ── Confiança ────────────────────────────────────
            obi_strength = min(abs(combined_obi) / 0.8, 1.0)
            flow_strength = min(abs(net_flow) / 0.6, 1.0)
            confidence = (
                self.params["confidence_obi_weight"] * obi_strength
                + self.params["confidence_flow_weight"] * flow_strength
            )
            confidence = min(1.0, confidence)

            # ── Edge estimado ────────────────────────────────
            # Edge é proporcional ao desequilíbrio: maior OBI → maior expected move
            edge = abs(combined_obi) * 0.05  # 5% do OBI como proxy de edge

            signals.append(self._make_signal(
                signal_type=SignalType.ORDER_FLOW,
                market_id=state.info.market_id,
                token_id=token_id,
                outcome=outcome,
                side=side,
                price=price,
                size=self.params["order_size"],
                confidence=confidence,
                edge=edge,
                ttl_seconds=self.params["ttl_seconds"],
                metadata={
                    "obi_l3": obi,
                    "weighted_obi": wobi,
                    "combined_obi": combined_obi,
                    "net_flow": net_flow,
                    "buy_ratio": buy_ratio,
                    "spread_bps": spread_bps,
                },
            ))

        return signals
