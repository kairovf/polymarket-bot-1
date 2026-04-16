"""
Estratégia de Value Bet (Aposta de Valor).

Estima a probabilidade "justa" de cada evento usando um modelo
simples e gera sinal quando diverge significativamente do preço implícito.

Lógica:
1. Modelo estima P(YES) usando features de preço, volume, tendência, tempo
2. Compara com preço implícito do mercado
3. Se edge ≥ threshold: gera sinal proporcional ao edge

O modelo pode ser:
- Regressão logística (default, rápido)
- Gradient boosting (melhor, mais lento para treinar)
- Calibrado via dados históricos de mercados resolvidos

Referências:
- Vaughan Williams (2005): "The Economics of Gambling and Prediction Markets"
- Brier Score para calibração de probabilidades
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any, Optional

import numpy as np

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
    "min_edge_pct": 0.10,        # Edge mínimo para gerar sinal (10%)
    "max_edge_pct": 0.50,        # Edge máximo aceitável (evita erros de modelo)
    "order_size": 10.0,          # Tamanho base (USDC)
    "max_position": 100.0,       # Posição máxima por mercado (USDC)
    "confidence_decay": 0.8,     # Decay da confiança com tempo para expiração
    "model_type": "heuristic",   # "heuristic", "logistic", "gradient_boosting"
    "min_volume_24h": 5000.0,    # Volume mínimo para confiar no modelo
    "ttl_seconds": 300,          # TTL do sinal
    "edge_size_scaling": True,   # Escalar tamanho com edge
}

# ── Features usadas pelo modelo ──────────────────────────────────
MODEL_FEATURES = [
    "mid_price",
    "spread_rel",
    "obi_l3",
    "volatility_ewma",
    "return_1h",
    "momentum",
    "aggressive_buy_ratio",
    "hours_to_expiry",
    "time_decay_factor",
    "depth_ratio",
]


class ValueBetStrategy(BaseStrategy):
    """
    Estima probabilidade justa e aposta quando há edge suficiente.
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        merged = {**DEFAULT_PARAMS, **(params or {})}
        super().__init__(name="value_bet", params=merged)
        self._model: Optional[Any] = None
        self._model_trained: bool = False
        self._positions: dict[str, float] = {}

    def set_position(self, token_id: str, size: float) -> None:
        self._positions[token_id] = size

    # ── Modelo ───────────────────────────────────────────────────

    def train_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: Optional[str] = None,
    ) -> None:
        """
        Treina o modelo de probabilidade com dados históricos.

        Args:
            X: Features (n_samples, n_features) – colunas = MODEL_FEATURES
            y: Labels (0/1 – mercado resolveu YES ou NO)
            model_type: "logistic" ou "gradient_boosting"
        """
        mtype = model_type or self.params["model_type"]

        if mtype == "logistic":
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.linear_model import LogisticRegression

            base = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            self._model = CalibratedClassifierCV(base, cv=3, method="isotonic")
            self._model.fit(X, y)
            self._model_trained = True
            logger.info("Modelo logístico treinado com %d amostras", len(y))

        elif mtype == "gradient_boosting":
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.ensemble import GradientBoostingClassifier

            base = GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
            )
            self._model = CalibratedClassifierCV(base, cv=3, method="isotonic")
            self._model.fit(X, y)
            self._model_trained = True
            logger.info("Modelo gradient boosting treinado com %d amostras", len(y))

        else:
            logger.info("Usando modelo heurístico (sem treinamento)")

    def _predict_probability(self, features: dict[str, float]) -> float:
        """
        Prevê P(YES) dado as features.

        Se modelo treinado: usa predict_proba
        Se heurístico: usa combinação ponderada de features
        """
        if self._model_trained and self._model is not None:
            x = np.array([[features.get(f, 0.0) for f in MODEL_FEATURES]])
            proba = self._model.predict_proba(x)
            return float(proba[0][1])  # P(YES)

        # ── Modelo heurístico ────────────────────────────────
        # Usa o mid price como base e ajusta com sinais
        mid = features.get("mid_price", 0.5)
        obi = features.get("obi_l3", 0.0)
        momentum = features.get("momentum", 0.0)
        flow = features.get("aggressive_buy_ratio", 0.5)
        vol = features.get("volatility_ewma", 0.0)

        # Ajuste: OBI positivo → probabilidade ligeiramente maior
        obi_adj = obi * 0.03  # max ±3%
        # Momentum positivo → probabilidade maior
        mom_adj = momentum * 0.5  # scaling
        # Fluxo de compra > 0.5 → pressão de alta
        flow_adj = (flow - 0.5) * 0.04  # max ±2%

        # Penaliza alta volatilidade (incerteza)
        vol_penalty = vol * 0.1

        adjusted = mid + obi_adj + mom_adj + flow_adj
        # Clamp
        adjusted = max(0.01, min(0.99, adjusted))

        return adjusted

    # ── Geração de Sinais ────────────────────────────────────────

    def generate_signals(self, state: MarketState) -> list[Signal]:
        if not self.enabled:
            return []

        # Verifica volume mínimo
        if state.info.volume_24h < self.params["min_volume_24h"]:
            return []

        signals: list[Signal] = []
        features = state.features

        for outcome in [Outcome.YES, Outcome.NO]:
            token_id = state.info.token_ids.get(outcome)
            if not token_id:
                continue

            book = state.books.get(outcome)
            if not book or book.mid_price is None:
                continue

            # Preço implícito do mercado
            market_price = book.mid_price

            # Probabilidade estimada pelo modelo
            if outcome == Outcome.YES:
                model_prob = self._predict_probability(features)
            else:
                model_prob = 1.0 - self._predict_probability(features)

            # Edge = modelo - mercado (para BUY)
            edge = model_prob - market_price

            min_edge = self.params["min_edge_pct"]
            max_edge = self.params["max_edge_pct"]

            # Verifica se edge é significativo
            if abs(edge) < min_edge:
                continue

            # Edge muito grande pode indicar erro do modelo
            if abs(edge) > max_edge:
                logger.debug(
                    "Edge muito grande (%.2f%%) em %s %s – ignorando",
                    edge * 100, state.info.market_id[:8], outcome.value,
                )
                continue

            # Direção
            if edge > 0:
                side = Side.BUY  # modelo diz que está barato
                price = min(market_price + 0.01, 0.99)
            else:
                side = Side.SELL  # modelo diz que está caro
                price = max(market_price - 0.01, 0.01)
                edge = abs(edge)

            # Verifica posição atual
            current_pos = self._positions.get(token_id, 0.0)
            max_pos = self.params["max_position"]
            if side == Side.BUY and current_pos >= max_pos:
                continue
            if side == Side.SELL and current_pos <= -max_pos:
                continue

            # Tamanho (opcionalmente escalado pelo edge)
            size = self.params["order_size"]
            if self.params["edge_size_scaling"]:
                # Escala linearmente: edge mínimo → 50%, edge máximo → 100%
                scale = 0.5 + 0.5 * ((edge - min_edge) / (max_edge - min_edge))
                size *= min(scale, 1.0)

            # Confiança: maior edge + modelo treinado → mais confiante
            base_conf = min(1.0, edge / 0.20)  # normaliza edge para confiança
            if self._model_trained:
                base_conf *= 1.1  # bônus por ter modelo treinado
            base_conf = min(1.0, base_conf)

            price = round(price, 4)

            signals.append(self._make_signal(
                signal_type=SignalType.VALUE_BET,
                market_id=state.info.market_id,
                token_id=token_id,
                outcome=outcome,
                side=side,
                price=price,
                size=round(size, 2),
                confidence=round(base_conf, 3),
                edge=round(edge, 4),
                ttl_seconds=self.params["ttl_seconds"],
                metadata={
                    "model_prob": round(model_prob, 4),
                    "market_price": round(market_price, 4),
                    "model_type": self.params["model_type"],
                    "model_trained": self._model_trained,
                },
            ))

        return signals
