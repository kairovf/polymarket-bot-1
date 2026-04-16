"""
Estratégia de Arbitragem Estrutural.

Detecta e explora:
1. YES + NO ≠ 1 após taxas (arbitragem binária)
2. Mercados logicamente relacionados (cross-market)

Arbitragem Binária:
Se YES_price + NO_price < 1 - fees: compra ambos (lucro certo na resolução)
Se YES_price + NO_price > 1 + fees: vende ambos (se possível)

Cross-Market:
Detecta sub-eventos de uma mesma questão (ex: eleição com múltiplos
candidatos) onde a soma das probabilidades deve ser ~1.

Referências:
- Polymarket docs: grupos, implicações, portfolios
- Manski (2006): "Interpreting the Predictions of Prediction Markets"
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from core.types import (
    MarketInfo,
    MarketState,
    Outcome,
    Side,
    Signal,
    SignalType,
)
from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "min_arb_gap_pct": 0.02,        # Gap mínimo para arb binária (2%)
    "fee_rate": 0.02,                # Taxa estimada do Polymarket (2%)
    "order_size": 20.0,              # Tamanho da posição arb (USDC)
    "max_arb_positions": 5,          # Máximo de posições arb simultâneas
    "cross_market_threshold": 0.05,  # Threshold para cross-market arb (5%)
    "ttl_seconds": 300,              # TTL do sinal arb (5 min)
    "use_limit_orders": True,        # Usar limit em vez de market orders
}


class ArbitrageStrategy(BaseStrategy):
    """
    Detecta oportunidades de arbitragem em mercados binários.

    Foco principal: YES + NO ≠ 1 após taxas.
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        merged = {**DEFAULT_PARAMS, **(params or {})}
        super().__init__(name="arbitrage", params=merged)
        self._active_arbs: dict[str, datetime] = {}  # market_id → timestamp

    def generate_signals(self, state: MarketState) -> list[Signal]:
        if not self.enabled:
            return []

        signals: list[Signal] = []

        # ── Arbitragem Binária (YES + NO ≠ 1) ───────────────
        binary_signals = self._check_binary_arb(state)
        signals.extend(binary_signals)

        return signals

    def check_cross_market_arb(
        self, states: list[MarketState]
    ) -> list[Signal]:
        """
        Verifica arbitragem cross-market entre mercados relacionados.

        Recebe lista de estados de mercados que deveriam somar ~1
        (ex: candidatos de uma eleição).
        """
        if len(states) < 2:
            return []

        signals: list[Signal] = []

        # Soma das probabilidades YES de todos os mercados
        total_prob = 0.0
        market_prices: list[tuple[MarketState, float]] = []

        for s in states:
            yes_price = s.yes_price
            if yes_price is None:
                yes_book = s.books.get(Outcome.YES)
                if yes_book and yes_book.mid_price:
                    yes_price = yes_book.mid_price
            if yes_price is not None:
                total_prob += yes_price
                market_prices.append((s, yes_price))

        if not market_prices:
            return []

        # Se soma > 1 + threshold: mercados overpriced (vender todos)
        # Se soma < 1 - threshold: mercados underpriced (comprar todos)
        fee = self.params["fee_rate"]
        threshold = self.params["cross_market_threshold"]
        gap = total_prob - 1.0

        if abs(gap) < threshold + fee:
            return []  # gap insuficiente após taxas

        logger.info(
            "Cross-market arb detectada: soma=%.4f, gap=%.4f (%d mercados)",
            total_prob, gap, len(market_prices),
        )

        if len(self._active_arbs) >= self.params["max_arb_positions"]:
            return []

        size_per = self.params["order_size"] / len(market_prices)

        if gap > threshold + fee:
            # Overpriced: vender YES em todos
            for ms, price in market_prices:
                token_id = ms.info.token_ids.get(Outcome.YES, "")
                if not token_id:
                    continue
                signals.append(self._make_signal(
                    signal_type=SignalType.ARBITRAGE,
                    market_id=ms.info.market_id,
                    token_id=token_id,
                    outcome=Outcome.YES,
                    side=Side.SELL,
                    price=round(price - 0.005, 4),
                    size=size_per,
                    confidence=min(1.0, abs(gap) / 0.1),
                    edge=abs(gap) - fee,
                    ttl_seconds=self.params["ttl_seconds"],
                    metadata={"arb_type": "cross_market_sell", "total_prob": total_prob, "gap": gap},
                ))

        elif gap < -(threshold + fee):
            # Underpriced: comprar YES em todos
            for ms, price in market_prices:
                token_id = ms.info.token_ids.get(Outcome.YES, "")
                if not token_id:
                    continue
                signals.append(self._make_signal(
                    signal_type=SignalType.ARBITRAGE,
                    market_id=ms.info.market_id,
                    token_id=token_id,
                    outcome=Outcome.YES,
                    side=Side.BUY,
                    price=round(price + 0.005, 4),
                    size=size_per,
                    confidence=min(1.0, abs(gap) / 0.1),
                    edge=abs(gap) - fee,
                    ttl_seconds=self.params["ttl_seconds"],
                    metadata={"arb_type": "cross_market_buy", "total_prob": total_prob, "gap": gap},
                ))

        return signals

    def _check_binary_arb(self, state: MarketState) -> list[Signal]:
        """
        Verifica se YES + NO ≠ 1 no mesmo mercado.

        Se buy_yes + buy_no < 1 - 2*fee: compra ambos → lucro certo.
        Se sell_yes + sell_no > 1 + buffer: vende ambos.
        """
        signals: list[Signal] = []

        yes_book = state.books.get(Outcome.YES)
        no_book = state.books.get(Outcome.NO)

        if not yes_book or not no_book:
            return []

        yes_ask = yes_book.best_ask  # preço para comprar YES
        yes_bid = yes_book.best_bid  # preço para vender YES
        no_ask = no_book.best_ask    # preço para comprar NO
        no_bid = no_book.best_bid    # preço para vender NO

        if None in (yes_ask, yes_bid, no_ask, no_bid):
            return []

        fee = self.params["fee_rate"]
        min_gap = self.params["min_arb_gap_pct"]

        # ── Comprar ambos: custo < 1 ────────────────────────
        # Paga yes_ask + no_ask; recebe 1 na resolução
        # Lucro = 1 - (yes_ask + no_ask) - 2*fee
        buy_cost = yes_ask + no_ask
        buy_profit = 1.0 - buy_cost - 2 * fee

        if buy_profit > min_gap:
            logger.info(
                "Arb binária BUY detectada: YES_ask=%.4f + NO_ask=%.4f = %.4f, profit=%.4f",
                yes_ask, no_ask, buy_cost, buy_profit,
            )

            if len(self._active_arbs) < self.params["max_arb_positions"]:
                size = self.params["order_size"] / 2  # metade para cada lado

                # Compra YES
                yes_token = state.info.token_ids.get(Outcome.YES, "")
                if yes_token:
                    signals.append(self._make_signal(
                        signal_type=SignalType.ARBITRAGE,
                        market_id=state.info.market_id,
                        token_id=yes_token,
                        outcome=Outcome.YES,
                        side=Side.BUY,
                        price=round(yes_ask, 4),
                        size=size,
                        confidence=min(1.0, buy_profit / 0.05),
                        edge=buy_profit,
                        ttl_seconds=self.params["ttl_seconds"],
                        metadata={
                            "arb_type": "binary_buy_both",
                            "buy_cost": buy_cost,
                            "expected_profit": buy_profit,
                        },
                    ))

                # Compra NO
                no_token = state.info.token_ids.get(Outcome.NO, "")
                if no_token:
                    signals.append(self._make_signal(
                        signal_type=SignalType.ARBITRAGE,
                        market_id=state.info.market_id,
                        token_id=no_token,
                        outcome=Outcome.NO,
                        side=Side.BUY,
                        price=round(no_ask, 4),
                        size=size,
                        confidence=min(1.0, buy_profit / 0.05),
                        edge=buy_profit,
                        ttl_seconds=self.params["ttl_seconds"],
                        metadata={
                            "arb_type": "binary_buy_both",
                            "buy_cost": buy_cost,
                            "expected_profit": buy_profit,
                        },
                    ))

                self._active_arbs[state.info.market_id] = datetime.utcnow()

        # ── Vender ambos: receita > 1 ───────────────────────
        # Recebe yes_bid + no_bid; obriga-se a pagar 1 na resolução
        # Lucro = (yes_bid + no_bid) - 1 - 2*fee
        sell_revenue = yes_bid + no_bid
        sell_profit = sell_revenue - 1.0 - 2 * fee

        if sell_profit > min_gap:
            logger.info(
                "Arb binária SELL detectada: YES_bid=%.4f + NO_bid=%.4f = %.4f, profit=%.4f",
                yes_bid, no_bid, sell_revenue, sell_profit,
            )

            if len(self._active_arbs) < self.params["max_arb_positions"]:
                size = self.params["order_size"] / 2

                yes_token = state.info.token_ids.get(Outcome.YES, "")
                if yes_token:
                    signals.append(self._make_signal(
                        signal_type=SignalType.ARBITRAGE,
                        market_id=state.info.market_id,
                        token_id=yes_token,
                        outcome=Outcome.YES,
                        side=Side.SELL,
                        price=round(yes_bid, 4),
                        size=size,
                        confidence=min(1.0, sell_profit / 0.05),
                        edge=sell_profit,
                        ttl_seconds=self.params["ttl_seconds"],
                        metadata={
                            "arb_type": "binary_sell_both",
                            "sell_revenue": sell_revenue,
                            "expected_profit": sell_profit,
                        },
                    ))

                no_token = state.info.token_ids.get(Outcome.NO, "")
                if no_token:
                    signals.append(self._make_signal(
                        signal_type=SignalType.ARBITRAGE,
                        market_id=state.info.market_id,
                        token_id=no_token,
                        outcome=Outcome.NO,
                        side=Side.SELL,
                        price=round(no_bid, 4),
                        size=size,
                        confidence=min(1.0, sell_profit / 0.05),
                        edge=sell_profit,
                        ttl_seconds=self.params["ttl_seconds"],
                        metadata={
                            "arb_type": "binary_sell_both",
                            "sell_revenue": sell_revenue,
                            "expected_profit": sell_profit,
                        },
                    ))

                self._active_arbs[state.info.market_id] = datetime.utcnow()

        return signals
