"""Testes para estratégias."""

import pytest
from datetime import datetime, timedelta

from core.types import (
    MarketInfo, MarketState, OrderBookSnapshot,
    Outcome, PriceLevel, Side, SignalType,
)
from strategies.market_making import MarketMakingStrategy
from strategies.orderflow import OrderFlowStrategy
from strategies.arbitrage import ArbitrageStrategy
from strategies.value_bet import ValueBetStrategy


def _make_state(
    yes_bids=None, yes_asks=None,
    no_bids=None, no_asks=None,
    features=None, volume=50000.0,
) -> MarketState:
    """Helper para criar MarketState para testes."""
    yes_bids = yes_bids or [(0.50, 100), (0.49, 200)]
    yes_asks = yes_asks or [(0.52, 100), (0.53, 200)]
    no_bids = no_bids or [(0.47, 100), (0.46, 200)]
    no_asks = no_asks or [(0.49, 100), (0.50, 200)]

    yes_book = OrderBookSnapshot(
        market_id="m1", token_id="yes_tok", outcome=Outcome.YES,
        timestamp=datetime.utcnow(),
        bids=[PriceLevel(price=p, size=s) for p, s in yes_bids],
        asks=[PriceLevel(price=p, size=s) for p, s in yes_asks],
    )
    no_book = OrderBookSnapshot(
        market_id="m1", token_id="no_tok", outcome=Outcome.NO,
        timestamp=datetime.utcnow(),
        bids=[PriceLevel(price=p, size=s) for p, s in no_bids],
        asks=[PriceLevel(price=p, size=s) for p, s in no_asks],
    )

    info = MarketInfo(
        market_id="m1", condition_id="m1",
        question="Test?", token_ids={Outcome.YES: "yes_tok", Outcome.NO: "no_tok"},
        volume_24h=volume, liquidity=10000,
        end_date=datetime.utcnow() + timedelta(days=30),
    )

    return MarketState(
        info=info,
        timestamp=datetime.utcnow(),
        books={Outcome.YES: yes_book, Outcome.NO: no_book},
        yes_price=0.51,
        no_price=0.48,
        features=features or {},
    )


class TestMarketMaking:
    def test_generates_bid_and_ask(self):
        strategy = MarketMakingStrategy({"order_size": 5.0})
        state = _make_state()
        signals = strategy.generate_signals(state)
        # Deve gerar pelo menos um par bid/ask para YES
        sides = {s.side for s in signals}
        assert Side.BUY in sides
        assert Side.SELL in sides

    def test_disabled_returns_empty(self):
        strategy = MarketMakingStrategy()
        strategy.enabled = False
        signals = strategy.generate_signals(_make_state())
        assert signals == []

    def test_signals_have_correct_type(self):
        strategy = MarketMakingStrategy()
        signals = strategy.generate_signals(_make_state())
        for s in signals:
            assert s.signal_type == SignalType.MARKET_MAKING
            assert s.strategy == "market_making"


class TestArbitrage:
    def test_detects_cheap_binary(self):
        """Quando YES_ask + NO_ask < 1 - fees, deve comprar ambos."""
        strategy = ArbitrageStrategy({"min_arb_gap_pct": 0.01, "fee_rate": 0.01})
        # YES ask = 0.40, NO ask = 0.45 → total = 0.85 < 1 - 0.02 = 0.98
        state = _make_state(
            yes_bids=[(0.38, 100)], yes_asks=[(0.40, 100)],
            no_bids=[(0.43, 100)], no_asks=[(0.45, 100)],
        )
        signals = strategy.generate_signals(state)
        buy_signals = [s for s in signals if s.side == Side.BUY]
        assert len(buy_signals) >= 2  # compra YES e NO

    def test_no_arb_on_fair_price(self):
        """Se YES + NO ≈ 1, sem arb."""
        strategy = ArbitrageStrategy({"min_arb_gap_pct": 0.02, "fee_rate": 0.02})
        state = _make_state(
            yes_bids=[(0.49, 100)], yes_asks=[(0.51, 100)],
            no_bids=[(0.48, 100)], no_asks=[(0.50, 100)],
        )
        signals = strategy.generate_signals(state)
        assert len(signals) == 0


class TestValueBet:
    def test_needs_minimum_volume(self):
        strategy = ValueBetStrategy({"min_volume_24h": 100000})
        state = _make_state(volume=5000)
        signals = strategy.generate_signals(state)
        assert len(signals) == 0

    def test_generates_signal_with_features(self):
        strategy = ValueBetStrategy({
            "min_edge_pct": 0.05,
            "min_volume_24h": 1000,
        })
        features = {
            "mid_price": 0.51,
            "obi_l3": 0.4,
            "momentum": 0.1,
            "aggressive_buy_ratio": 0.7,
            "volatility_ewma": 0.02,
        }
        state = _make_state(features=features, volume=50000)
        signals = strategy.generate_signals(state)
        # Pode ou não gerar sinal dependendo do edge calculado
        for s in signals:
            assert s.signal_type == SignalType.VALUE_BET
