"""Testes para o módulo de features."""

import pytest
from datetime import datetime

from core.features import (
    FeatureEngine,
    VolatilityTracker,
    OrderFlowTracker,
    compute_obi,
    compute_weighted_obi,
    compute_microprice,
)
from core.types import OrderBookSnapshot, Outcome, PriceLevel


def _make_book(
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        market_id="test",
        token_id="tok_1",
        outcome=Outcome.YES,
        timestamp=datetime.utcnow(),
        bids=[PriceLevel(price=p, size=s) for p, s in bids],
        asks=[PriceLevel(price=p, size=s) for p, s in asks],
    )


class TestOBI:
    def test_balanced_book(self):
        """OBI = 0 quando bid e ask volumes são iguais."""
        bids = [PriceLevel(price=0.50, size=100)]
        asks = [PriceLevel(price=0.52, size=100)]
        assert compute_obi(bids, asks, levels=1) == 0.0

    def test_heavy_bids(self):
        """OBI positivo quando bids dominam."""
        bids = [PriceLevel(price=0.50, size=200)]
        asks = [PriceLevel(price=0.52, size=50)]
        obi = compute_obi(bids, asks, levels=1)
        assert obi > 0
        assert abs(obi - 0.6) < 0.01  # (200-50)/(200+50) = 0.6

    def test_heavy_asks(self):
        """OBI negativo quando asks dominam."""
        bids = [PriceLevel(price=0.50, size=50)]
        asks = [PriceLevel(price=0.52, size=200)]
        obi = compute_obi(bids, asks, levels=1)
        assert obi < 0

    def test_empty_book(self):
        assert compute_obi([], [], levels=1) == 0.0

    def test_multiple_levels(self):
        bids = [PriceLevel(price=0.50, size=100), PriceLevel(price=0.49, size=80)]
        asks = [PriceLevel(price=0.52, size=50), PriceLevel(price=0.53, size=60)]
        obi = compute_obi(bids, asks, levels=2)
        # (100+80 - 50-60) / (100+80+50+60) = 70/290 ≈ 0.241
        assert 0.20 < obi < 0.28


class TestMicroprice:
    def test_equal_sizes(self):
        """Com sizes iguais, microprice = mid price."""
        bid = PriceLevel(price=0.50, size=100)
        ask = PriceLevel(price=0.52, size=100)
        mp = compute_microprice(bid, ask)
        assert abs(mp - 0.51) < 0.001

    def test_heavy_ask_size(self):
        """Mais volume no ask puxa microprice para o bid (pressão de venda)."""
        bid = PriceLevel(price=0.50, size=50)
        ask = PriceLevel(price=0.52, size=200)
        mp = compute_microprice(bid, ask)
        # microprice mais perto do bid
        assert mp < 0.51


class TestVolatilityTracker:
    def test_basic_volatility(self):
        vt = VolatilityTracker(decay=0.94)
        prices = [0.50, 0.51, 0.49, 0.52, 0.48, 0.53, 0.50]
        for p in prices:
            vt.update(p)
        assert vt.ewma_volatility > 0

    def test_zero_volatility(self):
        vt = VolatilityTracker()
        vt.update(0.50)
        assert vt.ewma_volatility == 0.0  # precisa de pelo menos 2 prices


class TestOrderFlowTracker:
    def test_all_buys(self):
        ft = OrderFlowTracker()
        ft.add_trade(0.50, 10, is_buy=True)
        ft.add_trade(0.51, 10, is_buy=True)
        ft.add_trade(0.52, 10, is_buy=True)
        assert ft.aggressive_buy_ratio(window_minutes=60) == 1.0
        assert ft.net_flow(window_minutes=60) == 1.0

    def test_balanced_flow(self):
        ft = OrderFlowTracker()
        ft.add_trade(0.50, 10, is_buy=True)
        ft.add_trade(0.50, 10, is_buy=False)
        assert abs(ft.net_flow(window_minutes=60)) < 0.01


class TestFeatureEngine:
    def test_compute_produces_features(self):
        engine = FeatureEngine()
        book = _make_book(
            bids=[(0.50, 100), (0.49, 80)],
            asks=[(0.52, 90), (0.53, 70)],
        )
        engine.update_price("tok_1", 0.50)
        engine.update_price("tok_1", 0.51)

        fs = engine.compute("tok_1", book)
        d = fs.to_dict()

        assert "obi_l1" in d
        assert "spread_abs" in d
        assert "mid_price" in d
        assert d["mid_price"] == pytest.approx(0.51, abs=0.01)
        assert d["spread_abs"] == pytest.approx(0.02, abs=0.01)
