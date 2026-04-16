"""Testes para módulos de execução."""

import pytest
from datetime import datetime

from core.types import (
    OrderBookSnapshot, OrderRequest, OrderStatus,
    Outcome, PriceLevel, Side, Signal, SignalType,
)
from execution.simulator import ExecutionSimulator, FillSimConfig


def _make_signal(**kwargs) -> Signal:
    defaults = dict(
        strategy="test", signal_type=SignalType.VALUE_BET,
        market_id="m1", token_id="tok1", outcome=Outcome.YES,
        side=Side.BUY, price=0.50, size=10, confidence=0.8,
    )
    defaults.update(kwargs)
    return Signal(**defaults)


def _make_request(price=0.50, size=10, side=Side.BUY, slippage=100) -> OrderRequest:
    return OrderRequest(
        signal=_make_signal(price=price, size=size, side=side),
        market_id="m1", token_id="tok1",
        side=side, price=price, size=size,
        max_slippage_bps=slippage,
    )


def _make_book(bids, asks) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        market_id="m1", token_id="tok1", outcome=Outcome.YES,
        timestamp=datetime.utcnow(),
        bids=[PriceLevel(price=p, size=s) for p, s in bids],
        asks=[PriceLevel(price=p, size=s) for p, s in asks],
    )


class TestSimpleFill:
    def test_buy_fills_with_slippage(self):
        sim = ExecutionSimulator(FillSimConfig(base_slippage_bps=10, use_book_depth=False))
        req = _make_request(price=0.50, size=10)
        result = sim.simulate_fill(req)
        assert result.status == OrderStatus.FILLED
        assert result.filled_size == 10
        assert result.filled_price > 0.50  # slippage increases buy price

    def test_sell_fills_with_slippage(self):
        sim = ExecutionSimulator(FillSimConfig(base_slippage_bps=10, use_book_depth=False))
        req = _make_request(price=0.50, size=10, side=Side.SELL)
        result = sim.simulate_fill(req)
        assert result.status == OrderStatus.FILLED
        assert result.filled_price < 0.50


class TestBookFill:
    def test_full_fill_on_deep_book(self):
        sim = ExecutionSimulator(FillSimConfig(use_book_depth=True))
        book = _make_book(
            bids=[(0.49, 100)],
            asks=[(0.51, 50), (0.52, 50)],
        )
        req = _make_request(price=0.55, size=20, slippage=1000)
        result = sim.simulate_fill(req, book)
        assert result.status == OrderStatus.FILLED
        assert result.filled_size == 20

    def test_partial_fill_on_thin_book(self):
        sim = ExecutionSimulator(FillSimConfig(use_book_depth=True))
        book = _make_book(
            bids=[(0.49, 5)],
            asks=[(0.51, 5)],
        )
        req = _make_request(price=0.55, size=20, slippage=1000)
        result = sim.simulate_fill(req, book)
        assert result.status == OrderStatus.PARTIALLY_FILLED
        assert result.filled_size == 5
        assert result.remaining_size == 15

    def test_reject_on_slippage(self):
        sim = ExecutionSimulator(FillSimConfig(use_book_depth=True))
        book = _make_book(
            bids=[(0.49, 100)],
            asks=[(0.60, 100)],  # ask muito longe
        )
        req = _make_request(price=0.50, size=10, slippage=50)  # 50 bps max
        result = sim.simulate_fill(req, book)
        assert result.status == OrderStatus.REJECTED

    def test_slippage_estimation(self):
        sim = ExecutionSimulator()
        book = _make_book(
            bids=[(0.49, 100)],
            asks=[(0.51, 10), (0.55, 90)],
        )
        slip = sim.estimate_slippage(Side.BUY, 20, book)
        assert slip > 0  # should have positive slippage
