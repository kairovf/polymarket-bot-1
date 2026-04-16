"""Testes para módulo de risco."""

import pytest
from config.settings import Settings
from risk.position_sizer import PositionSizer
from risk.limits import RiskLimits, RiskState


class TestPositionSizer:
    def setup_method(self):
        self.sizer = PositionSizer.__new__(PositionSizer)
        # Mock settings
        self.sizer.settings = type("S", (), {
            "kelly_fraction": 0.25,
            "max_order_size_pct_adv": 0.05,
        })()

    def test_kelly_positive_edge(self):
        size = self.sizer.kelly_size(
            edge=0.10, odds=1.0, bankroll=1000, kelly_fraction=0.25
        )
        # Kelly full = 0.10 / 1.0 = 0.10; quarter = 0.025 * 1000 = 25
        assert size == pytest.approx(25.0, abs=1.0)

    def test_kelly_zero_edge(self):
        size = self.sizer.kelly_size(edge=0.0, odds=1.0, bankroll=1000)
        assert size == 0.0

    def test_kelly_negative_edge(self):
        size = self.sizer.kelly_size(edge=-0.05, odds=1.0, bankroll=1000)
        assert size == 0.0

    def test_kelly_binary(self):
        size = self.sizer.kelly_binary(
            model_prob=0.60, market_price=0.50, bankroll=1000
        )
        # Edge = 0.10; odds = 0.50/0.50 = 1.0; kelly_full = 0.10
        assert size > 0

    def test_kelly_no_edge(self):
        size = self.sizer.kelly_binary(
            model_prob=0.50, market_price=0.50, bankroll=1000
        )
        assert size == 0.0

    def test_liquidity_cap(self):
        size = self.sizer.liquidity_adjusted_size(
            base_size=100, avg_daily_volume=1000, max_pct_adv=0.05
        )
        assert size == 50.0  # 1000 * 0.05 = 50

    def test_volatility_reduces(self):
        size = self.sizer.volatility_adjusted_size(
            base_size=100, current_vol=0.10, baseline_vol=0.05
        )
        # factor = 0.05 / 0.10 = 0.5 → 50
        assert size == pytest.approx(50.0, abs=1.0)


class TestRiskLimits:
    def setup_method(self):
        settings = type("S", (), {
            "max_drawdown_pct": 0.10,
            "max_daily_loss": 50.0,
            "max_total_exposure": 1000.0,
            "max_position_per_market": 100.0,
        })()
        self.limits = RiskLimits(settings)

    def test_allows_within_limits(self):
        self.limits.update_state({}, daily_pnl=0, current_equity=1000, peak_equity=1000)
        check = self.limits.check_order("m1", size=50, side="buy")
        assert check.allowed

    def test_blocks_on_drawdown(self):
        self.limits.update_state({}, daily_pnl=0, current_equity=850, peak_equity=1000)
        # drawdown = 15% > 10% max
        check = self.limits.check_order("m1", size=50, side="buy")
        assert not check.allowed
        assert "drawdown" in check.reason.lower()

    def test_blocks_on_daily_loss(self):
        self.limits.update_state({}, daily_pnl=-60, current_equity=940, peak_equity=1000)
        check = self.limits.check_order("m1", size=50, side="buy")
        assert not check.allowed

    def test_caps_market_exposure(self):
        self.limits.update_state(
            {"m1": 90}, daily_pnl=0, current_equity=1000, peak_equity=1000
        )
        check = self.limits.check_order("m1", size=50, side="buy")
        assert check.allowed
        assert check.max_allowed_size == 10.0  # 100 - 90

    def test_emergency_stop(self):
        self.limits.update_state({}, daily_pnl=-60, current_equity=1000, peak_equity=1000)
        assert self.limits.emergency_stop()
