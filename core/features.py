"""
Engenharia de Features para estratégias quantitativas.

Calcula features a partir do estado de mercado (orderbook, candles, trades):
- Order Book Imbalance (OBI) em múltiplos níveis
- Spread absoluto e relativo
- Volatilidade intradiária (EWMA)
- Tendência (retornos em múltiplas janelas)
- Fluxo de ordens agressivas
- Profundidade e pressão

Referências:
- Cont, Kukanov & Stoikov (2014): "The Price Impact of Order Book Events"
- Cartea, Jaimungal & Penalva (2015): "Algorithmic and High-Frequency Trading"
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from core.types import Candle, OrderBookSnapshot, Outcome, PriceLevel

logger = logging.getLogger(__name__)


@dataclass
class FeatureSet:
    """Conjunto de features calculadas para um mercado/token."""

    timestamp: datetime
    token_id: str

    # ── Orderbook features ───────────────────────────────────────
    obi_l1: float = 0.0          # Order Book Imbalance nível 1
    obi_l3: float = 0.0          # OBI níveis 1-3
    obi_l5: float = 0.0          # OBI níveis 1-5
    weighted_obi: float = 0.0    # OBI ponderado por proximidade ao mid

    # ── Spread ───────────────────────────────────────────────────
    spread_abs: float = 0.0      # Spread absoluto (ask - bid)
    spread_rel: float = 0.0      # Spread relativo (spread / mid)
    spread_bps: float = 0.0      # Spread em basis points

    # ── Preço ────────────────────────────────────────────────────
    mid_price: float = 0.0
    microprice: float = 0.0      # Preço ponderado por volume L1

    # ── Profundidade ─────────────────────────────────────────────
    bid_depth_total: float = 0.0
    ask_depth_total: float = 0.0
    depth_ratio: float = 0.0     # bid_depth / ask_depth

    # ── Volatilidade ─────────────────────────────────────────────
    volatility_ewma: float = 0.0     # Volatilidade EWMA dos retornos
    volatility_realized: float = 0.0  # Volatilidade realizada (janela)

    # ── Tendência ────────────────────────────────────────────────
    return_5m: float = 0.0
    return_15m: float = 0.0
    return_1h: float = 0.0
    momentum: float = 0.0       # Média ponderada dos retornos

    # ── Fluxo de ordens ──────────────────────────────────────────
    aggressive_buy_ratio: float = 0.5  # Fração de market buys vs total
    net_order_flow: float = 0.0        # buys - sells normalizado
    flow_imbalance: float = 0.0        # Desequilíbrio cumulativo recente

    # ── Tempo ────────────────────────────────────────────────────
    hours_to_expiry: float = 0.0
    time_decay_factor: float = 1.0  # 1/(1 + days_to_expiry)

    def to_dict(self) -> dict[str, float]:
        """Converte para dict de features (para modelos ML)."""
        return {
            "obi_l1": self.obi_l1,
            "obi_l3": self.obi_l3,
            "obi_l5": self.obi_l5,
            "weighted_obi": self.weighted_obi,
            "spread_abs": self.spread_abs,
            "spread_rel": self.spread_rel,
            "spread_bps": self.spread_bps,
            "mid_price": self.mid_price,
            "microprice": self.microprice,
            "bid_depth_total": self.bid_depth_total,
            "ask_depth_total": self.ask_depth_total,
            "depth_ratio": self.depth_ratio,
            "volatility_ewma": self.volatility_ewma,
            "volatility_realized": self.volatility_realized,
            "return_5m": self.return_5m,
            "return_15m": self.return_15m,
            "return_1h": self.return_1h,
            "momentum": self.momentum,
            "aggressive_buy_ratio": self.aggressive_buy_ratio,
            "net_order_flow": self.net_order_flow,
            "flow_imbalance": self.flow_imbalance,
            "hours_to_expiry": self.hours_to_expiry,
            "time_decay_factor": self.time_decay_factor,
        }


# ── Calculadores de Features ─────────────────────────────────────


def compute_obi(
    bids: list[PriceLevel], asks: list[PriceLevel], levels: int = 5
) -> float:
    """
    Order Book Imbalance (OBI).

    OBI = (bid_volume - ask_volume) / (bid_volume + ask_volume)
    Varia de -1 (pressão de venda) a +1 (pressão de compra).

    Ref: Cont et al. (2014) – desequilíbrio do livro é preditor
    significativo de mudanças de preço de curto prazo.
    """
    bid_vol = sum(b.size for b in bids[:levels])
    ask_vol = sum(a.size for a in asks[:levels])
    total = bid_vol + ask_vol
    if total == 0:
        return 0.0
    return (bid_vol - ask_vol) / total


def compute_weighted_obi(
    bids: list[PriceLevel], asks: list[PriceLevel], mid: float, levels: int = 5
) -> float:
    """
    OBI ponderado pela proximidade ao mid price.

    Níveis mais próximos do mid recebem peso maior,
    pois têm mais impacto imediato na execução.
    """
    if mid <= 0:
        return 0.0

    def weighted_vol(side: list[PriceLevel]) -> float:
        total = 0.0
        for lvl in side[:levels]:
            distance = abs(lvl.price - mid)
            weight = 1.0 / (1.0 + distance * 100)  # decay com distância
            total += lvl.size * weight
        return total

    bid_wv = weighted_vol(bids)
    ask_wv = weighted_vol(asks)
    total = bid_wv + ask_wv
    if total == 0:
        return 0.0
    return (bid_wv - ask_wv) / total


def compute_microprice(
    best_bid: PriceLevel, best_ask: PriceLevel
) -> float:
    """
    Microprice: média do mid ponderada pelo volume oposto.

    microprice = (bid_price * ask_size + ask_price * bid_size) / (bid_size + ask_size)

    Mais responsivo que o mid price simples; reflete pressão
    de liquidez iminente.
    """
    total_size = best_bid.size + best_ask.size
    if total_size == 0:
        return (best_bid.price + best_ask.price) / 2
    return (best_bid.price * best_ask.size + best_ask.price * best_bid.size) / total_size


class VolatilityTracker:
    """
    Rastreador de volatilidade com EWMA (Exponentially Weighted Moving Average).

    Usa a fórmula de RiskMetrics:
        σ²_t = λ * σ²_{t-1} + (1-λ) * r²_t

    onde λ (decay) tipicamente = 0.94 para dados diários,
    ajustado para dados de alta frequência.
    """

    def __init__(self, decay: float = 0.97, max_history: int = 500) -> None:
        self.decay = decay
        self._prices: deque[tuple[datetime, float]] = deque(maxlen=max_history)
        self._ewma_var: float = 0.0
        self._initialized: bool = False

    def update(self, price: float, timestamp: Optional[datetime] = None) -> None:
        ts = timestamp or datetime.utcnow()
        self._prices.append((ts, price))

        if len(self._prices) < 2:
            return

        prev_price = self._prices[-2][1]
        if prev_price > 0:
            ret = math.log(price / prev_price)
            if self._initialized:
                self._ewma_var = self.decay * self._ewma_var + (1 - self.decay) * ret * ret
            else:
                self._ewma_var = ret * ret
                self._initialized = True

    @property
    def ewma_volatility(self) -> float:
        """Volatilidade EWMA (desvio padrão)."""
        return math.sqrt(self._ewma_var) if self._ewma_var > 0 else 0.0

    def realized_volatility(self, window_minutes: int = 60) -> float:
        """Volatilidade realizada em uma janela de tempo."""
        if len(self._prices) < 3:
            return 0.0

        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        prices = [p for ts, p in self._prices if ts >= cutoff]

        if len(prices) < 3:
            return 0.0

        returns = []
        for i in range(1, len(prices)):
            if prices[i - 1] > 0:
                returns.append(math.log(prices[i] / prices[i - 1]))

        if not returns:
            return 0.0
        return float(np.std(returns))

    def get_return(self, window_minutes: int) -> float:
        """Retorno na janela especificada."""
        if len(self._prices) < 2:
            return 0.0

        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        past = [p for ts, p in self._prices if ts <= cutoff]
        if not past:
            return 0.0

        current = self._prices[-1][1]
        ref = past[-1]
        if ref > 0:
            return (current - ref) / ref
        return 0.0


class OrderFlowTracker:
    """
    Rastreia fluxo de ordens agressivas (market orders).

    Classifica trades como buy-initiated ou sell-initiated
    usando tick rule (preço subiu = buyer aggressor).
    """

    def __init__(self, max_history: int = 500) -> None:
        self._trades: deque[tuple[datetime, float, float, int]] = deque(maxlen=max_history)
        # (timestamp, price, size, direction) direction: +1 buy, -1 sell
        self._last_price: float = 0.0

    def add_trade(
        self,
        price: float,
        size: float,
        timestamp: Optional[datetime] = None,
        is_buy: Optional[bool] = None,
    ) -> None:
        """Registra um trade."""
        ts = timestamp or datetime.utcnow()

        if is_buy is not None:
            direction = 1 if is_buy else -1
        elif self._last_price > 0:
            # Tick rule: se preço subiu, buyer initiated
            direction = 1 if price >= self._last_price else -1
        else:
            direction = 0

        self._trades.append((ts, price, size, direction))
        self._last_price = price

    def aggressive_buy_ratio(self, window_minutes: int = 5) -> float:
        """Fração de volume que foi buy-initiated."""
        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        buy_vol = sum(s for ts, p, s, d in self._trades if ts >= cutoff and d > 0)
        sell_vol = sum(s for ts, p, s, d in self._trades if ts >= cutoff and d < 0)
        total = buy_vol + sell_vol
        return buy_vol / total if total > 0 else 0.5

    def net_flow(self, window_minutes: int = 5) -> float:
        """Fluxo líquido normalizado (-1 a +1)."""
        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        buy_vol = sum(s for ts, p, s, d in self._trades if ts >= cutoff and d > 0)
        sell_vol = sum(s for ts, p, s, d in self._trades if ts >= cutoff and d < 0)
        total = buy_vol + sell_vol
        if total == 0:
            return 0.0
        return (buy_vol - sell_vol) / total

    def cumulative_flow(self, window_minutes: int = 15) -> float:
        """Fluxo acumulado (soma de size * direction)."""
        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        return sum(s * d for ts, p, s, d in self._trades if ts >= cutoff)


# ── Feature Engine ───────────────────────────────────────────────


class FeatureEngine:
    """
    Motor de features que combina todos os calculadores.

    Mantém estado por token (volatilidade, fluxo) e gera
    FeatureSets completos a partir do estado atual do mercado.
    """

    def __init__(self, volatility_decay: float = 0.97) -> None:
        self._vol_trackers: dict[str, VolatilityTracker] = {}
        self._flow_trackers: dict[str, OrderFlowTracker] = {}
        self._volatility_decay = volatility_decay

    def _get_vol_tracker(self, token_id: str) -> VolatilityTracker:
        if token_id not in self._vol_trackers:
            self._vol_trackers[token_id] = VolatilityTracker(decay=self._volatility_decay)
        return self._vol_trackers[token_id]

    def _get_flow_tracker(self, token_id: str) -> OrderFlowTracker:
        if token_id not in self._flow_trackers:
            self._flow_trackers[token_id] = OrderFlowTracker()
        return self._flow_trackers[token_id]

    def update_price(
        self, token_id: str, price: float, timestamp: Optional[datetime] = None
    ) -> None:
        """Atualiza trackers de volatilidade com novo preço."""
        self._get_vol_tracker(token_id).update(price, timestamp)

    def update_trade(
        self,
        token_id: str,
        price: float,
        size: float,
        is_buy: Optional[bool] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """Registra trade no tracker de fluxo."""
        self._get_flow_tracker(token_id).add_trade(price, size, timestamp, is_buy)
        self.update_price(token_id, price, timestamp)

    def compute(
        self,
        token_id: str,
        book: OrderBookSnapshot,
        end_date: Optional[datetime] = None,
    ) -> FeatureSet:
        """
        Calcula todas as features para um token dado seu orderbook atual.

        Args:
            token_id: ID do token.
            book: Snapshot do orderbook.
            end_date: Data de expiração do mercado (para time features).

        Returns:
            FeatureSet com todas as features calculadas.
        """
        now = datetime.utcnow()
        vol = self._get_vol_tracker(token_id)
        flow = self._get_flow_tracker(token_id)

        bids = book.bids
        asks = book.asks

        # Mid price
        mid = book.mid_price or 0.0
        spread = book.spread or 0.0

        # Microprice
        micro = mid
        if bids and asks:
            micro = compute_microprice(bids[0], asks[0])

        # OBI em múltiplos níveis
        obi_l1 = compute_obi(bids, asks, levels=1)
        obi_l3 = compute_obi(bids, asks, levels=3)
        obi_l5 = compute_obi(bids, asks, levels=5)
        wobi = compute_weighted_obi(bids, asks, mid, levels=5) if mid > 0 else 0.0

        # Profundidade
        bid_depth = sum(b.size for b in bids)
        ask_depth = sum(a.size for a in asks)
        depth_ratio = bid_depth / ask_depth if ask_depth > 0 else 1.0

        # Spread
        spread_rel = spread / mid if mid > 0 else 0.0
        spread_bps_val = spread_rel * 10_000

        # Volatilidade
        ewma_vol = vol.ewma_volatility
        realized_vol = vol.realized_volatility(60)

        # Retornos
        ret_5m = vol.get_return(5)
        ret_15m = vol.get_return(15)
        ret_1h = vol.get_return(60)
        # Momentum: média ponderada (mais recente = mais peso)
        momentum = 0.5 * ret_5m + 0.3 * ret_15m + 0.2 * ret_1h

        # Order flow
        buy_ratio = flow.aggressive_buy_ratio(5)
        net_flow = flow.net_flow(5)
        flow_imb = flow.cumulative_flow(15)

        # Tempo
        hours_exp = 0.0
        time_decay = 1.0
        if end_date:
            delta = (end_date.replace(tzinfo=None) - now).total_seconds() / 3600
            hours_exp = max(delta, 0)
            days_exp = hours_exp / 24
            time_decay = 1.0 / (1.0 + days_exp) if days_exp >= 0 else 1.0

        return FeatureSet(
            timestamp=now,
            token_id=token_id,
            obi_l1=obi_l1,
            obi_l3=obi_l3,
            obi_l5=obi_l5,
            weighted_obi=wobi,
            spread_abs=spread,
            spread_rel=spread_rel,
            spread_bps=spread_bps_val,
            mid_price=mid,
            microprice=micro,
            bid_depth_total=bid_depth,
            ask_depth_total=ask_depth,
            depth_ratio=depth_ratio,
            volatility_ewma=ewma_vol,
            volatility_realized=realized_vol,
            return_5m=ret_5m,
            return_15m=ret_15m,
            return_1h=ret_1h,
            momentum=momentum,
            aggressive_buy_ratio=buy_ratio,
            net_order_flow=net_flow,
            flow_imbalance=flow_imb,
            hours_to_expiry=hours_exp,
            time_decay_factor=time_decay,
        )
