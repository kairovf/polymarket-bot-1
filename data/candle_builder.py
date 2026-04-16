"""
Construtor de candles OHLCV a partir de ticks de preço.

Agrega preços recebidos via WebSocket ou REST em candles
de diferentes intervalos (1m, 5m, 1h).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from core.types import Candle

logger = logging.getLogger(__name__)

# Intervalos suportados em segundos
INTERVALS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "1h": 3600,
}


def _floor_timestamp(ts: datetime, interval_seconds: int) -> datetime:
    """Arredonda timestamp para baixo ao início do intervalo."""
    epoch = ts.timestamp()
    floored = (epoch // interval_seconds) * interval_seconds
    return datetime.utcfromtimestamp(floored)


class CandleAccumulator:
    """
    Acumula ticks de preço e gera candles completas.

    Para cada (token_id, interval), mantém a candle aberta atual.
    Quando o intervalo fecha, emite a candle completa.
    """

    def __init__(self) -> None:
        # Chave: (token_id, interval) → candle aberta
        self._open_candles: dict[tuple[str, str], _OpenCandle] = {}
        # Candles completas prontas para persistir
        self._completed: list[Candle] = []

    def tick(
        self,
        market_id: str,
        token_id: str,
        price: float,
        volume: float = 0.0,
        timestamp: Optional[datetime] = None,
    ) -> list[Candle]:
        """
        Recebe um tick de preço e retorna candles que fecharam.

        Args:
            market_id: ID do mercado.
            token_id: ID do token.
            price: Preço do tick.
            volume: Volume do tick.
            timestamp: Hora do tick (default: agora).

        Returns:
            Lista de candles completas geradas por este tick.
        """
        ts = timestamp or datetime.utcnow()
        completed: list[Candle] = []

        for interval_name, interval_secs in INTERVALS.items():
            key = (token_id, interval_name)
            candle_start = _floor_timestamp(ts, interval_secs)

            existing = self._open_candles.get(key)

            if existing is None or existing.start != candle_start:
                # Emite candle anterior se existia
                if existing is not None:
                    c = existing.to_candle(market_id, token_id, interval_name)
                    completed.append(c)

                # Inicia nova candle
                self._open_candles[key] = _OpenCandle(
                    start=candle_start,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=volume,
                    trade_count=1,
                )
            else:
                # Atualiza candle existente
                existing.high = max(existing.high, price)
                existing.low = min(existing.low, price)
                existing.close = price
                existing.volume += volume
                existing.trade_count += 1

        return completed

    def flush_all(self, market_id: str) -> list[Candle]:
        """Fecha e retorna todas as candles abertas (usado no shutdown)."""
        completed = []
        for (token_id, interval), oc in self._open_candles.items():
            completed.append(oc.to_candle(market_id, token_id, interval))
        self._open_candles.clear()
        return completed

    def get_open_candle(
        self, token_id: str, interval: str = "1m"
    ) -> Optional[Candle]:
        """Retorna a candle aberta atual (incompleta)."""
        key = (token_id, interval)
        oc = self._open_candles.get(key)
        if oc:
            return oc.to_candle("", token_id, interval)
        return None


class _OpenCandle:
    """Candle em construção (estado mutável interno)."""

    __slots__ = ("start", "open", "high", "low", "close", "volume", "trade_count")

    def __init__(
        self,
        start: datetime,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        trade_count: int,
    ) -> None:
        self.start = start
        self.open = open
        self.high = high
        self.low = low
        self.close = close
        self.volume = volume
        self.trade_count = trade_count

    def to_candle(self, market_id: str, token_id: str, interval: str) -> Candle:
        return Candle(
            market_id=market_id,
            token_id=token_id,
            interval=interval,
            timestamp=self.start,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            trade_count=self.trade_count,
        )


class MultiMarketCandleBuilder:
    """
    Gerencia CandleAccumulators para múltiplos mercados.
    Facilita o uso pelo WebSocket feed.
    """

    def __init__(self) -> None:
        self._accumulators: dict[str, CandleAccumulator] = defaultdict(CandleAccumulator)

    def tick(
        self,
        market_id: str,
        token_id: str,
        price: float,
        volume: float = 0.0,
        timestamp: Optional[datetime] = None,
    ) -> list[Candle]:
        """Processa tick e retorna candles completas."""
        acc = self._accumulators[token_id]
        return acc.tick(market_id, token_id, price, volume, timestamp)

    def flush_all(self) -> list[Candle]:
        """Fecha todas as candles abertas."""
        all_candles: list[Candle] = []
        for token_id, acc in self._accumulators.items():
            all_candles.extend(acc.flush_all(market_id=""))
        return all_candles
