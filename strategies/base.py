"""
Interface base para estratégias de trading.

Define o Protocol que todas as estratégias devem seguir,
garantindo interoperabilidade com o risk manager e execution engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from core.types import MarketState, Signal


@runtime_checkable
class Strategy(Protocol):
    """
    Protocol para estratégias de trading.

    Qualquer classe que implemente generate_signals() com a
    assinatura correta será aceita como Strategy.
    """

    name: str

    def generate_signals(self, state: MarketState) -> list[Signal]:
        """
        Gera sinais de trading a partir do estado atual do mercado.

        Args:
            state: Estado completo do mercado (orderbook, features, info).

        Returns:
            Lista de sinais (pode ser vazia se não houver oportunidade).
        """
        ...


class BaseStrategy(ABC):
    """
    Classe base abstrata com utilidades comuns para estratégias.

    Fornece:
    - Logging padronizado
    - Controle de enabled/disabled
    - Parâmetros configuráveis via dict
    """

    def __init__(self, name: str, params: dict | None = None) -> None:
        self.name = name
        self.enabled: bool = True
        self.params: dict = params or {}
        self._signal_count: int = 0

    @abstractmethod
    def generate_signals(self, state: MarketState) -> list[Signal]:
        """Implementado por cada estratégia concreta."""
        ...

    def _make_signal(self, **kwargs) -> Signal:
        """Helper para criar sinais com nome da estratégia preenchido."""
        self._signal_count += 1
        return Signal(strategy=self.name, **kwargs)

    @property
    def total_signals(self) -> int:
        return self._signal_count

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, enabled={self.enabled})"
