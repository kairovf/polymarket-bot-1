"""
Filtragem e seleção de mercados.

Filtra mercados por volume, liquidez, categoria, data de expiração
e outros critérios configuráveis.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

from config.settings import Settings, get_settings
from core.types import MarketInfo

logger = logging.getLogger(__name__)


class MarketFilter:
    """
    Filtra mercados do Polymarket para selecionar os mais adequados
    para negociação automatizada.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def filter_markets(
        self,
        markets: list[MarketInfo],
        *,
        min_volume: Optional[float] = None,
        min_liquidity: Optional[float] = None,
        categories: Optional[list[str]] = None,
        min_days_to_expiry: int = 1,
        max_days_to_expiry: Optional[int] = None,
        exclude_expired: bool = True,
        max_results: Optional[int] = None,
    ) -> list[MarketInfo]:
        """
        Filtra e rankeia mercados por critérios.

        Args:
            markets: Lista de mercados a filtrar.
            min_volume: Volume mínimo 24h (default: config).
            min_liquidity: Liquidez mínima (default: config).
            categories: Categorias permitidas (None = todas).
            min_days_to_expiry: Mínimo de dias até expiração.
            max_days_to_expiry: Máximo de dias até expiração.
            exclude_expired: Exclui mercados expirados.
            max_results: Limite de resultados (default: config.max_markets).

        Returns:
            Lista filtrada e ordenada por volume (desc).
        """
        vol = min_volume if min_volume is not None else self.settings.min_market_volume
        liq = min_liquidity if min_liquidity is not None else self.settings.min_market_liquidity
        limit = max_results or self.settings.max_markets
        now = datetime.utcnow()

        filtered: list[MarketInfo] = []

        for m in markets:
            # Mercado ativo
            if not m.active:
                continue

            # Volume mínimo
            if m.volume_24h < vol:
                continue

            # Liquidez mínima
            if m.liquidity < liq:
                continue

            # Categoria
            if categories and m.category.lower() not in [c.lower() for c in categories]:
                continue

            # Tem tokens mapeados
            if not m.token_ids:
                continue

            # Data de expiração
            if m.end_date:
                days_left = (m.end_date.replace(tzinfo=None) - now).days
                if exclude_expired and days_left < 0:
                    continue
                if days_left < min_days_to_expiry:
                    continue
                if max_days_to_expiry and days_left > max_days_to_expiry:
                    continue

            filtered.append(m)

        # Ordena por volume descendente (mercados mais líquidos primeiro)
        filtered.sort(key=lambda m: m.volume_24h, reverse=True)

        result = filtered[:limit]
        logger.info(
            "Filtro de mercados: %d/%d passaram (vol≥%.0f, liq≥%.0f)",
            len(result), len(markets), vol, liq,
        )
        return result

    def find_related_markets(
        self, markets: list[MarketInfo], keywords: list[str]
    ) -> list[list[MarketInfo]]:
        """
        Agrupa mercados que compartilham keywords (para arbitragem cross-market).

        Retorna lista de grupos (≥2 mercados cada).
        """
        groups: dict[str, list[MarketInfo]] = {}

        for m in markets:
            text = f"{m.question} {m.description} {m.category}".lower()
            for kw in keywords:
                if kw.lower() in text:
                    groups.setdefault(kw, []).append(m)

        # Filtra grupos com pelo menos 2 mercados
        return [g for g in groups.values() if len(g) >= 2]

    def find_binary_pairs(
        self, markets: list[MarketInfo]
    ) -> list[MarketInfo]:
        """
        Retorna mercados binários que têm YES e NO tokens.
        Útil para detectar arbitragem YES+NO ≠ 1.
        """
        return [
            m for m in markets
            if len(m.token_ids) == 2
            and "YES" in [o.value for o in m.token_ids.keys()]
            and "NO" in [o.value for o in m.token_ids.keys()]
        ]
