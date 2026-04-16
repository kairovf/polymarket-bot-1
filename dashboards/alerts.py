"""
Sistema de alertas e notificações.

Envia notificações em eventos críticos:
- Drawdown acima do limite
- Erro de conexão
- Modo de emergência ativado
- Trade executado (opcional)

Suporta: Telegram, Slack, Discord (via webhooks).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from enum import Enum
from typing import Optional

import httpx

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class AlertLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertManager:
    """
    Gerencia envio de alertas para múltiplos canais.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._channels: list[AlertChannel] = []
        self._setup_channels()
        self._rate_limit: dict[str, datetime] = {}
        self._min_interval_seconds = 30  # Mínimo entre alertas iguais

    def _setup_channels(self) -> None:
        s = self.settings
        if s.telegram_bot_token and s.telegram_chat_id:
            self._channels.append(
                TelegramChannel(s.telegram_bot_token, s.telegram_chat_id)
            )
        if s.slack_webhook_url:
            self._channels.append(SlackChannel(s.slack_webhook_url))
        if s.discord_webhook_url:
            self._channels.append(DiscordChannel(s.discord_webhook_url))

    async def alert(
        self,
        message: str,
        level: AlertLevel = AlertLevel.INFO,
        dedupe_key: Optional[str] = None,
    ) -> None:
        """
        Envia alerta para todos os canais configurados.

        Args:
            message: Texto do alerta.
            level: Nível de severidade.
            dedupe_key: Chave para rate-limiting (evita spam).
        """
        # Rate limiting
        if dedupe_key:
            last_sent = self._rate_limit.get(dedupe_key)
            if last_sent:
                elapsed = (datetime.utcnow() - last_sent).total_seconds()
                if elapsed < self._min_interval_seconds:
                    return
            self._rate_limit[dedupe_key] = datetime.utcnow()

        icon = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}[level.value]
        formatted = f"{icon} [{level.value.upper()}] {message}"

        for channel in self._channels:
            try:
                await channel.send(formatted)
            except Exception as e:
                logger.error("Falha ao enviar alerta via %s: %s", channel.name, e)

        logger.log(
            logging.CRITICAL if level == AlertLevel.CRITICAL else logging.WARNING,
            "Alert: %s", formatted,
        )

    # ── Helpers de eventos comuns ─────────────────────────────────

    async def on_trade(self, strategy: str, side: str, size: float, price: float, market: str) -> None:
        await self.alert(
            f"Trade: {strategy} {side} ${size:.2f} @ {price:.4f} ({market[:20]})",
            AlertLevel.INFO,
            dedupe_key=f"trade_{market}",
        )

    async def on_drawdown(self, drawdown_pct: float, pnl: float) -> None:
        await self.alert(
            f"Drawdown: {drawdown_pct:.1%} (P&L: ${pnl:+.2f})",
            AlertLevel.WARNING if drawdown_pct < 0.08 else AlertLevel.CRITICAL,
            dedupe_key="drawdown",
        )

    async def on_emergency(self, reason: str) -> None:
        await self.alert(
            f"EMERGENCY STOP: {reason}",
            AlertLevel.CRITICAL,
        )

    async def on_connection_error(self, service: str, error: str) -> None:
        await self.alert(
            f"Connection error ({service}): {error}",
            AlertLevel.WARNING,
            dedupe_key=f"conn_{service}",
        )

    async def on_startup(self, mode: str) -> None:
        await self.alert(f"Bot started in {mode} mode", AlertLevel.INFO)

    async def on_shutdown(self) -> None:
        await self.alert("Bot shutting down", AlertLevel.INFO)


# ── Canais ───────────────────────────────────────────────────────


class AlertChannel:
    """Interface base para canais de alerta."""

    name: str = "base"

    async def send(self, message: str) -> None:
        raise NotImplementedError


class TelegramChannel(AlertChannel):
    name = "telegram"

    def __init__(self, bot_token: str, chat_id: str) -> None:
        self.url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        self.chat_id = chat_id

    async def send(self, message: str) -> None:
        async with httpx.AsyncClient() as client:
            await client.post(self.url, json={
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": "HTML",
            }, timeout=10)


class SlackChannel(AlertChannel):
    name = "slack"

    def __init__(self, webhook_url: str) -> None:
        self.url = webhook_url

    async def send(self, message: str) -> None:
        async with httpx.AsyncClient() as client:
            await client.post(self.url, json={"text": message}, timeout=10)


class DiscordChannel(AlertChannel):
    name = "discord"

    def __init__(self, webhook_url: str) -> None:
        self.url = webhook_url

    async def send(self, message: str) -> None:
        async with httpx.AsyncClient() as client:
            await client.post(self.url, json={"content": message}, timeout=10)
