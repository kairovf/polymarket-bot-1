"""
Configuração centralizada do Polymarket Bot.

Carrega variáveis de .env e valida com Pydantic Settings.
Uso:
    from config.settings import get_settings
    settings = get_settings()
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TradingMode(str, Enum):
    """Modos de operação do bot."""
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class Settings(BaseSettings):
    """
    Configurações globais do sistema.

    Todas as variáveis são lidas de .env (ou variáveis de ambiente).
    Valores padrão seguros são fornecidos onde possível.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Polymarket CLOB ──────────────────────────────────────────
    poly_private_key: str = Field(
        default="",
        description="Chave privada da carteira (hex com 0x)",
    )
    poly_api_key: str = Field(default="", description="API key do CLOB")
    poly_api_secret: str = Field(default="", description="API secret do CLOB")
    poly_api_passphrase: str = Field(default="", description="API passphrase do CLOB")
    poly_clob_host: str = Field(
        default="https://clob.polymarket.com",
        description="Host do CLOB API",
    )
    poly_chain_id: int = Field(default=137, description="Chain ID (137 = Polygon)")

    # ── Modo de Operação ─────────────────────────────────────────
    trading_mode: TradingMode = Field(
        default=TradingMode.PAPER,
        description="Modo: backtest, paper ou live",
    )

    # ── Banco de Dados ───────────────────────────────────────────
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/polymarket.db",
        description="Connection string do banco de dados",
    )

    # ── Gestão de Risco ──────────────────────────────────────────
    max_position_per_market: float = Field(
        default=100.0,
        gt=0,
        description="Exposição máxima por mercado (USDC)",
    )
    max_total_exposure: float = Field(
        default=1000.0,
        gt=0,
        description="Exposição total máxima (USDC)",
    )
    max_daily_loss: float = Field(
        default=50.0,
        gt=0,
        description="Perda máxima diária permitida (USDC)",
    )
    max_drawdown_pct: float = Field(
        default=0.10,
        gt=0,
        le=1.0,
        description="Drawdown máximo como fração do capital",
    )
    kelly_fraction: float = Field(
        default=0.25,
        gt=0,
        le=1.0,
        description="Fração de Kelly a usar (ex: 0.25 = quarter-Kelly)",
    )
    min_edge_bps: int = Field(
        default=1000,
        ge=0,
        description="Borda mínima em basis points para gerar sinal (1000 = 10%)",
    )

    # ── Filtro de Mercados ───────────────────────────────────────
    min_market_volume: float = Field(
        default=5000.0,
        ge=0,
        description="Volume mínimo para considerar um mercado (USDC)",
    )
    min_market_liquidity: float = Field(
        default=1000.0,
        ge=0,
        description="Liquidez mínima no book (USDC)",
    )
    max_markets: int = Field(
        default=150,
        gt=0,
        description="Número máximo de mercados a monitorar",
    )

    # ── Execução ─────────────────────────────────────────────────
    max_slippage_bps: int = Field(
        default=50,
        ge=0,
        description="Slippage máximo permitido em basis points",
    )
    order_timeout_seconds: int = Field(
        default=120,
        gt=0,
        description="Timeout de ordens abertas (segundos)",
    )
    max_order_size_pct_adv: float = Field(
        default=0.05,
        gt=0,
        le=1.0,
        description="Tamanho máximo da ordem como fração do volume médio diário",
    )

    # ── Dashboard ────────────────────────────────────────────────
    dashboard_host: str = Field(default="0.0.0.0", description="Host do dashboard")
    dashboard_port: int = Field(default=8080, ge=1, le=65535, description="Porta do dashboard")

    # ── Notificações ─────────────────────────────────────────────
    telegram_bot_token: Optional[str] = Field(default=None, description="Token do bot Telegram")
    telegram_chat_id: Optional[str] = Field(default=None, description="Chat ID do Telegram")
    slack_webhook_url: Optional[str] = Field(default=None, description="Webhook URL do Slack")
    discord_webhook_url: Optional[str] = Field(default=None, description="Webhook URL do Discord")

    # ── Logging ──────────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Nível de log (DEBUG, INFO, WARNING, ERROR)")
    log_file: str = Field(default="logs/bot.log", description="Caminho do arquivo de log")

    # ── Validações ───────────────────────────────────────────────
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level deve ser um de {valid}, recebeu: {v}")
        return upper

    @field_validator("poly_private_key")
    @classmethod
    def validate_private_key(cls, v: str) -> str:
        """Valida formato básico da chave privada (não valida criptograficamente)."""
        if v and not v.startswith("0x"):
            raise ValueError("poly_private_key deve começar com 0x")
        return v

    # ── Propriedades derivadas ───────────────────────────────────
    @property
    def is_live(self) -> bool:
        """Retorna True se estiver em modo live (ordens reais)."""
        return self.trading_mode == TradingMode.LIVE

    @property
    def is_paper(self) -> bool:
        return self.trading_mode == TradingMode.PAPER

    @property
    def is_backtest(self) -> bool:
        return self.trading_mode == TradingMode.BACKTEST

    @property
    def db_path(self) -> Path:
        """Extrai o path do SQLite da URL (só para SQLite)."""
        if "sqlite" in self.database_url:
            path_str = self.database_url.split("///")[-1]
            return Path(path_str)
        return Path(".")

    @property
    def min_edge_pct(self) -> float:
        """Converte min_edge_bps para percentual (ex: 1000 bps → 0.10)."""
        return self.min_edge_bps / 10_000

    @property
    def max_slippage_pct(self) -> float:
        """Converte max_slippage_bps para percentual."""
        return self.max_slippage_bps / 10_000

    def ensure_directories(self) -> None:
        """Cria diretórios necessários (data, logs)."""
        if "sqlite" in self.database_url:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        """Retorna resumo legível das configurações (sem segredos)."""
        return (
            f"Polymarket Bot Config\n"
            f"  Mode:           {self.trading_mode.value}\n"
            f"  CLOB Host:      {self.poly_clob_host}\n"
            f"  Chain ID:       {self.poly_chain_id}\n"
            f"  Database:       {self.database_url.split('@')[-1] if '@' in self.database_url else self.database_url}\n"
            f"  Max Markets:    {self.max_markets}\n"
            f"  Max Exposure:   ${self.max_total_exposure:.0f}\n"
            f"  Max Daily Loss: ${self.max_daily_loss:.0f}\n"
            f"  Max Drawdown:   {self.max_drawdown_pct:.0%}\n"
            f"  Kelly Fraction: {self.kelly_fraction:.0%}\n"
            f"  Min Edge:       {self.min_edge_pct:.0%}\n"
            f"  Log Level:      {self.log_level}\n"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Retorna singleton das configurações.

    Usa lru_cache para garantir que o .env seja lido apenas uma vez.
    Em testes, use `get_settings.cache_clear()` para recarregar.
    """
    return Settings()


# ── Execução direta para teste ───────────────────────────────────
if __name__ == "__main__":
    settings = get_settings()
    settings.ensure_directories()
    print(settings.summary())
