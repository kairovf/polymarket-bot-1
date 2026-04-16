# Polymarket Bot – Arquitetura Completa

## 1. Visão Geral

```
┌──────────────────────────────────────────────────────────────────┐
│                        POLYMARKET BOT                            │
├──────────┬──────────┬──────────┬──────────┬──────────┬───────────┤
│  CONFIG  │   DATA   │  CORE    │STRATEGIES│   RISK   │ EXECUTION │
│          │          │          │          │          │           │
│ .env     │ clob     │ features │ market   │ position │ order     │
│ settings │ websocket│ models   │  making  │  sizing  │  manager  │
│          │ storage  │ types    │ orderflow│ limits   │ simulator │
│          │ candles  │          │ arb      │ drawdown │           │
│          │          │          │ value_bet│ kelly    │           │
│          │          │          │ llm_iface│          │           │
├──────────┴──────────┴──────────┴──────────┴──────────┴───────────┤
│                       BACKTEST / PAPER / LIVE                    │
├──────────────────────────────────────────────────────────────────┤
│                    DASHBOARD (FastAPI + Alerts)                   │
└──────────────────────────────────────────────────────────────────┘
```

## 2. Estrutura de Arquivos

```
polymarket_bot/
├── pyproject.toml
├── requirements.txt
├── .env.example
├── README.md
├── ARCHITECTURE.md
│
├── config/
│   ├── __init__.py
│   └── settings.py          # Carrega .env, valida com Pydantic
│
├── core/
│   ├── __init__.py
│   ├── types.py              # Tipos compartilhados (Signal, MarketState, Order, etc.)
│   ├── features.py           # Engenharia de features (OBI, spread, vol, trend, flow)
│   └── models.py             # Modelos simples (logistic, gradient boosting wrappers)
│
├── data/
│   ├── __init__.py
│   ├── clob_client.py        # Wrapper py-clob-client (REST)
│   ├── websocket_feed.py     # WebSocket de preços e orderbook
│   ├── market_filter.py      # Filtragem de mercados (volume, categoria, expiração)
│   ├── storage.py            # SQLAlchemy models + repositório
│   └── candle_builder.py     # Agregação de trades → candles (1m, 5m, 1h)
│
├── strategies/
│   ├── __init__.py
│   ├── base.py               # Protocol / ABC de Strategy
│   ├── market_making.py      # Market Making com controle de estoque
│   ├── orderflow.py          # Order Flow / Imbalance
│   ├── arbitrage.py          # Cross-market, YES+NO ≠ 1
│   ├── value_bet.py          # Probabilidade justa vs preço implícito
│   └── llm_signal.py         # Interface para LLM/News (desacoplada)
│
├── risk/
│   ├── __init__.py
│   ├── manager.py            # RiskManager central
│   ├── position_sizer.py     # Kelly fracionário, sizing rules
│   └── limits.py             # Limites por mercado, categoria, drawdown
│
├── execution/
│   ├── __init__.py
│   ├── order_manager.py      # Traduz sinais → ordens CLOB
│   └── simulator.py          # Simula execução (paper trading / backtest)
│
├── backtest/
│   ├── __init__.py
│   ├── engine.py             # Motor de backtest offline
│   ├── analytics.py          # P&L, Sharpe, drawdown, win rate
│   └── runner.py             # CLI para rodar backtests
│
├── dashboards/
│   ├── __init__.py
│   ├── api.py                # FastAPI endpoints (P&L, exposição, ordens)
│   ├── alerts.py             # Webhook / Telegram / Slack
│   └── templates/
│       └── index.html        # Dashboard HTML simples
│
├── scripts/
│   ├── run_live.py           # Entrypoint modo live
│   ├── run_paper.py          # Entrypoint paper trading
│   └── run_backtest.py       # Entrypoint backtest
│
└── tests/
    ├── __init__.py
    ├── test_features.py
    ├── test_strategies.py
    ├── test_risk.py
    └── test_execution.py
```

## 3. Fases de Implementação

| Fase | Módulos                        | Descrição                                    |
|------|--------------------------------|----------------------------------------------|
| 1    | config, core/types             | Setup do projeto, configuração, tipos base   |
| 2    | data/*                         | Cliente CLOB, WebSocket, storage, candles     |
| 3    | core/features                  | Engenharia de features                        |
| 4    | strategies/*                   | Todas as 4 estratégias + interface LLM        |
| 5    | risk/*                         | Gestão de risco, Kelly, limites               |
| 6    | execution/*                    | Order manager, simulator                      |
| 7    | backtest/*                     | Motor de backtest + analytics                 |
| 8    | dashboards/*                   | API FastAPI + alertas                         |
| 9    | scripts/*, tests/*             | Entrypoints, testes, integração final         |

## 4. Fluxo de Dados Principal

```
WebSocket Feed ──► Market State (preços, book, trades)
       │
       ▼
Feature Engine ──► Features (OBI, spread, vol, trend)
       │
       ▼
Strategies ──► Signals (side, size, price, confidence)
       │
       ▼
Risk Manager ──► Filtered Signals (limites, sizing)
       │
       ▼
Order Manager ──► Orders (create, cancel, modify via CLOB)
       │
       ▼
Storage ──► DB (trades, P&L, histórico)
       │
       ▼
Dashboard ──► API + Alerts
```

## 5. Decisões Técnicas

- **Async-first**: O loop principal usa `asyncio` para WebSocket + execução concorrente
- **Pydantic v2**: Validação de config e tipos de dados
- **SQLAlchemy 2.0**: ORM async-compatible para storage
- **Strategy Protocol**: Interface comum permite plug-and-play de estratégias
- **Modos**: BACKTEST / PAPER / LIVE controlados por config, mesmo código core
