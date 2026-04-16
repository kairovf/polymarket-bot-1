# Polymarket Bot

Sistema automatizado de negociação para Polymarket com múltiplas estratégias quantitativas.

## Quick Start

```bash
# 1. Clone e entre no diretório
cd polymarket_bot

# 2. Crie ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Instale dependências
pip install -r requirements.txt
# ou
pip install -e ".[dev]"

# 4. Configure
cp .env.example .env
# Edite .env com suas credenciais

# 5. Teste a configuração
python -m config.settings
```

## Modos de Operação

| Modo      | Descrição                              | Ordens Reais |
|-----------|----------------------------------------|:------------:|
| backtest  | Simulação com dados históricos         | ❌           |
| paper     | Feed ao vivo, ordens simuladas         | ❌           |
| live      | Feed ao vivo, ordens reais no CLOB     | ✅           |

## Estratégias Implementadas

1. **Market Making** – Captura spread com controle de estoque
2. **Order Flow** – Previsão de curto prazo via desequilíbrio do orderbook
3. **Arbitragem** – YES + NO ≠ 1, cross-market
4. **Value Bet** – Probabilidade justa vs preço implícito via ML

## Arquitetura

Veja [ARCHITECTURE.md](ARCHITECTURE.md) para detalhes completos.

## Estrutura

```
polymarket_bot/
├── config/          # Configuração (.env, Pydantic Settings)
├── core/            # Tipos, features, modelos
├── data/            # Cliente CLOB, WebSocket, storage
├── strategies/      # Estratégias de trading
├── risk/            # Gestão de risco e sizing
├── execution/       # Motor de execução de ordens
├── backtest/        # Backtest engine e analytics
├── dashboards/      # FastAPI dashboard + alertas
├── scripts/         # Entrypoints (live, paper, backtest)
└── tests/           # Testes unitários e integração
```
