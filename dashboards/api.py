"""
Dashboard API com FastAPI.

Expõe endpoints para monitorar o bot:
- P&L e métricas de performance
- Exposição e posições abertas
- Ordens ativas
- Status de conexões
- Controles (emergência, pause)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Polymarket Bot Dashboard",
    description="Monitoring and control API",
    version="0.1.0",
)

# Estado global (injetado pelo main loop)
_bot_state: dict[str, Any] = {
    "status": "stopped",
    "mode": "paper",
    "started_at": None,
    "risk": {},
    "positions": {},
    "open_orders": [],
    "recent_trades": [],
    "equity_curve": [],
    "metrics": {},
    "connections": {"clob": False, "websocket": False, "database": False},
}


def update_state(key: str, value: Any) -> None:
    """Atualiza estado do bot (chamado pelo main loop)."""
    _bot_state[key] = value


def update_state_bulk(updates: dict[str, Any]) -> None:
    """Atualiza múltiplos campos."""
    _bot_state.update(updates)


# ── Endpoints ────────────────────────────────────────────────────


@app.get("/")
async def dashboard_home() -> HTMLResponse:
    """Dashboard HTML principal."""
    html = _render_dashboard()
    return HTMLResponse(content=html)


@app.get("/api/status")
async def get_status() -> dict:
    """Status geral do bot."""
    return {
        "status": _bot_state["status"],
        "mode": _bot_state["mode"],
        "started_at": _bot_state.get("started_at"),
        "uptime_seconds": _uptime(),
        "connections": _bot_state["connections"],
    }


@app.get("/api/risk")
async def get_risk() -> dict:
    """Estado de risco atual."""
    return _bot_state.get("risk", {})


@app.get("/api/positions")
async def get_positions() -> dict:
    """Posições abertas."""
    return {"positions": _bot_state.get("positions", {})}


@app.get("/api/orders")
async def get_orders() -> dict:
    """Ordens abertas."""
    return {"open_orders": _bot_state.get("open_orders", [])}


@app.get("/api/trades")
async def get_trades(limit: int = 50) -> dict:
    """Trades recentes."""
    trades = _bot_state.get("recent_trades", [])
    return {"trades": trades[-limit:], "total": len(trades)}


@app.get("/api/metrics")
async def get_metrics() -> dict:
    """Métricas de performance."""
    return _bot_state.get("metrics", {})


@app.get("/api/equity")
async def get_equity() -> dict:
    """Equity curve."""
    curve = _bot_state.get("equity_curve", [])
    return {"equity_curve": curve[-500:], "current": curve[-1] if curve else 0}


@app.post("/api/emergency")
async def trigger_emergency() -> dict:
    """Ativa modo de emergência."""
    _bot_state["emergency_requested"] = True
    logger.critical("Emergency stop requested via API!")
    return {"status": "emergency_activated"}


@app.post("/api/pause")
async def pause_bot() -> dict:
    """Pausa o bot."""
    _bot_state["pause_requested"] = True
    return {"status": "pause_requested"}


@app.post("/api/resume")
async def resume_bot() -> dict:
    """Resume o bot."""
    _bot_state["resume_requested"] = True
    return {"status": "resume_requested"}


# ── Helpers ──────────────────────────────────────────────────────


def _uptime() -> float:
    started = _bot_state.get("started_at")
    if started and isinstance(started, datetime):
        return (datetime.utcnow() - started).total_seconds()
    return 0.0


def _render_dashboard() -> str:
    """Renderiza HTML do dashboard."""
    risk = _bot_state.get("risk", {})
    status = _bot_state.get("status", "unknown")
    mode = _bot_state.get("mode", "unknown")

    return f"""<!DOCTYPE html>
<html><head>
<title>Polymarket Bot</title>
<meta http-equiv="refresh" content="10">
<style>
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; background: #0d1117; color: #c9d1d9; }}
    h1 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin: 12px 0; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .metric {{ font-size: 24px; font-weight: bold; color: #58a6ff; }}
    .label {{ font-size: 12px; color: #8b949e; text-transform: uppercase; }}
    .status-live {{ color: #3fb950; }} .status-paper {{ color: #d29922; }} .status-stopped {{ color: #f85149; }}
    .danger {{ color: #f85149; }} .success {{ color: #3fb950; }}
    button {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 8px 16px; border-radius: 6px; cursor: pointer; margin: 4px; }}
    button:hover {{ background: #30363d; }}
    button.danger {{ border-color: #f85149; color: #f85149; }}
</style>
</head><body>
<h1>🤖 Polymarket Bot</h1>

<div class="grid">
    <div class="card">
        <div class="label">Status</div>
        <div class="metric status-{status}">{status.upper()}</div>
    </div>
    <div class="card">
        <div class="label">Mode</div>
        <div class="metric status-{mode}">{mode.upper()}</div>
    </div>
</div>

<div class="grid">
    <div class="card">
        <div class="label">Total Exposure</div>
        <div class="metric">${risk.get('total_exposure', 0):.2f}</div>
    </div>
    <div class="card">
        <div class="label">Daily P&L</div>
        <div class="metric {'success' if risk.get('daily_pnl', 0) >= 0 else 'danger'}">${risk.get('daily_pnl', 0):+.2f}</div>
    </div>
    <div class="card">
        <div class="label">Drawdown</div>
        <div class="metric {'danger' if risk.get('drawdown_pct', 0) > 0.05 else ''}">{risk.get('drawdown_pct', 0):.1%}</div>
    </div>
    <div class="card">
        <div class="label">Active Markets</div>
        <div class="metric">{risk.get('markets_active', 0)}</div>
    </div>
</div>

<div class="card">
    <div class="label">Controls</div>
    <button onclick="fetch('/api/pause', {{method:'POST'}})">⏸ Pause</button>
    <button onclick="fetch('/api/resume', {{method:'POST'}})">▶ Resume</button>
    <button class="danger" onclick="if(confirm('EMERGENCY STOP?')) fetch('/api/emergency', {{method:'POST'}})">🚨 Emergency Stop</button>
</div>

<div class="card">
    <div class="label">API Endpoints</div>
    <p>
        <a href="/api/status" style="color:#58a6ff">/api/status</a> |
        <a href="/api/risk" style="color:#58a6ff">/api/risk</a> |
        <a href="/api/positions" style="color:#58a6ff">/api/positions</a> |
        <a href="/api/orders" style="color:#58a6ff">/api/orders</a> |
        <a href="/api/trades" style="color:#58a6ff">/api/trades</a> |
        <a href="/api/metrics" style="color:#58a6ff">/api/metrics</a> |
        <a href="/api/equity" style="color:#58a6ff">/api/equity</a>
    </p>
</div>

<p style="color:#8b949e;font-size:12px">Auto-refreshes every 10s | {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC</p>
</body></html>"""


def start_dashboard(host: str = "0.0.0.0", port: int = 8080) -> None:
    """Inicia o dashboard (bloqueante)."""
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="warning")
