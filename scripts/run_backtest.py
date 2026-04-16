"""
Entrypoint para Backtest.

Roda backtests com dados sintéticos ou históricos.

Uso:
    python -m scripts.run_backtest
    python -m scripts.run_backtest --candles 2000 --capital 5000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtest.runner import run_backtest_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Polymarket Bot Backtest")
    parser.add_argument("--candles", type=int, default=1000, help="Número de candles sintéticas")
    parser.add_argument("--capital", type=float, default=1000.0, help="Capital inicial")
    parser.add_argument("--verbose", "-v", action="store_true", help="Logging detalhado")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)-8s | %(message)s")

    run_backtest_sample()


if __name__ == "__main__":
    main()
