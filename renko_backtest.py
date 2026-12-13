"""Backwards-compatible entrypoint and re-exports for Renko + mtrend Backtrader simulator."""

from __future__ import annotations

from algos import ALGOS, BarAlgo, RenkoBarResult, RenkoMtrendState, get_algo, list_algos, register_algo
from backtest import (
    DEFAULT_DATA_PATH,
    DEFAULT_REPORT_PATH,
    RenkoMtrendStrategy,
    generate_html_report,
    main,
    run_backtest,
    stream_ticks_to_ohlc,
)

__all__ = [
    "ALGOS",
    "BarAlgo",
    "DEFAULT_DATA_PATH",
    "DEFAULT_REPORT_PATH",
    "RenkoBarResult",
    "RenkoMtrendState",
    "RenkoMtrendStrategy",
    "generate_html_report",
    "get_algo",
    "list_algos",
    "main",
    "register_algo",
    "run_backtest",
    "stream_ticks_to_ohlc",
]

if __name__ == "__main__":
    main()
