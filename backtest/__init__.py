"""Backtrader simulation package (data ingestion, strategy runner, HTML reporting)."""

from backtest.data import DEFAULT_DATA_PATH, stream_ticks_to_ohlc
from backtest.report import DEFAULT_REPORT_PATH, generate_html_report
from backtest.runner import RenkoMtrendStrategy, main, run_backtest

__all__ = [
    "DEFAULT_DATA_PATH",
    "DEFAULT_REPORT_PATH",
    "RenkoMtrendStrategy",
    "generate_html_report",
    "main",
    "run_backtest",
    "stream_ticks_to_ohlc",
]
