"""Pytest suite for Renko + mtrend causal simulator and Backtrader strategy."""

from __future__ import annotations

import backtrader as bt
import pandas as pd

from renko_backtest import (
    RenkoMtrendState,
    RenkoMtrendStrategy,
    generate_html_report,
)


def _make_synthetic_ohlc(n: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2026-11-01", periods=n, freq="15min", tz="UTC")
    prices = []
    p = 46000.0
    for i in range(n):
        if i < 40:
            p += 60.0
        elif i < 80:
            p -= 55.0
        else:
            p += 50.0
        prices.append((p - 15.0, p + 25.0, p - 25.0, p, 10.0))
    return pd.DataFrame(prices, index=dates, columns=["open", "high", "low", "close", "volume"])


def test_prefix_causality_invariance() -> None:
    df = _make_synthetic_ohlc(100)
    t_split = 60

    full_engine = RenkoMtrendState(mode="Traditional", boxsize=50.0)
    full_results = [
        full_engine.update(dt, r.open, r.high, r.low, r.close, r.volume)
        for dt, r in df.iterrows()
    ]

    prefix_engine = RenkoMtrendState(mode="Traditional", boxsize=50.0)
    prefix_results = [
        prefix_engine.update(dt, r.open, r.high, r.low, r.close, r.volume)
        for dt, r in df.iloc[: t_split + 1].iterrows()
    ]

    for i in range(t_split + 1):
        assert prefix_results[i] == full_results[i]


def test_backtrader_strategy_and_html_report(tmp_path) -> None:
    df = _make_synthetic_ohlc(120)
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(100_000.0)
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(RenkoMtrendStrategy, mode="Traditional", boxsize=50.0)
    strats = cerebro.run()
    strat: RenkoMtrendStrategy = strats[0]

    assert len(strat.results) == len(df)
    out_html = tmp_path / "out.html"
    generate_html_report(strat.results, strat.trades_log, strat.equity_curve, out_html)
    assert out_html.exists()
    assert out_html.stat().st_size > 1000
