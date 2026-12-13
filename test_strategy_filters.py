"""TDD unit tests for modular strategy filter flags and ablation runner."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import backtrader as bt
import pandas as pd

from algos import RenkoBarResult, RenkoMtrendState
from algos.sideways_detector import RegimeSnapshot
from backtest.runner import RenkoMtrendStrategy


def _make_ohlc(closes: list[float], freq: str = "30min") -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=len(closes), freq=freq, tz="UTC")
    rows = [(c - 10.0, c + 20.0, c - 20.0, c, 100.0) for c in closes]
    return pd.DataFrame(rows, index=dates, columns=["open", "high", "low", "close", "volume"])


def _dummy_bar(
    dt: pd.Timestamp,
    close: float,
    *,
    mtrend: int = 1,
    waitit: int = 0,
    botrend: int = 1,
    set_a: int = 0,
    set_b: int = 0,
    tsl: float = 0.0,
    box: float = 500.0,
) -> RenkoBarResult:
    return RenkoBarResult(
        datetime=dt,
        open=close - 10.0,
        high=close + 20.0,
        low=close - 20.0,
        close=close,
        volume=100.0,
        box=box,
        trend=mtrend,
        iopenprice=close - box,
        icloseprice=close,
        oprice=close - box,
        mtrend=mtrend,
        waitit=waitit,
        tsl=tsl,
        tsl2=tsl,
        mtrend_change=0,
        botrend=botrend,
        boline=close,
        set_a=set_a,
        set_b=set_b,
    )


def _dummy_regime(*, is_sideways: bool = False, adx: float | None = None) -> RegimeSnapshot:
    adx_val = adx if adx is not None else (15.0 if is_sideways else 25.0)
    return RegimeSnapshot(
        adx=adx_val,
        adx_slope=-1.0 if is_sideways else 1.0,
        bb_width_pct=10.0 if is_sideways else 60.0,
        atr14=400.0,
        atr_ratio=0.7 if is_sideways else 1.1,
        ema50_slope_norm=0.05 if is_sideways else 0.4,
        vwap=70000.0,
        vwap_crossings=5 if is_sideways else 1,
        range_high=70500.0,
        range_low=69500.0,
        range_mid=70000.0,
        live_range_score=80 if is_sideways else 20,
        is_sideways=is_sideways,
        range_breakout_active=not is_sideways,
        sweep_buy=False,
        sweep_sell=False,
    )


def _run_scripted_strategy(
    bars: list[RenkoBarResult],
    regimes: list[RegimeSnapshot],
    **strat_kwargs: Any,
) -> RenkoMtrendStrategy:
    df = _make_ohlc([b.close for b in bars])

    class ScriptedEngine:
        def __init__(self, **_: Any) -> None:
            self._idx = 0

        def update(self, dt: pd.Timestamp, *_: Any, **__: Any) -> RenkoBarResult:
            res = replace(bars[self._idx], datetime=dt)
            self._idx += 1
            return res

    class ScriptedDetector:
        def __init__(self, **_: Any) -> None:
            self._idx = 0

        def update(self, *_: Any, **__: Any) -> RegimeSnapshot:
            reg = regimes[self._idx]
            self._idx += 1
            return reg

    class TestStrat(RenkoMtrendStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.engine = ScriptedEngine()
            self.detector = ScriptedDetector()

    c = bt.Cerebro()
    c.broker.setcash(10_000.0)
    c.adddata(bt.feeds.PandasData(dataname=df))
    c.addstrategy(TestStrat, **strat_kwargs)
    return c.run()[0]


def test_exit_on_waitit_flattens_and_waits_for_fresh_signal() -> None:
    dates = pd.date_range("2026-01-01", periods=6, freq="30min", tz="UTC")
    # Bar 0: buy entry signal (set_a=1, mtrend=1, waitit=0)
    # Bar 1: order fills at bar 1 open; still waitit=0
    # Bar 2: waitit becomes 1 -> must flatten at bar 3 open
    # Bar 3: waitit=1 (still flat, must NOT re-enter)
    # Bar 4: waitit=0, no fresh set_a -> must stay flat
    # Bar 5: end
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[2], 69900.0, mtrend=1, waitit=1, botrend=1, set_a=0),
        _dummy_bar(dates[3], 69950.0, mtrend=1, waitit=1, botrend=1, set_a=0),
        _dummy_bar(dates[4], 70200.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[5], 70300.0, mtrend=1, waitit=0, botrend=1, set_a=0),
    ]
    regs = [_dummy_regime(is_sideways=False) for _ in bars]
    strat = _run_scripted_strategy(
        bars,
        regs,
        exit_on_waitit=True,
        stop_mode="none",
        veto_sideways_entries=False,
    )
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(closed) == 1
    assert closed[0]["dt"] == dates[3]
    assert strat.position.size == 0


def test_exit_on_botrend_flip_flattens_without_reversing() -> None:
    dates = pd.date_range("2026-01-01", periods=5, freq="30min", tz="UTC")
    # Bar 0: buy entry (mtrend=1, botrend=1, set_a=1)
    # Bar 1: filled long
    # Bar 2: botrend flips to -1 while mtrend still 1 -> must flatten, NOT open short
    # Bar 3..4: stay flat
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[2], 69800.0, mtrend=1, waitit=0, botrend=-1, set_a=0, set_b=1),
        _dummy_bar(dates[3], 69700.0, mtrend=1, waitit=0, botrend=-1, set_a=0, set_b=0),
        _dummy_bar(dates[4], 69600.0, mtrend=1, waitit=0, botrend=-1, set_a=0, set_b=0),
    ]
    regs = [_dummy_regime(is_sideways=False) for _ in bars]
    strat = _run_scripted_strategy(
        bars,
        regs,
        exit_on_botrend_flip=True,
        stop_mode="none",
        veto_sideways_entries=False,
    )
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(closed) == 1
    assert closed[0]["side"] == "buy"
    assert strat.position.size == 0
    assert len([t for t in strat.trades_log if t["pnl"] is None]) == 1


def test_veto_sideways_entries_blocks_new_entry_but_allows_exits() -> None:
    dates = pd.date_range("2026-01-01", periods=6, freq="30min", tz="UTC")
    # Bar 0: sideways=True, set_a=1 -> entry MUST be vetoed
    # Bar 1: sideways=False, set_a=1 -> entry allowed
    # Bar 2: filled long
    # Bar 3: sideways=True, set_b=1 (sell signal) -> exit MUST still be allowed
    # Bar 4..5: flat
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[2], 70200.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[3], 69800.0, mtrend=1, waitit=0, botrend=-1, set_b=1),
        _dummy_bar(dates[4], 69700.0, mtrend=1, waitit=0, botrend=-1, set_b=0),
        _dummy_bar(dates[5], 69600.0, mtrend=1, waitit=0, botrend=-1, set_b=0),
    ]
    regs = [
        _dummy_regime(is_sideways=True),
        _dummy_regime(is_sideways=False),
        _dummy_regime(is_sideways=False),
        _dummy_regime(is_sideways=True),
        _dummy_regime(is_sideways=True),
        _dummy_regime(is_sideways=True),
    ]
    strat = _run_scripted_strategy(
        bars,
        regs,
        veto_sideways_entries=True,
        exit_on_botrend_flip=True,
        stop_mode="none",
    )
    opens = [t for t in strat.trades_log if t["pnl"] is None]
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(opens) == 1
    assert opens[0]["dt"] == dates[2]  # entered from bar 1 signal, NOT bar 0
    assert len(closed) == 1
    assert strat.position.size == 0


def test_min_box_pct_clamps_box_above_percentage_floor() -> None:
    # Tight 10-dollar bars where ATR would be ~20, but min_box_pct=0.01 clamps >= 700
    closes = [70000.0 + (i % 2) * 5.0 for i in range(40)]
    df = _make_ohlc(closes)
    state = RenkoMtrendState(mode="ATR", modevalue=14, min_box_pct=0.01)
    results = [
        state.update(dt, r.open, r.high, r.low, r.close, r.volume)
        for dt, r in df.iterrows()
    ]
    # Brick box is fixed at bar 0 (close=70000 -> box >= 700) and updates on brick close
    assert results[0].box >= 700.0
    for r in results:
        assert r.box >= 700.0


def test_botrend_adx_entry_and_exit_rules() -> None:
    dates = pd.date_range("2026-01-01", periods=7, freq="30min", tz="UTC")
    # Bar 0: set_a=1, is_sideways=False, adx=18.0 (< 20.0) -> MUST NOT enter
    # Bar 1: set_a=1, is_sideways=False, adx=22.0 (>= 20.0) -> enters Long (fills bar 2)
    # Bar 2: filled Long
    # Bar 3: botrend flips to -1 (set_b=1, mtrend still 1) -> exits Long (fills bar 4)
    # Bar 4: flat; set_b=1 with adx=22.0 -> enters Short (fills bar 5)
    # Bar 5: filled Short
    # Bar 6: waitit=1 -> exits Short
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[2], 70200.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[3], 69900.0, mtrend=1, waitit=0, botrend=-1, set_b=1),
        _dummy_bar(dates[4], 69800.0, mtrend=1, waitit=0, botrend=-1, set_b=1),
        _dummy_bar(dates[5], 69700.0, mtrend=1, waitit=0, botrend=-1, set_b=0),
        _dummy_bar(dates[6], 69750.0, mtrend=1, waitit=1, botrend=-1, set_b=0),
    ]
    regs = [
        _dummy_regime(is_sideways=False, adx=18.0),
        _dummy_regime(is_sideways=False, adx=22.0),
        _dummy_regime(is_sideways=False, adx=22.0),
        _dummy_regime(is_sideways=False, adx=22.0),
        _dummy_regime(is_sideways=False, adx=22.0),
        _dummy_regime(is_sideways=False, adx=22.0),
        _dummy_regime(is_sideways=False, adx=22.0),
    ]
    strat = _run_scripted_strategy(
        bars,
        regs,
        entry_mode="botrend_adx",
        stop_mode="none",
        veto_sideways_entries=True,
    )
    opens = [t for t in strat.trades_log if t["pnl"] is None]
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(opens) == 2
    assert opens[0]["dt"] == dates[2]  # bar 0 skipped due to adx < 20
    assert opens[0]["side"] == "buy"
    assert opens[1]["dt"] == dates[4]
    assert opens[1]["side"] == "sell"
    assert len(closed) == 1  # first trade closed on bar 4; second closes on bar 7 (end)


def test_mtrend_pullback_requires_mtrend_and_set_alignment() -> None:
    dates = pd.date_range("2026-01-01", periods=6, freq="30min", tz="UTC")
    # Bar 0: mtrend=1, set_b=1 (misaligned) -> MUST NOT enter
    # Bar 1: mtrend=1, set_a=1, is_sideways=False -> enters Long (fills bar 2)
    # Bar 2: filled Long
    # Bar 3: mtrend flips to -1 -> exits Long (fills bar 4)
    # Bar 4..5: flat
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=1, waitit=0, botrend=-1, set_b=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[2], 70200.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[3], 69700.0, mtrend=-1, waitit=0, botrend=-1, set_b=0),
        _dummy_bar(dates[4], 69600.0, mtrend=-1, waitit=0, botrend=-1, set_b=0),
        _dummy_bar(dates[5], 69500.0, mtrend=-1, waitit=0, botrend=-1, set_b=0),
    ]
    regs = [_dummy_regime(is_sideways=False, adx=25.0) for _ in bars]
    strat = _run_scripted_strategy(
        bars,
        regs,
        entry_mode="mtrend_pullback",
        stop_mode="none",
        veto_sideways_entries=True,
    )
    opens = [t for t in strat.trades_log if t["pnl"] is None]
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(opens) == 1
    assert opens[0]["dt"] == dates[2]
    assert opens[0]["side"] == "buy"
    assert len(closed) == 1
    assert closed[0]["dt"] == dates[4]
    assert strat.position.size == 0
