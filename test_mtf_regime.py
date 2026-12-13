"""TDD unit tests for ADX-free FastSidewaysDetector and CausalHTFAggregator."""

from __future__ import annotations

import pandas as pd
import pytest

from mtf_regime import CausalHTFAggregator, FastSidewaysDetector


def test_kaufman_er_monotonic_trend_vs_alternating_chop() -> None:
    det_trend = FastSidewaysDetector(er_period=10, er_threshold=0.28, breakout_er=0.45)
    snap_t = None
    for i in range(15):
        p = 100.0 + i * 10.0
        snap_t = det_trend.update(p, p + 2.0, p - 2.0, p, 100.0)
    assert snap_t is not None
    assert snap_t.er == pytest.approx(1.0, abs=1e-9)
    assert snap_t.is_sideways is False

    det_chop = FastSidewaysDetector(er_period=10, er_threshold=0.28, breakout_er=0.45)
    snap_c = None
    for i in range(15):
        p = 100.0 if i % 2 == 0 else 110.0
        snap_c = det_chop.update(p, p + 1.0, p - 1.0, p, 100.0)
    assert snap_c is not None
    assert snap_c.er == pytest.approx(0.0, abs=1e-9)
    assert snap_c.is_sideways is True


def test_causal_htf_aggregator_no_lookahead() -> None:
    agg = CausalHTFAggregator(htf_minutes=60, er_period=3)
    base = pd.Timestamp("2026-01-01 09:00:00+00:00")

    # Feed 4x 15m bars for 09:00..09:45 (still inside 09:00 hour -> no completed HTF bar yet)
    for i in range(4):
        dt = base + pd.Timedelta(minutes=15 * i)
        snap = agg.update(dt, 100.0, 105.0, 95.0, 102.0 + i, 10.0)
        assert snap.htf_completed_bars == 0

    # At 10:00, the 09:00-09:59 1H bar completes
    snap_1000 = agg.update(base + pd.Timedelta(minutes=60), 105.0, 110.0, 104.0, 108.0, 10.0)
    assert snap_1000.htf_completed_bars == 1
    prev_er = snap_1000.htf_er
    prev_bias = snap_1000.htf_trend_bias

    # Massive spike at 10:15..10:45 MUST NOT change the completed 1H snapshot until 11:00
    for m in (75, 90, 105):
        snap_in_prog = agg.update(base + pd.Timedelta(minutes=m), 108.0, 500.0, 100.0, 450.0, 10.0)
        assert snap_in_prog.htf_completed_bars == 1
        assert snap_in_prog.htf_er == prev_er
        assert snap_in_prog.htf_trend_bias == prev_bias

    # At 11:00, the 10:00-10:59 1H bar completes and updates the snapshot
    snap_1100 = agg.update(base + pd.Timedelta(minutes=120), 450.0, 460.0, 440.0, 455.0, 10.0)
    assert snap_1100.htf_completed_bars == 2


def test_htf_trend_bias_blocks_counter_trend_entries_but_allows_exits() -> None:
    from test_strategy_filters import _dummy_bar, _dummy_regime, _run_scripted_strategy

    dates = pd.date_range("2026-01-01", periods=6, freq="30min", tz="UTC")
    # Scripted HTF bias = +1 (uptrend):
    # Bar 0: sell signal (set_b=1, mtrend=-1) -> MUST be blocked because htf_trend_bias == +1
    # Bar 1: buy signal (set_a=1, mtrend=1) -> allowed (fills bar 2)
    # Bar 2: filled Long
    # Bar 3: waitit=1 -> exit MUST still be allowed
    # Bar 4..5: flat
    bars = [
        _dummy_bar(dates[0], 70000.0, mtrend=-1, waitit=0, botrend=-1, set_b=1),
        _dummy_bar(dates[1], 70100.0, mtrend=1, waitit=0, botrend=1, set_a=1),
        _dummy_bar(dates[2], 70200.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[3], 69900.0, mtrend=1, waitit=1, botrend=1, set_a=0),
        _dummy_bar(dates[4], 69800.0, mtrend=1, waitit=0, botrend=1, set_a=0),
        _dummy_bar(dates[5], 69700.0, mtrend=1, waitit=0, botrend=1, set_a=0),
    ]
    regs = [_dummy_regime(is_sideways=False) for _ in bars]
    strat = _run_scripted_strategy(
        bars,
        regs,
        mtf_mode="htf_er_bias",
        exit_on_waitit=True,
        stop_mode="none",
    )
    opens = [t for t in strat.trades_log if t["pnl"] is None]
    closed = [t for t in strat.trades_log if t["pnl"] is not None]
    assert len(opens) == 1
    assert opens[0]["side"] == "buy"
    assert len(closed) == 1
    assert strat.position.size == 0
