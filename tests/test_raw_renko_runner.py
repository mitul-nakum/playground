"""TDD tests for pure raw Renko runner and multi-timeframe sweep."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest.data import stream_ticks_to_ohlc
from backtest.runner import RenkoMtrendStrategy, run_backtest
from runners.run_raw_renko_tf_sweep import run_raw_renko_tf_sweep


def _make_synthetic_ticks(tmp_path, filename: str = "ticks.csv", n_hours: int = 400):
    """Create a synthetic tick CSV with trending up then down price action."""
    base_ts = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    rows = []
    price = 100.0
    # Generate 1 tick every 15 minutes for n_hours * 4 ticks
    total_ticks = n_hours * 4
    for i in range(total_ticks):
        ts = base_ts + i * 15 * 60 * 1000
        # Uptrend first third, downtrend second third, uptrend final third
        if i < total_ticks // 3:
            price += 1.5
        elif i < (2 * total_ticks) // 3:
            price -= 1.5
        else:
            price += 1.5
        rows.append(
            {
                "timestamp": ts,
                "askPrice": price + 0.1,
                "bidPrice": price - 0.1,
                "askVolume": 1.0,
                "bidVolume": 1.0,
            }
        )
    csv_path = tmp_path / filename
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_strategy_has_only_pure_raw_renko_params():
    """Verify legacy stacked-filter parameters are completely removed."""
    param_keys = set(RenkoMtrendStrategy.params._getkeys())
    legacy_params = {
        "mtf_aggregator",
        "macro_aggregator",
        "mtf_mode",
        "htf_minutes",
        "er_threshold",
        "macro_htf_minutes",
        "macro_ema_period",
        "sideways_mode",
        "sideways_threshold",
        "sideways_risk_pct",
        "veto_sideways_entries",
        "max_entry_adx",
        "be_trigger_boxes",
        "be_offset_boxes",
        "partial_tp_boxes",
        "partial_tp_frac",
        "trail_after_tp",
        "hard_stop_boxes",
        "stop_mode",
    }
    assert param_keys.isdisjoint(legacy_params), (
        f"Legacy params still present: {param_keys & legacy_params}"
    )

    expected_params = {
        "mode",
        "modevalue",
        "boxsize",
        "source",
        "breakout_length",
        "min_box_pct",
        "tremalen",
        "barcountwhip",
        "thsreversal",
        "thsreversal2",
        "signal_mode",
        "use_mtrend_gate",
        "exit_on_waitit",
        "risk_pct",
        "size",
    }
    assert expected_params.issubset(param_keys)
    assert RenkoMtrendStrategy.params.use_mtrend_gate is False
    assert RenkoMtrendStrategy.params.exit_on_waitit is False
    assert RenkoMtrendStrategy.params.min_box_pct == 0.0
    assert RenkoMtrendStrategy.params.breakout_length == 1
    assert RenkoMtrendStrategy.params.signal_mode == "botrend"


def test_strategy_enters_long_and_flips_without_hidden_filters(tmp_path):
    """Strategy enters Long on set_a == 1 and flips/exits on botrend == -1."""
    csv_path = _make_synthetic_ticks(tmp_path, n_hours=120)
    ohlc = stream_ticks_to_ohlc(csv_path, timeframe_minutes=30)
    result = run_backtest(
        ohlc,
        strategy_kwargs={
            "mode": "ATR",
            "modevalue": 14,
            "boxsize": 10.0,
            "source": "hl",
            "breakout_length": 1,
            "min_box_pct": 0.0,
            "signal_mode": "botrend",
            "use_mtrend_gate": False,
            "exit_on_waitit": False,
            "risk_pct": 1.0,
        },
        cash=100_000.0,
        commission_per_unit=0.0,
    )
    trades = result["trades"]
    assert len(trades) >= 2, "Expected at least one long and one short/flip trade"
    assert trades[0]["direction"] == "LONG"
    assert any(t["direction"] == "SHORT" for t in trades)


@pytest.mark.parametrize("tf_min", [30, 60, 120, 240])
def test_stream_ticks_to_ohlc_timeframes(tmp_path, tf_min):
    """stream_ticks_to_ohlc cleanly aggregates synthetic ticks into 30m/60m/120m/240m."""
    csv_path = _make_synthetic_ticks(tmp_path, n_hours=24)
    df = stream_ticks_to_ohlc(csv_path, timeframe_minutes=tf_min)
    assert not df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    expected_bars = (24 * 60) // tf_min
    assert len(df) == expected_bars


def test_run_raw_renko_tf_sweep_end_to_end(tmp_path):
    """run_raw_renko_tf_sweep runs end-to-end on synthetic tick data for all 4 TFs."""
    csv_path = _make_synthetic_ticks(tmp_path, n_hours=400)
    results = run_raw_renko_tf_sweep(
        csv_paths=[csv_path],
        commission_per_unit=0.0,
        cash=100_000.0,
    )
    assert set(results.keys()) == {"30m", "1H", "2H", "4H"}
    for tf_label, metrics in results.items():
        assert "return_pct" in metrics
        assert "trades" in metrics
        assert "win_rate" in metrics
        assert "pf" in metrics
        assert "max_dd" in metrics
        assert "sharpe" in metrics
