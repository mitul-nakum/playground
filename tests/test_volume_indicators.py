"""TDD tests for CausalRVOL, CausalSessionVWAP, and --volume matrix mode."""

from __future__ import annotations

import pandas as pd
import pytest

from algos.volume_indicators import CausalRVOL, CausalSessionVWAP
from backtest.data import stream_ticks_to_ohlc
from runners.run_matrix_lab import run_matrix_lab


def _make_synthetic_volume_ticks(tmp_path, filename: str = "vol_ticks.csv", n_hours: int = 200):
    base_ts = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    rows = []
    price = 2000.0
    total_ticks = n_hours * 12  # every 5m
    for i in range(total_ticks):
        ts = base_ts + i * 5 * 60 * 1000
        if i < total_ticks // 3:
            price += 1.0
        elif i < (2 * total_ticks) // 3:
            price -= 1.0
        else:
            price += 1.0
        vol = 50.0 if i % 10 == 0 else 10.0
        rows.append(
            {
                "timestamp": ts,
                "askPrice": price + 0.2,
                "bidPrice": price - 0.2,
                "askVolume": vol * 0.5,
                "bidVolume": vol * 0.5,
            }
        )
    csv_path = tmp_path / filename
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_causal_rvol_warmup_flat_and_spike():
    rvol = CausalRVOL(window=20, threshold=1.2)
    # Warmup: first 19 bars return False
    for _ in range(19):
        assert rvol.update(100.0) is False

    # 20th bar with flat volume -> False (100 is not > 1.2 * 100)
    assert rvol.update(100.0) is False

    # 21st bar with >1.2x spike -> True
    assert rvol.update(150.0) is True


def test_causal_session_vwap_resets_at_utc_midnight():
    vwap = CausalSessionVWAP()
    # Day 1: 2025-01-01
    dt1 = pd.Timestamp("2025-01-01T10:00:00Z")
    assert vwap.update(dt1, high=102.0, low=98.0, close=100.0, volume=10.0) == 0  # close == tp == 100

    dt2 = pd.Timestamp("2025-01-01T11:00:00Z")
    # close=105 > vwap -> +1
    assert vwap.update(dt2, high=106.0, low=102.0, close=105.0, volume=10.0) == 1

    # Day 2: 2025-01-02 (resets cumulative sums!)
    dt3 = pd.Timestamp("2025-01-02T00:00:00Z")
    # TP = (202+198+199)/3 = 199.6667, close=199 < vwap -> -1
    assert vwap.update(dt3, high=202.0, low=198.0, close=199.0, volume=5.0) == -1


def test_volume_resampling_sums_volume_and_matrix_runs(tmp_path):
    csv_path = _make_synthetic_volume_ticks(tmp_path, n_hours=200)
    df_15 = stream_ticks_to_ohlc(csv_path, timeframe_minutes=15)
    assert df_15["volume"].sum() > 0

    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"
    df_vol = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=2,
        volume=True,
    )
    # 5 timeframes * 3 variants (V0, V10, V11) = 15 rows
    assert len(df_vol) == 15
    assert set(df_vol["Combo ID"]) == {
        "M15-V0", "M15-V10", "M15-V11",
        "M30-V0", "M30-V10", "M30-V11",
        "H1-V0", "H1-V10", "H1-V11",
        "H2-V0", "H2-V10", "H2-V11",
        "H4-V0", "H4-V10", "H4-V11",
    }
    assert "Delta PF vs V0" in df_vol.columns
    assert (report_dir / "xauusd" / "matrix_volume_2025-01-01_2025-01-10.csv").exists()
