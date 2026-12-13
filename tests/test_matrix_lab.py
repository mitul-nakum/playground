"""TDD tests for causal chop indicators, half-TF alignment, and Combination Matrix Lab."""

from __future__ import annotations

import pandas as pd
import pytest

from algos.chop_indicators import (
    CausalADX,
    CausalCHOP,
    CausalChopZone,
    CausalSuperTrend,
    CausalTTMSqueeze,
)
from backtest.data import stream_ticks_to_ohlc
from backtest.runner import run_backtest
from runners.run_matrix_lab import (
    DEFAULT_TIMEFRAMES,
    MATRIX_VARIANTS,
    _run_single_combo_task,
    align_htf_renko_bias,
    build_combo_id,
    compute_period_stats,
    load_or_build_ohlc_cache,
    run_matrix_lab,
)


def _make_synthetic_ticks_for_matrix(tmp_path, filename: str = "ticks.csv", n_hours: int = 200):
    """Create a synthetic tick CSV with 5m resolution."""
    base_ts = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    rows = []
    price = 2000.0
    total_ticks = n_hours * 12  # every 5 minutes
    for i in range(total_ticks):
        ts = base_ts + i * 5 * 60 * 1000
        if i < total_ticks // 3:
            price += 1.0
        elif i < (2 * total_ticks) // 3:
            price -= 1.0
        else:
            price += 1.0
        rows.append(
            {
                "timestamp": ts,
                "askPrice": price + 0.2,
                "bidPrice": price - 0.2,
                "askVolume": 1.0,
                "bidVolume": 1.0,
            }
        )
    csv_path = tmp_path / filename
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_causal_adx_warmup_and_bounds():
    adx = CausalADX(period=14)
    vals = []
    for i in range(50):
        res = adx.update(high=100.0 + i * 1.5 + 1.0, low=100.0 + i * 1.5 - 1.0, close=100.0 + i * 1.5)
        vals.append(res)
    # Warmup should return None for early bars
    assert all(v is None for v in vals[:14])
    non_none = [v for v in vals if v is not None]
    assert len(non_none) > 0
    assert all(0.0 <= v <= 100.0 for v in non_none)


def test_causal_chop_warmup_bounds_and_trend_vs_chop():
    chop_trend = CausalCHOP(period=14)
    trend_vals = []
    for i in range(30):
        v = chop_trend.update(high=100.0 + i * 2.0 + 0.5, low=100.0 + i * 2.0 - 0.5, close=100.0 + i * 2.0)
        trend_vals.append(v)

    assert all(v is None for v in trend_vals[:13])
    trend_non_none = [v for v in trend_vals if v is not None]
    assert all(0.0 <= v <= 100.0 for v in trend_non_none)

    chop_sideways = CausalCHOP(period=14)
    sideways_vals = []
    for i in range(30):
        # Alternating up/down in a tight range
        c = 100.0 + (1.0 if i % 2 == 0 else -1.0)
        v = chop_sideways.update(high=c + 1.0, low=c - 1.0, close=c)
        sideways_vals.append(v)

    assert sideways_vals[-1] is not None and trend_non_none[-1] is not None
    assert sideways_vals[-1] > trend_non_none[-1]


def test_causal_ttm_squeeze_warmup_on_and_off():
    sq = CausalTTMSqueeze(length=20, bb_mult=2.0, kc_mult=1.5)
    # 25 bars of tight flat range -> squeeze ON (True)
    vals = []
    for i in range(25):
        c = 100.0 + (0.05 if i % 2 == 0 else -0.05)
        v = sq.update(high=c + 0.5, low=c - 0.5, close=c)
        vals.append(v)
    assert all(v is None for v in vals[:19])
    assert vals[-1] is True

    # Strong breakout expansion -> squeeze OFF (False)
    off_vals = []
    for i in range(10):
        c = 100.0 + (i + 1) * 5.0
        v = sq.update(high=c + 1.0, low=c - 1.0, close=c)
        off_vals.append(v)
    assert False in off_vals


def test_causal_chop_zone_warmup_flat_and_trend():
    cz_flat = CausalChopZone(ema_period=34, range_period=30)
    flat_vals = []
    for i in range(40):
        c = 100.0 + (0.1 if i % 2 == 0 else -0.1)
        v = cz_flat.update(high=c + 1.0, low=c - 1.0, close=c)
        flat_vals.append(v)
    assert all(v is None for v in flat_vals[:33])
    assert flat_vals[-1] is False

    cz_trend = CausalChopZone(ema_period=34, range_period=30)
    trend_vals = []
    for i in range(45):
        c = 100.0 + i * 2.0
        v = cz_trend.update(high=c + 0.5, low=c - 0.5, close=c)
        trend_vals.append(v)
    assert trend_vals[-1] is True


def test_build_combo_id():
    assert build_combo_id(15, "V0") == "M15-V0"
    assert build_combo_id(30, "V1") == "M30-V1"
    assert build_combo_id(60, "V2") == "H1-V2"
    assert build_combo_id(120, "V0") == "H2-V0"
    assert build_combo_id(240, "V1") == "H4-V1"


def test_cache_and_run_matrix_lab(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    df1 = load_or_build_ohlc_cache(
        symbol="test",
        start="2025-01-01",
        end="2025-01-10",
        tf_min=15,
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        rebuild_cache=False,
    )
    assert not df1.empty
    cache_file = cache_dir / "test_2025-01-01_2025-01-10_15m.csv"
    assert cache_file.exists()

    # Reload from cache
    df2 = load_or_build_ohlc_cache(
        symbol="test",
        start="2025-01-01",
        end="2025-01-10",
        tf_min=15,
        csv_paths=[],
        cache_dir=cache_dir,
        rebuild_cache=False,
    )
    assert len(df2) == len(df1)

    matrix_df = run_matrix_lab(
        symbol="test",
        start="2025-01-01",
        end="2025-01-10",
        timeframes=[15, 30],
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        commission_per_unit=0.0,
        cash=10_000.0,
    )
    # 2 timeframes * 3 variants = 6 rows
    assert len(matrix_df) == 6
    assert set(matrix_df["Combo ID"]) == {
        "M15-V0", "M15-V8", "M15-V9",
        "M30-V0", "M30-V8", "M30-V9",
    }
    assert "Delta PF vs V0" in matrix_df.columns
    assert (report_dir / "test" / "matrix_squeeze_chopzone_2025-01-01_2025-01-10.csv").exists()


def test_parallel_workers_match_sequential_and_picklable(tmp_path):
    import pickle

    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    # Verify _run_single_combo_task is picklable for macOS spawn
    assert pickle.dumps(_run_single_combo_task) is not None

    df_seq = run_matrix_lab(
        symbol="test",
        start="2025-01-01",
        end="2025-01-10",
        timeframes=[15, 30],
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        commission_per_unit=0.0,
        cash=10_000.0,
        workers=1,
    )

    df_par = run_matrix_lab(
        symbol="test",
        start="2025-01-01",
        end="2025-01-10",
        timeframes=[15, 30],
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        commission_per_unit=0.0,
        cash=10_000.0,
        workers=2,
    )

    assert list(df_par["Combo ID"]) == list(df_seq["Combo ID"])
    pd.testing.assert_frame_equal(df_par, df_seq)


def test_causal_supertrend_warmup_and_flips():
    st = CausalSuperTrend(period=10, multiplier=3.0)
    vals = []
    # 15 bars of uptrend
    for i in range(15):
        v = st.update(high=100.0 + i * 2.0 + 1.0, low=100.0 + i * 2.0 - 1.0, close=100.0 + i * 2.0)
        vals.append(v)
    assert all(v is None for v in vals[:9])
    assert vals[-1] == 1

    # Sharp reversal downward
    flip_vals = []
    for i in range(10):
        c = 128.0 - i * 6.0
        v = st.update(high=c + 1.0, low=c - 1.0, close=c)
        flip_vals.append(v)
    assert -1 in flip_vals


def test_exit_gate_closes_without_flipping(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=120)
    ohlc = stream_ticks_to_ohlc(csv_path, timeframe_minutes=30)

    # Exit gate triggers on every bar after the first 20 bars
    exit_series = pd.Series(
        [0 if i < 20 else -1 for i in range(len(ohlc))],
        index=ohlc.index,
    )
    res = run_backtest(
        ohlc,
        strategy_kwargs={"exit_gate": exit_series},
        cash=10_000.0,
        commission_per_unit=0.0,
    )
    trades = res["trades"]
    assert len(trades) >= 1
    assert trades[0]["direction"] == "LONG"
    assert trades[0]["exit_reason"] == "exit_gate"


def test_squeeze_chopzone_variants_and_defaults():
    assert DEFAULT_TIMEFRAMES == [15, 30, 60, 120, 240]
    assert set(MATRIX_VARIANTS.keys()) == {"V0", "V8", "V9"}
    assert build_combo_id(15, "V8") == "M15-V8"
    assert build_combo_id(240, "V9") == "H4-V9"


def test_fee_per_unit_reduces_return_and_saves_separate_csv(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    df_1x = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        timeframes=[120],
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=1,
        fee_per_unit=None,  # defaults to 0.35 for xauusd
    )
    df_2x = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        timeframes=[120],
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=1,
        fee_per_unit=0.70,
    )
    assert (df_2x["Return %"] <= df_1x["Return %"]).all()
    assert (report_dir / "xauusd" / "matrix_squeeze_chopzone_2025-01-01_2025-01-10.csv").exists()
    assert (report_dir / "xauusd" / "matrix_squeeze_chopzone_2025-01-01_2025-01-10_fee0.7.csv").exists()


def test_align_htf_renko_bias_no_lookahead():
    # LTF 15m bars: 00:00 (closes 00:15), 00:15 (closes 00:30), 00:45 (closes 01:00)
    ltf_idx = pd.to_datetime([
        "2025-01-01T00:00:00Z",
        "2025-01-01T00:15:00Z",
        "2025-01-01T00:45:00Z",
    ])
    ltf_df = pd.DataFrame(
        {"open": [100, 101, 102], "high": [101, 102, 103], "low": [99, 100, 101], "close": [100, 101, 102], "volume": [1, 1, 1]},
        index=ltf_idx,
    )

    # HTF 60m bars: 00:00 (closes 01:00)
    htf_idx = pd.to_datetime(["2025-01-01T00:00:00Z"])
    htf_df = pd.DataFrame(
        {"open": [100], "high": [110], "low": [99], "close": [108], "volume": [10]},
        index=htf_idx,
    )

    bias = align_htf_renko_bias(ltf_df, htf_df, ltf_min=15, htf_min=60)
    assert len(bias) == 3
    # Before 01:00 UTC, no HTF bar has closed yet -> must be 0
    assert bias.iloc[0] == 0
    assert bias.iloc[1] == 0
    # At 00:45 (closes 01:00), HTF bar 00:00 (closes 01:00) is closed
    assert bias.iloc[2] in (-1, 0, 1)


def test_mtf_matrix_mode_runs_and_computes_delta_pf(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    df_mtf = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=2,
        mtf=True,
    )
    assert set(df_mtf["Combo ID"]) == {
        "M5-V0", "M5-MTF-H1", "M5-MTF-H4",
        "M15-V0", "M15-MTF-H1", "M15-MTF-H4", "M15-MTF-H4-EX",
        "M30-V0", "M30-MTF-H4", "M30-MTF-H4-EX",
        "H1-V0", "H1-MTF-H4", "H1-MTF-H4-EX",
    }
    assert "Delta PF vs V0" in df_mtf.columns
    assert (report_dir / "xauusd" / "matrix_mtf_2025-01-01_2025-01-10.csv").exists()


def test_htf_exit_only_ignores_ltf_flip_and_exits_on_htf(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=120)
    ohlc = stream_ticks_to_ohlc(csv_path, timeframe_minutes=30)

    # Keep HTF bias = +1 for the first 80% of bars, then flip to -1
    cutoff = int(len(ohlc) * 0.8)
    htf_bias = pd.Series(
        [1 if i < cutoff else -1 for i in range(len(ohlc))],
        index=ohlc.index,
    )

    res = run_backtest(
        ohlc,
        strategy_kwargs={
            "entry_gate": htf_bias,
            "exit_gate": htf_bias,
            "htf_exit_only": True,
        },
        cash=10_000.0,
        commission_per_unit=0.0,
    )
    trades = res["trades"]
    assert len(trades) >= 1
    assert trades[0]["direction"] == "LONG"
    assert trades[0]["exit_reason"] == "exit_gate"
    # Must not exit before the HTF flip at cutoff
    assert trades[0]["exit_dt"] >= ohlc.index[cutoff]


def test_mtf_ex_matrix_mode_runs_all_16_combos(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    df_ex = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=2,
        mtf_ex=True,
    )
    expected_ids = [
        "M5-V0", "M5-MTF-H1-EX", "M5-MTF-H4-EX",
        "M15-V0", "M15-MTF-H1-EX", "M15-MTF-H2-EX", "M15-MTF-H4-EX",
        "M30-V0", "M30-MTF-H1-EX", "M30-MTF-H2-EX", "M30-MTF-H4-EX",
        "H1-V0", "H1-MTF-H2-EX", "H1-MTF-H4-EX",
        "H2-V0", "H2-MTF-H4-EX",
    ]
    assert list(df_ex["Combo ID"]) == expected_ids
    assert "Delta PF vs V0" in df_ex.columns
    assert (report_dir / "xauusd" / "matrix_mtf_ex_2025-01-01_2025-01-10.csv").exists()


def test_compute_period_stats_yearly_and_monthly():
    idx = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-06-01T00:00:00Z",
            "2024-12-31T00:00:00Z",
            "2025-01-31T00:00:00Z",
            "2025-02-28T00:00:00Z",
        ]
    )
    eq = pd.Series([100.0, 110.0, 120.0, 108.0, 120.0], index=idx)
    stats = compute_period_stats(eq)
    assert stats["years"]["2024 %"] == pytest.approx(20.0)
    assert stats["years"]["2025 %"] == pytest.approx(0.0)
    assert stats["pos_mo"] == "3/5"
    assert stats["worst_mo"] == pytest.approx(-10.0)


def test_all_combos_and_monthly_stats(tmp_path):
    csv_path = _make_synthetic_ticks_for_matrix(tmp_path, n_hours=200)
    cache_dir = tmp_path / "cache"
    report_dir = tmp_path / "reports"

    df_all = run_matrix_lab(
        symbol="xauusd",
        start="2025-01-01",
        end="2025-01-10",
        csv_paths=[csv_path],
        cache_dir=cache_dir,
        report_dir=report_dir,
        cash=10_000.0,
        workers=2,
        all_combos=True,
        monthly_stats=True,
        top_monthly=3,
    )
    # No duplicate Combo IDs
    assert len(df_all["Combo ID"]) == len(set(df_all["Combo ID"]))
    assert "M15-V8" in set(df_all["Combo ID"])
    assert "H1-MTF-H4-EX" in set(df_all["Combo ID"])
    assert "Pos Mo" in df_all.columns
    assert "Worst Mo %" in df_all.columns
    assert (report_dir / "xauusd" / "matrix_all_2025-01-01_2025-01-10.csv").exists()
    assert (report_dir / "xauusd" / "matrix_all_top_monthly_2025-01-01_2025-01-10.csv").exists()
