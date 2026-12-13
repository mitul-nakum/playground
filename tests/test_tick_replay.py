"""TDD tests for chunked raw-tick Bid/Ask replay engine."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest.tick_replay import (
    CausalEMA,
    TickReplayEngine,
    compute_monthly_breakdown,
    compute_regime_diagnostics,
    replay_ticks_from_csv,
)


def _make_tick_csv(tmp_path, filename: str = "ticks.csv", n_hours: int = 120):
    base_ts = int(pd.Timestamp("2025-07-01T00:00:00Z").timestamp() * 1000)
    rows = []
    price = 2000.0
    total_ticks = n_hours * 4  # every 15 minutes
    for i in range(total_ticks):
        ts = base_ts + i * 15 * 60 * 1000
        if i < total_ticks // 3:
            price += 2.0
        elif i < (2 * total_ticks) // 3:
            price -= 2.0
        else:
            price += 2.0
        rows.append(
            {
                "timestamp": ts,
                "bidPrice": price - 0.25,
                "askPrice": price + 0.25,
                "bidVolume": 1.0,
                "askVolume": 1.0,
            }
        )
    csv_path = tmp_path / filename
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_long_fills_at_ask_and_closes_at_bid_short_opposite():
    engine = TickReplayEngine(initial_cash=10_000.0, slippage=0.0)
    t0 = pd.Timestamp("2025-07-01T00:00:00Z")
    # Open Long at ask=2000.50, close at bid=2009.50 (spread = 0.50 each side)
    engine.open_position("LONG", size=1.0, bid=2000.0, ask=2000.5, dt=t0)
    assert engine.pos_entry_price == 2000.5

    t1 = pd.Timestamp("2025-07-01T01:00:00Z")
    engine.close_position(bid=2009.5, ask=2010.0, dt=t1, reason="test")
    assert len(engine.trades) == 1
    assert engine.trades[0]["entry_price"] == 2000.5
    assert engine.trades[0]["exit_price"] == 2009.5
    assert engine.trades[0]["pnl"] == pytest.approx(9.0)

    # Open Short at bid=2010.0, close at ask=2000.5
    engine.open_position("SHORT", size=1.0, bid=2010.0, ask=2010.5, dt=t1)
    assert engine.pos_entry_price == 2010.0
    t2 = pd.Timestamp("2025-07-01T02:00:00Z")
    engine.close_position(bid=2000.0, ask=2000.5, dt=t2, reason="test")
    assert len(engine.trades) == 2
    assert engine.trades[1]["pnl"] == pytest.approx(9.5)


def test_replay_ticks_from_csv_runs_all_3_strategies(tmp_path):
    csv_path = _make_tick_csv(tmp_path, n_hours=120)
    results = replay_ticks_from_csv(
        csv_paths=[csv_path],
        start="2025-07-01",
        end="2025-07-10",
        initial_cash=10_000.0,
        slippage=0.0,
    )
    assert set(results.keys()) == {"H4-V8", "H1-MTF-H4-EX", "M30-V9"}
    for name, m in results.items():
        assert "return_pct" in m
        assert "trades" in m
        assert "win_rate" in m
        assert "pf" in m
        assert "max_dd" in m
        assert "sharpe" in m
        assert "avg_spread" in m


def test_compute_monthly_breakdown_splits_months_cleanly():
    idx = pd.to_datetime(
        [
            "2025-01-01T00:00:00Z",
            "2025-01-15T00:00:00Z",
            "2025-01-31T00:00:00Z",
            "2025-02-01T00:00:00Z",
            "2025-02-15T00:00:00Z",
            "2025-02-28T00:00:00Z",
        ]
    )
    eq = pd.Series([100.0, 105.0, 110.0, 110.0, 99.0, 121.0], index=idx)
    trades = [
        {"exit_dt": pd.Timestamp("2025-01-20T00:00:00Z"), "pnl": 10.0},
        {"exit_dt": pd.Timestamp("2025-02-10T00:00:00Z"), "pnl": -5.0},
        {"exit_dt": pd.Timestamp("2025-02-20T00:00:00Z"), "pnl": 15.0},
    ]
    df = compute_monthly_breakdown(eq, trades)
    assert list(df.index) == ["2025-01", "2025-02"]
    assert df.loc["2025-01", "Return %"] == pytest.approx(10.0)
    assert df.loc["2025-01", "Trades"] == 1
    assert df.loc["2025-02", "Trades"] == 2
    assert df.loc["2025-02", "Max DD %"] == pytest.approx(10.0)


def test_replay_ticks_from_csv_full_range_when_start_end_none(tmp_path):
    csv_path = _make_tick_csv(tmp_path, n_hours=120)
    results = replay_ticks_from_csv(
        csv_paths=[csv_path],
        start=None,
        end=None,
        initial_cash=10_000.0,
        slippage=0.0,
    )
    assert set(results.keys()) == {"H4-V8", "H1-MTF-H4-EX", "M30-V9"}
    assert "equity_curve" in results["H4-V8"]
    assert "trades_list" in results["H4-V8"]


def test_compute_regime_diagnostics_splits_regimes_and_sides():
    trades = [
        {"direction": "LONG", "exit_dt": pd.Timestamp("2025-03-01T00:00:00Z"), "pnl": 200.0},
        {"direction": "SHORT", "exit_dt": pd.Timestamp("2025-04-01T00:00:00Z"), "pnl": -100.0},
        {"direction": "LONG", "exit_dt": pd.Timestamp("2025-08-01T00:00:00Z"), "pnl": 300.0},
        {"direction": "SHORT", "exit_dt": pd.Timestamp("2025-09-01T00:00:00Z"), "pnl": 150.0},
    ]
    df = compute_regime_diagnostics(trades, split_date="2025-07-01", initial_cash=10_000.0)
    assert len(df) == 6  # 2 regimes * 3 sides (ALL, LONG, SHORT)
    r1_all = df[(df["Regime"] == "Regime 1: Pre-Split") & (df["Side"] == "ALL")].iloc[0]
    assert r1_all["Trades"] == 2
    assert r1_all["Total PnL %"] == pytest.approx(1.0)
    assert r1_all["Win Rate %"] == pytest.approx(50.0)
    assert r1_all["PF"] == pytest.approx(2.0)
    assert r1_all["Payoff Ratio"] == pytest.approx(2.0)

    r2_short = df[(df["Regime"] == "Regime 2: Post-Split") & (df["Side"] == "SHORT")].iloc[0]
    assert r2_short["Trades"] == 1
    assert r2_short["Total PnL %"] == pytest.approx(1.5)


def test_causal_ema_warmup_and_values():
    ema = CausalEMA(period=3)
    assert ema.update(10.0) is None
    assert ema.update(12.0) is None
    val = ema.update(14.0)
    assert val is not None
    assert val > 10.0


def test_h2_macro_mode_runs_all_6_strategies(tmp_path):
    csv_path = _make_tick_csv(tmp_path, n_hours=120)
    results = replay_ticks_from_csv(
        csv_paths=[csv_path],
        start=None,
        end=None,
        initial_cash=10_000.0,
        slippage=0.0,
        h2_macro=True,
    )
    assert set(results.keys()) == {
        "H1-MTF-H2-EX",
        "H1-MTF-H2-EX-EMA50",
        "H1-MTF-H2-EX-EMA200",
        "H2-V9",
        "H2-V9-EMA50",
        "H1-MTF-H4-EX-EMA50",
    }


def test_evaluate_portfolio_combos_ranks_subsets_and_computes_full_combined():
    from runners.run_portfolio_lab import evaluate_portfolio_combos

    dates = pd.date_range("2025-01-01", periods=6, freq="1D", tz="UTC")
    curves = {
        "A": [(d, v) for d, v in zip(dates, [10000, 10200, 9900, 10300, 10500, 10700])],
        "B": [(d, v) for d, v in zip(dates, [10000, 9900, 10250, 10350, 10300, 10600])],
        "C": [(d, v) for d, v in zip(dates, [10000, 10050, 10020, 10080, 10100, 10150])],
    }
    trades_by_strat = {"A": [{"pnl": 1.0}] * 3, "B": [{"pnl": 1.0}] * 4, "C": [{"pnl": 1.0}] * 2}

    full_df, combos_df, corr_df = evaluate_portfolio_combos(
        curves=curves,
        trades_by_strat=trades_by_strat,
        strat_names=["A", "B", "C"],
    )

    # Full-set table has both Equal-Weight and Additive
    assert list(full_df["Mode"]) == ["Equal-Weight", "Additive"]
    assert full_df.iloc[0]["Trades"] == 9
    # 3 strategies => 2-bot (3) + 3-bot (1) = 4 subsets
    assert len(combos_df) == 4
    # Sorted descending by Calmar
    assert combos_df["Calmar"].is_monotonic_decreasing
    # Correlation matrix is 3x3 with 1.0 on diagonal
    assert corr_df.shape == (3, 3)
    for name in ["A", "B", "C"]:
        assert corr_df.loc[name, name] == pytest.approx(1.0)


def test_evaluate_portfolio_combos_additive_mode():
    from runners.run_portfolio_lab import evaluate_portfolio_combos

    dates = pd.date_range("2025-01-01", periods=6, freq="1D", tz="UTC")
    curves = {
        "A": [(d, v) for d, v in zip(dates, [10000, 10200, 9900, 10300, 10500, 10700])],
        "B": [(d, v) for d, v in zip(dates, [10000, 9900, 10250, 10350, 10300, 10600])],
        "C": [(d, v) for d, v in zip(dates, [10000, 10050, 10020, 10080, 10100, 10150])],
    }
    trades_by_strat = {"A": [{"pnl": 1.0}] * 3, "B": [{"pnl": 1.0}] * 4, "C": [{"pnl": 1.0}] * 2}

    _, add_combos_df, _ = evaluate_portfolio_combos(
        curves=curves,
        trades_by_strat=trades_by_strat,
        strat_names=["A", "B", "C"],
        weight_mode="additive",
    )
    assert len(add_combos_df) == 4
    assert (add_combos_df["Mode"] == "Additive").all()
    assert add_combos_df["Calmar"].is_monotonic_decreasing
    # Additive 3-bot return should be higher than Equal-Weight 3-bot return
    full_add = add_combos_df[add_combos_df["Bots"] == 3].iloc[0]
    assert full_add["Return %"] > 10.0


def test_additive_monthly_breakdown_computes_monthly_returns():
    from backtest.tick_replay import compute_monthly_breakdown
    from runners.run_portfolio_lab import combine_equity_curves

    dates = pd.date_range("2025-01-15", "2025-03-15", freq="1D", tz="UTC")
    curves = {
        "A": [(d, 10000.0 + i * 50.0) for i, d in enumerate(dates)],
        "B": [(d, 10000.0 + i * 50.0) for i, d in enumerate(dates)],
    }
    port_add = combine_equity_curves(curves, {"A": 1.0, "B": 1.0})
    trades = [{"exit_dt": pd.Timestamp("2025-02-01T00:00:00Z"), "pnl": 100.0}]
    m_df = compute_monthly_breakdown(port_add["equity_curve"], trades)
    assert list(m_df.index) == ["2025-01", "2025-02", "2025-03"]
    assert m_df.loc["2025-02", "Trades"] == 1
    assert (m_df["Return %"] > 0).all()
