"""Pure raw Renko multi-timeframe baseline sweep (30m, 1H, 2H, 4H)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from backtest.data import stream_ticks_to_ohlc
from backtest.runner import run_backtest

TIMEFRAMES: list[tuple[str, int]] = [
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]

RAW_RENKO_KWARGS: dict[str, Any] = {
    "mode": "ATR",
    "modevalue": 14,
    "boxsize": 10.0,
    "source": "hl",
    "breakout_length": 1,
    "min_box_pct": 0.0,
    "tremalen": 34,
    "barcountwhip": 3,
    "thsreversal": 3.0,
    "thsreversal2": 1.5,
    "signal_mode": "botrend",
    "use_mtrend_gate": False,
    "exit_on_waitit": False,
    "risk_pct": 1.0,
    "size": 0.1,
}


def _load_continuous_ohlc(csv_paths: Iterable[str | Path], tf_minutes: int) -> pd.DataFrame:
    """Stream and concatenate multiple tick CSVs into a continuous OHLCV DataFrame."""
    frames: list[pd.DataFrame] = []
    for p in sorted(Path(x) for x in csv_paths):
        df = stream_ticks_to_ohlc(p, timeframe_minutes=tf_minutes)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    combined = pd.concat(frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def _compute_metrics(
    trades: list[dict[str, Any]],
    equity_curve: list[tuple[pd.Timestamp, float]],
    initial_cash: float,
) -> dict[str, Any]:
    """Compute Return %, Trades, Win Rate %, PF, Max DD %, and Sharpe from trades & equity."""
    if not equity_curve:
        return {
            "return_pct": 0.0,
            "trades": 0,
            "win_rate": 0.0,
            "pf": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
        }

    eq_vals = np.array([float(v) for _, v in equity_curve], dtype=float)
    start_eq = eq_vals[0] if eq_vals[0] > 0 else initial_cash
    end_eq = eq_vals[-1]
    return_pct = ((end_eq - start_eq) / start_eq) * 100.0 if start_eq > 0 else 0.0

    # Max Drawdown %
    peaks = np.maximum.accumulate(eq_vals)
    drawdowns = np.where(peaks > 0, (peaks - eq_vals) / peaks * 100.0, 0.0)
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Daily Sharpe (annualized 252 trading days)
    eq_series = pd.Series(
        eq_vals, index=pd.DatetimeIndex([dt for dt, _ in equity_curve])
    )
    daily_eq = eq_series.resample("1D").last().dropna()
    daily_rets = daily_eq.pct_change().dropna()
    if len(daily_rets) > 1 and daily_rets.std(ddof=1) > 0:
        sharpe = float((daily_rets.mean() / daily_rets.std(ddof=1)) * math.sqrt(252.0))
    else:
        sharpe = 0.0

    n_trades = len(trades)
    if n_trades == 0:
        return {
            "return_pct": return_pct,
            "trades": 0,
            "win_rate": 0.0,
            "pf": 0.0,
            "max_dd": max_dd,
            "sharpe": sharpe,
        }

    pnls = [float(t["pnl"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    win_rate = (len(wins) / n_trades) * 100.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.99 if gross_profit > 0 else 0.0)

    return {
        "return_pct": return_pct,
        "trades": n_trades,
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd,
        "sharpe": sharpe,
    }


def run_raw_renko_tf_sweep(
    csv_paths: Iterable[str | Path],
    commission_per_unit: float,
    cash: float = 100_000.0,
    years: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run pure raw Renko across 30m, 1H, 2H, 4H on continuous tick data."""
    paths = list(csv_paths)
    results: dict[str, dict[str, Any]] = {}

    for tf_label, tf_min in TIMEFRAMES:
        ohlc = _load_continuous_ohlc(paths, tf_min)
        bt_res = run_backtest(
            ohlc,
            commission_per_unit=commission_per_unit,
            cash=cash,
            strategy_kwargs=RAW_RENKO_KWARGS,
        )
        trades = bt_res["trades"]
        eq_curve = bt_res["equity_curve"]
        combined_metrics = _compute_metrics(trades, eq_curve, cash)

        by_year: dict[str, dict[str, Any]] = {}
        if years:
            for yr in years:
                yr_trades = [t for t in trades if t["exit_dt"].year == yr]
                yr_eq = [(dt, v) for dt, v in eq_curve if dt.year == yr]
                by_year[str(yr)] = _compute_metrics(yr_trades, yr_eq, cash)

        combined_metrics["by_year"] = by_year
        results[tf_label] = combined_metrics

    return results


def _print_table(asset_name: str, results: dict[str, dict[str, Any]], combined_label: str) -> None:
    print(f"\n=== {asset_name} Pure Raw Renko Multi-Timeframe Baseline ===")
    header = f"{'Timeframe':<10} | {'Period':<14} | {'Return %':>9} | {'Trades':>6} | {'Win Rate %':>10} | {'PF':>6} | {'Max DD %':>8} | {'Sharpe':>6}"
    print(header)
    print("-" * len(header))
    for tf_label, _ in TIMEFRAMES:
        m = results[tf_label]
        for yr_str, ym in m.get("by_year", {}).items():
            print(
                f"{tf_label:<10} | {yr_str:<14} | {ym['return_pct']:>8.2f}% | {ym['trades']:>6d} | "
                f"{ym['win_rate']:>9.2f}% | {ym['pf']:>6.2f} | {ym['max_dd']:>7.2f}% | {ym['sharpe']:>6.2f}"
            )
        print(
            f"{tf_label:<10} | {combined_label:<14} | {m['return_pct']:>8.2f}% | {m['trades']:>6d} | "
            f"{m['win_rate']:>9.2f}% | {m['pf']:>6.2f} | {m['max_dd']:>7.2f}% | {m['sharpe']:>6.2f}"
        )
        print("-" * len(header))


def main() -> None:
    btc_paths = sorted(Path("data/btcusd").glob("*.csv"))
    if btc_paths:
        btc_res = run_raw_renko_tf_sweep(
            btc_paths,
            commission_per_unit=30.0,
            cash=100_000.0,
            years=[2024, 2025, 2026],
        )
        _print_table("BTCUSD", btc_res, "36m Combined")
    else:
        print("No BTCUSD CSVs found in data/btcusd/")

    xau_paths = sorted(Path("data/xauusd").glob("*.csv"))
    if xau_paths:
        xau_res = run_raw_renko_tf_sweep(
            xau_paths,
            commission_per_unit=0.35,
            cash=100_000.0,
            years=[2025, 2026],
        )
        _print_table("XAUUSD", xau_res, "24m Combined")
    else:
        print("No XAUUSD CSVs found in data/xauusd/")


if __name__ == "__main__":
    main()
