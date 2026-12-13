"""12-month BTCUSD ablation benchmark for Renko + mtrend strategy filters."""

from __future__ import annotations

import glob
import math
from dataclasses import dataclass
from typing import Any

import backtrader as bt
import pandas as pd

from backtest.data import stream_ticks_to_ohlc
from backtest.runner import RenkoMtrendStrategy


@dataclass(frozen=True)
class AblationConfig:
    name: str
    kwargs: dict[str, Any]


def build_ablation_matrix() -> list[AblationConfig]:
    """Return the ablation configurations specified for PF benchmarking."""
    base = dict(
        breakout_length=2,
        require_mtrend=True,
        require_waitit_zero=True,
        stop_mode="tsl",
        hard_stop_boxes=3.0,
        sideways_mode="off",
        sideways_threshold=55,
        exit_on_waitit=False,
        exit_on_botrend_flip=False,
        veto_sideways_entries=False,
        require_botrend_confluence=False,
        min_box_pct=0.0,
    )
    return [
        AblationConfig("Baseline", dict(base)),
        AblationConfig("Lever 1A: exit_on_waitit", {**base, "exit_on_waitit": True}),
        AblationConfig("Lever 1B: exit_on_botrend_flip", {**base, "exit_on_botrend_flip": True}),
        AblationConfig("Lever 2: veto_sideways_entries", {**base, "veto_sideways_entries": True}),
        AblationConfig("Lever 3a: min_box_pct=0.004", {**base, "min_box_pct": 0.004}),
        AblationConfig("Lever 3b: min_box_pct=0.006", {**base, "min_box_pct": 0.006}),
        AblationConfig("Lever 3c: min_box_pct=0.008", {**base, "min_box_pct": 0.008}),
        AblationConfig("Lever 4: require_botrend_confluence", {**base, "require_botrend_confluence": True}),
        AblationConfig(
            "Combined Best",
            {
                **base,
                "exit_on_waitit": True,
                "veto_sideways_entries": True,
                "min_box_pct": 0.006,
            },
        ),
    ]


def run_ablation_benchmark(
    data_glob: str = "data/btcusd-tick-2026-*.csv",
    timeframe_minutes: int = 30,
    initial_cash: float = 10_000.0,
    fixed_fee_per_btc: float = 30.0,
    risk_pct: float = 1.0,
) -> list[dict[str, Any]]:
    """Stream monthly tick CSVs once and run sequential compounding for each config."""
    files = sorted(glob.glob(data_glob))
    if not files:
        raise FileNotFoundError(f"No data files matched {data_glob}")

    monthly_dfs = [
        (f.split("btcusd-tick-")[1][:7], stream_ticks_to_ohlc(f, timeframe_minutes=timeframe_minutes))
        for f in files
    ]

    rows: list[dict[str, Any]] = []
    for cfg in build_ablation_matrix():
        cash = initial_cash
        all_eq: list[tuple[pd.Timestamp, float]] = []
        all_closed: list[dict[str, Any]] = []

        for _, df in monthly_dfs:
            c = bt.Cerebro()
            c.broker.setcash(cash)
            c.broker.setcommission(
                commission=fixed_fee_per_btc,
                commtype=bt.CommInfoBase.COMM_FIXED,
            )
            c.adddata(bt.feeds.PandasData(dataname=df))
            c.addstrategy(RenkoMtrendStrategy, risk_pct=risk_pct, **cfg.kwargs)
            strat = c.run()[0]
            cash = float(c.broker.getvalue())
            all_eq.extend(strat.equity_curve)
            all_closed.extend(t for t in strat.trades_log if t["pnl"] is not None)

        wins = [t["pnl"] for t in all_closed if t["pnl"] > 0]
        losses = [t["pnl"] for t in all_closed if t["pnl"] <= 0]
        pf = (sum(wins) / abs(sum(losses))) if losses else float("inf")
        wr = (len(wins) / len(all_closed) * 100.0) if all_closed else 0.0

        eq = pd.Series([v for _, v in all_eq], index=[dt for dt, _ in all_eq])
        peak = eq.cummax()
        max_dd = float(((peak - eq) / peak * 100.0).max()) if len(eq) else 0.0
        daily_ret = eq.resample("1D").last().pct_change().dropna()
        sharpe = (
            float(daily_ret.mean() / daily_ret.std() * math.sqrt(365))
            if len(daily_ret) > 1 and daily_ret.std() > 0
            else 0.0
        )

        rows.append(
            {
                "Config": cfg.name,
                "Final Equity": cash,
                "Return %": (cash / initial_cash - 1.0) * 100.0,
                "Trades": len(all_closed),
                "Win Rate %": wr,
                "PF": pf,
                "Max DD %": max_dd,
                "Sharpe": sharpe,
            }
        )
    return rows


def format_ablation_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark results into a clean aligned table."""
    header = (
        f"{'Config':36s} | {'Final Equity':>12s} | {'Return %':>8s} | "
        f"{'Trades':>6s} | {'Win Rate %':>10s} | {'PF':>5s} | {'Max DD %':>8s} | {'Sharpe':>6s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r['Config']:36s} | ${r['Final Equity']:11,.2f} | {r['Return %']:+7.2f}% | "
            f"{r['Trades']:6d} | {r['Win Rate %']:9.2f}% | {r['PF']:5.2f} | "
            f"{r['Max DD %']:7.2f}% | {r['Sharpe']:6.2f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_ablation_benchmark()
    print(format_ablation_table(results))
