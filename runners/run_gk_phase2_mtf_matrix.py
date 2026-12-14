"""Phase 2: GK XAUUSD Sniper Adaptive MTF Entry Matrix across all (Entry TF, HTF) combos."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos.gk_xauusd_sniper import GKXauusdSniperState
from runners.run_gk_phase1_sweep import _load_ohlc

ENTRY_TFS: list[tuple[str, int]] = [
    ("5m", 5),
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]

HTF_TFS: list[tuple[str, int]] = [
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
    ("1D", 1440),
]

DATA_DIR = Path("data/xauusd")
MATRIX_CSV = Path("reports/gk_phase2_mtf_matrix.csv")


def build_htf_trend_series(df_htf: pd.DataFrame, htf_minutes: int) -> list[tuple[pd.Timestamp, bool, bool]]:
    """Precompute strictly causal closed-bar HTF (close_dt, bull_trend, bear_trend)."""
    algo = GKXauusdSniperState()
    out: list[tuple[pd.Timestamp, bool, bool]] = []
    offset = pd.Timedelta(minutes=htf_minutes)
    for dt, row in df_htf.iterrows():
        res = algo.update(
            dt,
            float(row["open"]),
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
            float(row.get("volume", 1.0)),
        )
        out.append((dt + offset, res.bull_trend, res.bear_trend))
    return out


def simulate_gk_mtf(
    df_entry: pd.DataFrame,
    htf_series: list[tuple[pd.Timestamp, bool, bool]],
    tp_move: float = 11.0,
    risk_pct: float = 1.0,
    leverage: float = 100.0,
    commission_per_unit: float = 0.35,
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    """Run strictly causal GK simulation with HTF trend gate on entries."""
    algo = GKXauusdSniperState(tp_move=tp_move)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0
    pos_units = 0.0
    entry_price = 0.0
    entry_dt: pd.Timestamp | None = None

    htf_idx = 0
    n_htf = len(htf_series)
    htf_bull = False
    htf_bear = False

    for dt, row in df_entry.iterrows():
        while htf_idx < n_htf and htf_series[htf_idx][0] <= dt:
            _, htf_bull, htf_bear = htf_series[htf_idx]
            htf_idx += 1

        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row.get("volume", 1.0))

        res = algo.update(dt, o, h, l, c, v)

        # 1. TP exit
        if pos_dir == 1 and res.buy_tp:
            exit_p = entry_price + tp_move
            pnl = (exit_p - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
            cash += pnl
            trades.append({"pnl": pnl})
            pos_dir = 0
        elif pos_dir == -1 and res.sell_tp:
            exit_p = entry_price - tp_move
            pnl = (entry_price - exit_p) * pos_units - 2.0 * commission_per_unit * pos_units
            cash += pnl
            trades.append({"pnl": pnl})
            pos_dir = 0

        # 2. Opposite flip exit (always allowed) + MTF-gated new entry
        if res.final_buy:
            if pos_dir == -1:
                pnl = (entry_price - c) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
            if pos_dir == 0 and htf_bull:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * leverage * 0.95) / c)
                pos_dir = 1
                entry_price = c
                entry_dt = dt
        elif res.final_sell:
            if pos_dir == 1:
                pnl = (c - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
            if pos_dir == 0 and htf_bear:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * leverage * 0.95) / c)
                pos_dir = -1
                entry_price = c
                entry_dt = dt

        unrealized = 0.0
        if pos_dir == 1:
            unrealized = (c - entry_price) * pos_units
        elif pos_dir == -1:
            unrealized = (entry_price - c) * pos_units
        equity_curve.append((dt, cash + unrealized))

    eq_vals = np.array([v for _, v in equity_curve], dtype=float)
    return_pct = ((eq_vals[-1] - initial_cash) / initial_cash) * 100.0 if len(eq_vals) else 0.0
    peaks = np.maximum.accumulate(eq_vals) if len(eq_vals) else np.array([initial_cash])
    max_dd = float(np.max((peaks - eq_vals) / peaks * 100.0)) if len(eq_vals) else 0.0

    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)

    rets = np.diff(eq_vals) / eq_vals[:-1] if len(eq_vals) > 1 else np.array([])
    sharpe = (
        float(np.mean(rets) / np.std(rets) * math.sqrt(252 * 24))
        if len(rets) > 1 and np.std(rets) > 0
        else 0.0
    )

    return {
        "return_pct": return_pct,
        "trades": len(trades),
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd,
        "sharpe": sharpe,
    }


def main() -> None:
    csvs = sorted(DATA_DIR.glob("xauusd-tick-2025-0[1-3].csv"))
    print(f"Phase 2 MTF Matrix on {len(csvs)} files: {[c.name for c in csvs]}")

    ohlc_cache: dict[int, pd.DataFrame] = {}
    for _, mins in sorted(set(ENTRY_TFS + HTF_TFS), key=lambda x: x[1]):
        ohlc_cache[mins] = _load_ohlc(csvs, mins)

    htf_cache: dict[int, list[tuple[pd.Timestamp, bool, bool]]] = {}
    for _, mins in HTF_TFS:
        htf_cache[mins] = build_htf_trend_series(ohlc_cache[mins], mins)

    rows: list[dict[str, Any]] = []
    print("-" * 82)
    print(f"{'Entry':<6} {'HTF':<5} {'Return %':>9} {'Trades':>7} {'Win %':>7} {'PF':>7} {'MaxDD %':>8} {'Sharpe':>7}")
    print("-" * 82)
    for e_label, e_mins in ENTRY_TFS:
        for h_label, h_mins in HTF_TFS:
            if h_mins <= e_mins:
                continue
            m = simulate_gk_mtf(ohlc_cache[e_mins], htf_cache[h_mins])
            rows.append({"entry_tf": e_label, "htf": h_label, **m})
            print(
                f"{e_label:<6} {h_label:<5} {m['return_pct']:>9.2f} {m['trades']:>7d} "
                f"{m['win_rate']:>7.2f} {m['pf']:>7.2f} {m['max_dd']:>8.2f} {m['sharpe']:>7.2f}"
            )

    MATRIX_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(MATRIX_CSV, index=False)
    print(f"\nSaved full MTF matrix to: {MATRIX_CSV}")


if __name__ == "__main__":
    main()
