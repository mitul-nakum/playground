"""Phase 3: GK XAUUSD Sniper Exit Optimization (Trailing SL & Break-Even Runner)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos.gk_xauusd_sniper import GKXauusdSniperState
from runners.run_gk_phase1_sweep import _load_ohlc
from runners.run_gk_phase2_mtf_matrix import build_htf_trend_series

DATA_DIR = Path("data/xauusd")
REPORT_CSV = Path("reports/gk_phase3_exit_sweep.csv")

EXIT_MODES: list[tuple[str, float, float, bool]] = [
    # (name, fixed_tp, trail_atr_mult, be_at_11)
    ("baseline_tp11", 11.0, 0.0, False),
    ("trail_atr_1.5", 0.0, 1.5, False),
    ("trail_atr_2.0", 0.0, 2.0, False),
    ("trail_atr_2.5", 0.0, 2.5, False),
    ("be11_trail_2.0", 0.0, 2.0, True),
]


def simulate_gk_exit(
    df_entry: pd.DataFrame,
    htf_series: list[tuple[pd.Timestamp, bool, bool]] | None,
    fixed_tp: float = 0.0,
    trail_atr_mult: float = 2.0,
    be_at_11: bool = False,
    risk_pct: float = 1.0,
    leverage: float = 100.0,
    commission_per_unit: float = 0.35,
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    """Run strictly causal GK simulation with configurable trailing SL / BE runner."""
    algo = GKXauusdSniperState(tp_move=11.0)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0
    pos_units = 0.0
    entry_price = 0.0
    peak_price = 0.0
    trough_price = 0.0
    sl_price: float | None = None

    htf_idx = 0
    n_htf = len(htf_series) if htf_series is not None else 0
    htf_bull = htf_series is None
    htf_bear = htf_series is None

    for dt, row in df_entry.iterrows():
        if htf_series is not None:
            while htf_idx < n_htf and htf_series[htf_idx][0] <= dt:
                _, htf_bull, htf_bear = htf_series[htf_idx]
                htf_idx += 1

        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row.get("volume", 1.0))

        res = algo.update(dt, o, h, l, c, v)

        # 1. Check SL / Trailing SL / Fixed TP on current bar
        if pos_dir == 1:
            if sl_price is not None and l <= sl_price:
                exit_p = sl_price
                pnl = (exit_p - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            elif fixed_tp > 0 and h >= entry_price + fixed_tp:
                exit_p = entry_price + fixed_tp
                pnl = (exit_p - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            else:
                peak_price = max(peak_price, h)
                if trail_atr_mult > 0:
                    cand_sl = peak_price - trail_atr_mult * res.atr
                    if be_at_11 and peak_price >= entry_price + 11.0:
                        cand_sl = max(cand_sl, entry_price)
                    sl_price = cand_sl if sl_price is None else max(sl_price, cand_sl)

        elif pos_dir == -1:
            if sl_price is not None and h >= sl_price:
                exit_p = sl_price
                pnl = (entry_price - exit_p) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            elif fixed_tp > 0 and l <= entry_price - fixed_tp:
                exit_p = entry_price - fixed_tp
                pnl = (entry_price - exit_p) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            else:
                trough_price = min(trough_price, l)
                if trail_atr_mult > 0:
                    cand_sl = trough_price + trail_atr_mult * res.atr
                    if be_at_11 and trough_price <= entry_price - 11.0:
                        cand_sl = min(cand_sl, entry_price)
                    sl_price = cand_sl if sl_price is None else min(sl_price, cand_sl)

        # 2. Opposite flip exit + MTF-gated new entry
        if res.final_buy:
            if pos_dir == -1:
                pnl = (entry_price - c) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            if pos_dir == 0 and htf_bull:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * leverage * 0.95) / c)
                pos_dir = 1
                entry_price = c
                peak_price = c
                sl_price = (c - trail_atr_mult * res.atr) if trail_atr_mult > 0 else None
        elif res.final_sell:
            if pos_dir == 1:
                pnl = (c - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
                sl_price = None
            if pos_dir == 0 and htf_bear:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * leverage * 0.95) / c)
                pos_dir = -1
                entry_price = c
                trough_price = c
                sl_price = (c + trail_atr_mult * res.atr) if trail_atr_mult > 0 else None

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
        "equity_curve": equity_curve,
    }


def main() -> None:
    csvs = sorted(DATA_DIR.glob("xauusd-tick-2025-*.csv"))
    print(f"Phase 3 Exit Sweep (Full Year 2025-01..2025-12, {len(csvs)} files)")

    df_15m = _load_ohlc(csvs, 15)
    df_1h = _load_ohlc(csvs, 60)
    df_2h = _load_ohlc(csvs, 120)
    df_1d = _load_ohlc(csvs, 1440)
    htf_1d = build_htf_trend_series(df_1d, 1440)

    combos = [
        ("15m+1D", df_15m, htf_1d),
        ("1H+1D", df_1h, htf_1d),
        ("2H+1D", df_2h, htf_1d),
        ("2H_solo", df_2h, None),
    ]

    rows: list[dict[str, Any]] = []
    print("-" * 92)
    print(f"{'Combo':<10} {'Exit Mode':<16} {'Return %':>9} {'Trades':>7} {'Win %':>7} {'PF':>7} {'MaxDD %':>8} {'Sharpe':>7}")
    print("-" * 92)
    for cname, df_e, htf in combos:
        for ename, ftp, tmult, be11 in EXIT_MODES:
            m = simulate_gk_exit(df_e, htf, fixed_tp=ftp, trail_atr_mult=tmult, be_at_11=be11)
            rows.append({"combo": cname, "exit_mode": ename, **m})
            print(
                f"{cname:<10} {ename:<16} {m['return_pct']:>9.2f} {m['trades']:>7d} "
                f"{m['win_rate']:>7.2f} {m['pf']:>7.2f} {m['max_dd']:>8.2f} {m['sharpe']:>7.2f}"
            )

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORT_CSV, index=False)
    print(f"\nSaved Phase 3 exit sweep to: {REPORT_CSV}")


if __name__ == "__main__":
    main()
