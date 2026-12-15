"""Renko mTrend Trailing SL Sweep (2025 In-Sample & 2026 OOS) on XAUUSD."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from algos.renko_mtrend import RenkoMtrendState
from runners.run_raw_renko_tf_sweep import _compute_metrics, _load_continuous_ohlc

DATA_DIR = Path("/Users/mitulnakum/Developer/py/playground/data/xauusd")
TIMEFRAMES: list[tuple[str, int]] = [
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]

EXIT_MODES: list[dict[str, Any]] = [
    {"name": "baseline_flip", "kind": "flip", "mult": 0.0},
    {"name": "trail_atr_1.5", "kind": "atr", "mult": 1.5},
    {"name": "trail_atr_2.0", "kind": "atr", "mult": 2.0},
    {"name": "trail_atr_2.5", "kind": "atr", "mult": 2.5},
    {"name": "trail_atr_3.0", "kind": "atr", "mult": 3.0},
    {"name": "trail_box_2.0", "kind": "box", "mult": 2.0},
    {"name": "trail_box_3.0", "kind": "box", "mult": 3.0},
]


def simulate_renko_exit(
    ohlc: pd.DataFrame,
    exit_cfg: dict[str, Any],
    cash: float = 10_000.0,
    risk_pct: float = 0.01,
    commission_per_unit: float = 0.35,
    leverage: float = 100.0,
    atr_len: int = 14,
) -> tuple[list[dict[str, Any]], list[tuple[pd.Timestamp, float]]]:
    """Simulate Renko mTrend with optional ATR or Box trailing SL (strictly causal)."""
    state = RenkoMtrendState()
    equity = float(cash)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    pos_dir = 0
    entry_price = 0.0
    entry_dt: pd.Timestamp | None = None
    units = 0.0
    sl_price = 0.0
    best_price = 0.0

    # Causal Wilder ATR(14)
    prev_close: float | None = None
    atr_val: float | None = None
    tr_buf: list[float] = []

    kind = exit_cfg["kind"]
    mult = float(exit_cfg["mult"])

    for dt, row in ohlc.iterrows():
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row.get("volume", 0.0))

        tr = h - l if prev_close is None else max(h - l, abs(h - prev_close), abs(l - prev_close))
        prev_close = c
        if atr_val is None:
            tr_buf.append(tr)
            if len(tr_buf) == atr_len:
                atr_val = sum(tr_buf) / atr_len
        else:
            atr_val = (atr_val * (atr_len - 1) + tr) / atr_len

        res = state.update(dt, o, h, l, c, v)
        sig = res.mtrend_change  # +1 buy, -1 sell, 0 hold

        # 1. Check trailing SL on current bar if in position
        if pos_dir != 0 and kind != "flip":
            trail_dist = (atr_val * mult) if (kind == "atr" and atr_val is not None) else (res.box * mult)
            hit_sl = False
            exit_px = c
            if pos_dir == 1:
                if l <= sl_price:
                    hit_sl = True
                    exit_px = min(o, sl_price) if o < sl_price else sl_price
                else:
                    if h > best_price:
                        best_price = h
                        sl_price = max(sl_price, best_price - trail_dist)
            else:
                if h >= sl_price:
                    hit_sl = True
                    exit_px = max(o, sl_price) if o > sl_price else sl_price
                else:
                    if l < best_price:
                        best_price = l
                        sl_price = min(sl_price, best_price + trail_dist)

            if hit_sl:
                gross = (exit_px - entry_price) * units * pos_dir
                comm = 2.0 * commission_per_unit * units
                net = gross - comm
                equity += net
                trades.append(
                    {
                        "entry_dt": entry_dt,
                        "exit_dt": dt,
                        "dir": pos_dir,
                        "entry": entry_price,
                        "exit": exit_px,
                        "units": units,
                        "pnl": net,
                        "reason": "trail_sl",
                    }
                )
                pos_dir = 0

        # 2. Check opposite Renko mTrend flip
        if sig != 0 and pos_dir != 0 and sig != pos_dir:
            gross = (c - entry_price) * units * pos_dir
            comm = 2.0 * commission_per_unit * units
            net = gross - comm
            equity += net
            trades.append(
                {
                    "entry_dt": entry_dt,
                    "exit_dt": dt,
                    "dir": pos_dir,
                    "entry": entry_price,
                    "exit": c,
                    "units": units,
                    "pnl": net,
                    "reason": "flip",
                }
            )
            pos_dir = 0

        # 3. Enter on new signal if flat
        if sig != 0 and pos_dir == 0 and equity > 0:
            if kind == "atr" and atr_val is not None and atr_val > 0:
                stop_dist = atr_val * mult
            else:
                stop_dist = max(res.box * (mult if kind == "box" else 2.0), 1e-6)

            risk_amt = equity * risk_pct
            raw_units = risk_amt / stop_dist
            max_units = (equity * leverage) / c
            units = min(raw_units, max_units)
            if units > 0:
                pos_dir = sig
                entry_price = c
                entry_dt = dt
                best_price = c
                sl_price = c - stop_dist if pos_dir == 1 else c + stop_dist

        equity_curve.append((dt, equity))

    return trades, equity_curve


def main() -> None:
    csv_paths = sorted(DATA_DIR.glob("*.csv"))
    rows: list[dict[str, Any]] = []

    print("\n=== Renko mTrend Trailing SL Sweep (XAUUSD, $10,000, 1% Risk) ===")
    header = (
        f"{'TF':<4} | {'Exit Mode':<14} | "
        f"{'2025 Ret%':>9} | {'2025 DD%':>8} | {'2025 PF':>7} | {'2025 Shp':>8} | "
        f"{'2026 Ret%':>9} | {'2026 DD%':>8} | {'2026 PF':>7} | {'2026 Shp':>8}"
    )
    print(header)
    print("-" * len(header))

    for tf_label, tf_min in TIMEFRAMES:
        ohlc = _load_continuous_ohlc(csv_paths, tf_min)
        for cfg in EXIT_MODES:
            trades, eq_curve = simulate_renko_exit(ohlc, cfg)
            t25 = [t for t in trades if t["exit_dt"].year == 2025]
            e25 = [(dt, v) for dt, v in eq_curve if dt.year == 2025]
            m25 = _compute_metrics(t25, e25, 10_000.0)

            t26 = [t for t in trades if t["exit_dt"].year == 2026]
            e26 = [(dt, v) for dt, v in eq_curve if dt.year == 2026]
            m26 = _compute_metrics(t26, e26, e25[-1][1] if e25 else 10_000.0)

            print(
                f"{tf_label:<4} | {cfg['name']:<14} | "
                f"{m25['return_pct']:>8.2f}% | {m25['max_dd']:>7.2f}% | {m25['pf']:>7.2f} | {m25['sharpe']:>8.2f} | "
                f"{m26['return_pct']:>8.2f}% | {m26['max_dd']:>7.2f}% | {m26['pf']:>7.2f} | {m26['sharpe']:>8.2f}"
            )
            rows.append(
                {
                    "tf": tf_label,
                    "exit_mode": cfg["name"],
                    "ret_2025_pct": round(m25["return_pct"], 2),
                    "dd_2025_pct": round(m25["max_dd"], 2),
                    "pf_2025": round(m25["pf"], 2),
                    "sharpe_2025": round(m25["sharpe"], 2),
                    "trades_2025": m25["trades"],
                    "ret_2026_pct": round(m26["return_pct"], 2),
                    "dd_2026_pct": round(m26["max_dd"], 2),
                    "pf_2026": round(m26["pf"], 2),
                    "sharpe_2026": round(m26["sharpe"], 2),
                    "trades_2026": m26["trades"],
                }
            )

    out_path = Path("reports/renko_trailing_sl_sweep.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
