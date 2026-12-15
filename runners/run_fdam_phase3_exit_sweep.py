"""Phase 3: FDAM Exit Optimization (Trailing SL, Partial TP1+BE, ATR Runners)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from algos.fdam_auction_map import FDAMAuctionMapState
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    compute_metrics,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict

REPORT_CSV = Path("reports/fdam_phase3_exit_sweep.csv")

# Top Phase 2 sleeves: (label, entry_tf, entry_min, htf_tf, htf_min, mtf_mode)
SLEEVES: list[tuple[str, str, int, str, int, str]] = [
    ("1H+2H_strict", "1H", 60, "2H", 120, "strict"),
    ("1H+2H_slope", "1H", 60, "2H", 120, "slope"),
    ("1H+4H_strict", "1H", 60, "4H", 240, "strict"),
    ("2H+1D_strict", "2H", 120, "1D", 1440, "strict"),
    ("2H+1D_slope", "2H", 120, "1D", 1440, "slope"),
    ("15m+4H_strict", "15m", 15, "4H", 240, "strict"),
]

# Exit modes: (name, mode_type, trail_atr_mult)
EXIT_MODES: list[tuple[str, str, float]] = [
    ("native_tp2", "native", 0.0),
    ("partial_tp1_be", "partial_be", 0.0),
    ("partial_tp1_trail_2.0", "partial_trail", 2.0),
    ("be_tp1_trail_2.5", "be_trail", 2.5),
    ("trail_atr_1.5", "trail", 1.5),
    ("trail_atr_2.0", "trail", 2.0),
    ("trail_atr_2.5", "trail", 2.5),
    ("trail_atr_3.0", "trail", 3.0),
]


def simulate_fdam_exit(
    df: pd.DataFrame,
    sub_bars: list[list[tuple[float, float, float, float]] | None],
    htf_series: list[tuple[pd.Timestamp, bool, bool]],
    mode_type: str = "native",
    trail_atr_mult: float = 0.0,
    risk_pct: float = 1.0,
    leverage: float = 100.0,
    commission_per_unit: float = 0.35,
    initial_cash: float = 10000.0,
    rnd_step: float = 50.0,
    cd_bars: int = 20,
    k1: float = 1.5,
    k2: float = 2.5,
    k3: float = 1.5,
) -> dict[str, Any]:
    """Strictly causal FDAM simulation with configurable exit logic."""
    algo = FDAMAuctionMapState(rnd_step=rnd_step, cd_bars=cd_bars, k1=k1, k2=k2, k3=k3)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0
    pos_units = 0.0
    rem_units = 0.0
    entry_price = 0.0
    entry_dt: pd.Timestamp | None = None
    sl_price = 0.0
    tp1_price = 0.0
    tp2_price = 0.0
    tp1_hit = False
    peak_price = 0.0
    trough_price = 0.0

    htf_idx = 0
    n_htf = len(htf_series)
    htf_up = False
    htf_dn = False

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    vols = df["volume"].to_numpy()
    dts = df.index

    for i in range(len(df)):
        dt = dts[i]
        while htf_idx < n_htf and htf_series[htf_idx][0] <= dt:
            _, htf_up, htf_dn = htf_series[htf_idx]
            htf_idx += 1

        o = float(opens[i])
        h = float(highs[i])
        l = float(lows[i])
        c = float(closes[i])
        v = float(vols[i])
        sb = sub_bars[i]

        res = algo.update(dt, o, h, l, c, v, sub_bars=sb, htf_long_ok=htf_up, htf_short_ok=htf_dn)

        # 1. Manage open position conservatively (SL checked first)
        if pos_dir == 1:
            if l <= sl_price:
                pnl = (sl_price - entry_price) * rem_units - 2.0 * commission_per_unit * rem_units
                cash += pnl
                trades.append({"pnl": pnl, "reason": "SL"})
                pos_dir = 0
            else:
                if mode_type in ("partial_be", "partial_trail") and (not tp1_hit) and h >= tp1_price:
                    half = rem_units * 0.5
                    pnl_half = (tp1_price - entry_price) * half - 2.0 * commission_per_unit * half
                    cash += pnl_half
                    trades.append({"pnl": pnl_half, "reason": "TP1_PARTIAL"})
                    rem_units -= half
                    tp1_hit = True
                    sl_price = max(sl_price, entry_price)
                elif mode_type == "be_trail" and (not tp1_hit) and h >= tp1_price:
                    tp1_hit = True
                    sl_price = max(sl_price, entry_price)

                if pos_dir == 1:
                    if mode_type in ("native", "partial_be") and h >= tp2_price:
                        pnl = (tp2_price - entry_price) * rem_units - 2.0 * commission_per_unit * rem_units
                        cash += pnl
                        trades.append({"pnl": pnl, "reason": "TP2"})
                        pos_dir = 0
                    elif mode_type in ("trail", "partial_trail", "be_trail"):
                        peak_price = max(peak_price, h)
                        if trail_atr_mult > 0:
                            sl_price = max(sl_price, peak_price - trail_atr_mult * res.atr_robust)
                        # Opposite signal flip exit
                        if res.raw_short:
                            pnl = (c - entry_price) * rem_units - 2.0 * commission_per_unit * rem_units
                            cash += pnl
                            trades.append({"pnl": pnl, "reason": "FLIP"})
                            pos_dir = 0

        elif pos_dir == -1:
            if h >= sl_price:
                pnl = (entry_price - sl_price) * rem_units - 2.0 * commission_per_unit * rem_units
                cash += pnl
                trades.append({"pnl": pnl, "reason": "SL"})
                pos_dir = 0
            else:
                if mode_type in ("partial_be", "partial_trail") and (not tp1_hit) and l <= tp1_price:
                    half = rem_units * 0.5
                    pnl_half = (entry_price - tp1_price) * half - 2.0 * commission_per_unit * half
                    cash += pnl_half
                    trades.append({"pnl": pnl_half, "reason": "TP1_PARTIAL"})
                    rem_units -= half
                    tp1_hit = True
                    sl_price = min(sl_price, entry_price)
                elif mode_type == "be_trail" and (not tp1_hit) and l <= tp1_price:
                    tp1_hit = True
                    sl_price = min(sl_price, entry_price)

                if pos_dir == -1:
                    if mode_type in ("native", "partial_be") and l <= tp2_price:
                        pnl = (entry_price - tp2_price) * rem_units - 2.0 * commission_per_unit * rem_units
                        cash += pnl
                        trades.append({"pnl": pnl, "reason": "TP2"})
                        pos_dir = 0
                    elif mode_type in ("trail", "partial_trail", "be_trail"):
                        trough_price = min(trough_price, l)
                        if trail_atr_mult > 0:
                            sl_price = min(sl_price, trough_price + trail_atr_mult * res.atr_robust)
                        if res.raw_long:
                            pnl = (entry_price - c) * rem_units - 2.0 * commission_per_unit * rem_units
                            cash += pnl
                            trades.append({"pnl": pnl, "reason": "FLIP"})
                            pos_dir = 0

        # 2. New entry at bar close (when flat)
        if pos_dir == 0 and (res.fire_long or res.fire_short) and res.sizing_unit > 0 and cash > 0:
            sl_dist = max(k3 * res.sizing_unit, 0.5)
            risk_usd = cash * (risk_pct / 100.0)
            units = risk_usd / (sl_dist + 2.0 * commission_per_unit)
            max_units = (cash * leverage) / c
            pos_units = min(units, max_units)
            if pos_units > 0:
                rem_units = pos_units
                entry_price = c
                entry_dt = dt
                tp1_hit = False
                peak_price = h
                trough_price = l
                if res.fire_long:
                    pos_dir = 1
                    sl_price = c - k3 * res.sizing_unit
                    tp1_price = c + k1 * res.sizing_unit
                    tp2_price = c + res.eff_k2 * res.sizing_unit
                else:
                    pos_dir = -1
                    sl_price = c + k3 * res.sizing_unit
                    tp1_price = c - k1 * res.sizing_unit
                    tp2_price = c - res.eff_k2 * res.sizing_unit

        if pos_dir == 1:
            mtm = cash + (c - entry_price) * rem_units
        elif pos_dir == -1:
            mtm = cash + (entry_price - c) * rem_units
        else:
            mtm = cash
        equity_curve.append((dt, mtm))

    metrics = compute_metrics(trades, equity_curve, initial_cash=initial_cash)
    return {"metrics": metrics, "trades": trades, "equity_curve": equity_curve}


def main() -> None:
    df_1m = load_1m_data()
    df_1m_2025 = df_1m.loc["2025-01-01":"2025-12-31"]
    df_1m_2026 = df_1m.loc["2026-01-01":"2026-12-31"]

    rows: list[dict[str, Any]] = []
    for label, e_tf, e_min, h_tf, h_min, mtf_mode in SLEEVES:
        df_is, sb_is = resample_with_subbars(df_1m_2025, e_min)
        df_oos, sb_oos = resample_with_subbars(df_1m_2026, e_min)
        df_h_is, _ = resample_with_subbars(df_1m_2025, h_min)
        df_h_oos, _ = resample_with_subbars(df_1m_2026, h_min)

        if mtf_mode == "strict":
            htf_is = build_htf_ema_trend_strict(df_h_is, h_min, 21)
            htf_oos = build_htf_ema_trend_strict(df_h_oos, h_min, 21)
        else:
            htf_is = build_htf_ema_series(df_h_is, h_min, 21)
            htf_oos = build_htf_ema_series(df_h_oos, h_min, 21)

        for exit_name, mode_type, trail_mult in EXIT_MODES:
            res_is = simulate_fdam_exit(
                df_is, sb_is, htf_is, mode_type=mode_type, trail_atr_mult=trail_mult
            )
            res_oos = simulate_fdam_exit(
                df_oos, sb_oos, htf_oos, mode_type=mode_type, trail_atr_mult=trail_mult
            )
            m_is, m_oos = res_is["metrics"], res_oos["metrics"]
            rows.append(
                {
                    "sleeve": label,
                    "exit_mode": exit_name,
                    "is_trades": m_is["trades"],
                    "is_wr": m_is["win_rate"],
                    "is_pf": m_is["pf"],
                    "is_ret": m_is["ret_pct"],
                    "is_dd": m_is["max_dd_pct"],
                    "is_sharpe": m_is["sharpe"],
                    "oos_trades": m_oos["trades"],
                    "oos_wr": m_oos["win_rate"],
                    "oos_pf": m_oos["pf"],
                    "oos_ret": m_oos["ret_pct"],
                    "oos_dd": m_oos["max_dd_pct"],
                    "oos_sharpe": m_oos["sharpe"],
                }
            )

    out_df = pd.DataFrame(rows).sort_values(by=["is_sharpe", "is_pf"], ascending=False)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(REPORT_CSV, index=False)
    print("\n=== FDAM Phase 3 Exit Sweep (Top 20 by 2025 IS Sharpe) ===")
    print(out_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
