"""Phase 1: Pure FDAM (Footprint Delta Auction Map) multi-timeframe sweep on XAUUSD."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos.fdam_auction_map import FDAMAuctionMapState
from backtest.data import stream_ticks_to_ohlc

DATA_DIR = Path("data/xauusd")
CACHE_1M = Path("data/cache/xauusd_2025_2026_1m.csv")
REPORT_CSV = Path("reports/fdam_phase1_sweep.csv")

TIMEFRAMES: list[tuple[str, int]] = [
    ("1m", 1),
    ("5m", 5),
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]


def load_1m_data() -> pd.DataFrame:
    """Load or build cached 1m OHLCV bars from 2025-2026 XAUUSD raw tick CSVs."""
    if CACHE_1M.exists():
        df = pd.read_csv(CACHE_1M, parse_dates=["datetime"])
        df.set_index("datetime", inplace=True)
        return df.sort_index()

    CACHE_1M.parent.mkdir(parents=True, exist_ok=True)
    csvs = sorted(DATA_DIR.glob("xauusd-tick-2025-*.csv")) + sorted(
        DATA_DIR.glob("xauusd-tick-2026-*.csv")
    )
    frames: list[pd.DataFrame] = []
    for p in csvs:
        print(f"Streaming 1m bars from {p.name}...")
        df = stream_ticks_to_ohlc(p, timeframe_minutes=1)
        if not df.empty:
            frames.append(df)
    combined = pd.concat(frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.to_csv(CACHE_1M)
    return combined


def resample_with_subbars(
    df_1m: pd.DataFrame, tf_minutes: int
) -> tuple[pd.DataFrame, list[list[tuple[float, float, float, float]] | None]]:
    """Resample 1m OHLCV to target timeframe and attach 1m sub-bars for Tier 2."""
    if tf_minutes == 1:
        return df_1m, [None] * len(df_1m)

    rule = f"{tf_minutes}min"
    # Group 1m bars by floored bucket
    buckets = df_1m.index.floor(rule)
    ohlc = (
        df_1m.groupby(buckets)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .dropna()
    )

    hi_arr = df_1m["high"].to_numpy()
    lo_arr = df_1m["low"].to_numpy()
    cl_arr = df_1m["close"].to_numpy()
    vo_arr = df_1m["volume"].to_numpy()

    sub_bars: list[list[tuple[float, float, float, float]] | None] = []
    # Build index slices per bucket
    bucket_codes, uniques = pd.factorize(buckets, sort=False)
    # Map unique bucket timestamp -> list of tuples
    grouped: dict[pd.Timestamp, list[tuple[float, float, float, float]]] = {}
    for i, b_dt in enumerate(buckets):
        lst = grouped.get(b_dt)
        tup = (float(hi_arr[i]), float(lo_arr[i]), float(cl_arr[i]), float(vo_arr[i]))
        if lst is None:
            grouped[b_dt] = [tup]
        else:
            lst.append(tup)

    for dt in ohlc.index:
        sub_bars.append(grouped.get(dt))

    return ohlc, sub_bars


def build_htf_ema_series(
    df_htf: pd.DataFrame, htf_minutes: int, ema_len: int = 21
) -> list[tuple[pd.Timestamp, bool, bool]]:
    """Strictly causal closed-bar HTF EMA(21) rising/falling series (Pine f_htfEmaRising)."""
    alpha = 2.0 / (ema_len + 1.0)
    ema: float | None = None
    prev_ema: float | None = None
    prev2_ema: float | None = None
    offset = pd.Timedelta(minutes=htf_minutes)
    out: list[tuple[pd.Timestamp, bool, bool]] = []

    for dt, row in df_htf.iterrows():
        c = float(row["close"])
        prev2_ema = prev_ema
        prev_ema = ema
        ema = c if ema is None else alpha * c + (1.0 - alpha) * ema
        up = (prev_ema is not None and prev2_ema is not None and prev_ema > prev2_ema)
        dn = (prev_ema is not None and prev2_ema is not None and prev_ema < prev2_ema)
        out.append((dt + offset, up, dn))
    return out


def compute_metrics(
    trades: list[dict[str, Any]],
    equity_curve: list[tuple[pd.Timestamp, float]],
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    if not equity_curve:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "pf": 0.0,
            "ret_pct": 0.0,
            "max_dd_pct": 0.0,
            "sharpe": 0.0,
            "expectancy": 0.0,
        }

    final_eq = equity_curve[-1][1]
    ret_pct = (final_eq - initial_cash) / initial_cash * 100.0

    pnls = [t["pnl"] for t in trades]
    n_trades = len(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = len(wins) / n_trades * 100.0 if n_trades > 0 else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = gross_win / gross_loss if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)
    expectancy = sum(pnls) / n_trades if n_trades > 0 else 0.0

    eq_vals = np.array([e for _, e in equity_curve], dtype=float)
    peaks = np.maximum.accumulate(eq_vals)
    dds = (peaks - eq_vals) / peaks * 100.0
    max_dd = float(np.max(dds)) if len(dds) > 0 else 0.0

    # Daily Sharpe
    eq_s = pd.Series(eq_vals, index=pd.DatetimeIndex([t for t, _ in equity_curve]))
    daily_eq = eq_s.resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) > 2 and daily_ret.std() > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std() * math.sqrt(252.0))
    else:
        sharpe = 0.0

    return {
        "trades": n_trades,
        "win_rate": round(win_rate, 2),
        "pf": round(pf, 2),
        "ret_pct": round(ret_pct, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "expectancy": round(expectancy, 2),
    }


def simulate_fdam(
    df: pd.DataFrame,
    sub_bars: list[list[tuple[float, float, float, float]] | None],
    htf_series: list[tuple[pd.Timestamp, bool, bool]] | None = None,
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
    """Run strictly causal FDAM simulation with native Invalidation SL + Extension TP2."""
    algo = FDAMAuctionMapState(rnd_step=rnd_step, cd_bars=cd_bars, k1=k1, k2=k2, k3=k3)
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0
    pos_units = 0.0
    entry_price = 0.0
    entry_dt: pd.Timestamp | None = None
    sl_price = 0.0
    tp_price = 0.0

    htf_idx = 0
    n_htf = len(htf_series) if htf_series is not None else 0
    htf_up = htf_series is None
    htf_dn = htf_series is None

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    vols = df["volume"].to_numpy()
    dts = df.index

    for i in range(len(df)):
        dt = dts[i]
        if htf_series is not None:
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

        # 1. Check exits conservatively (SL before TP)
        if pos_dir == 1:
            if l <= sl_price:
                pnl = (sl_price - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"dir": "LONG", "entry_dt": entry_dt, "exit_dt": dt, "pnl": pnl, "reason": "SL"})
                pos_dir = 0
            elif h >= tp_price:
                pnl = (tp_price - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"dir": "LONG", "entry_dt": entry_dt, "exit_dt": dt, "pnl": pnl, "reason": "TP2"})
                pos_dir = 0
        elif pos_dir == -1:
            if h >= sl_price:
                pnl = (entry_price - sl_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"dir": "SHORT", "entry_dt": entry_dt, "exit_dt": dt, "pnl": pnl, "reason": "SL"})
                pos_dir = 0
            elif l <= tp_price:
                pnl = (entry_price - tp_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append({"dir": "SHORT", "entry_dt": entry_dt, "exit_dt": dt, "pnl": pnl, "reason": "TP2"})
                pos_dir = 0

        # 2. Check new entry at bar close (when flat)
        if pos_dir == 0 and (res.fire_long or res.fire_short) and res.sizing_unit > 0 and cash > 0:
            sl_dist = max(k3 * res.sizing_unit, 0.5)
            risk_usd = cash * (risk_pct / 100.0)
            units = risk_usd / (sl_dist + 2.0 * commission_per_unit)
            max_units = (cash * leverage) / c
            pos_units = min(units, max_units)
            if pos_units > 0:
                entry_price = c
                entry_dt = dt
                if res.fire_long:
                    pos_dir = 1
                    sl_price = c - k3 * res.sizing_unit
                    tp_price = c + res.eff_k2 * res.sizing_unit
                else:
                    pos_dir = -1
                    sl_price = c + k3 * res.sizing_unit
                    tp_price = c - res.eff_k2 * res.sizing_unit

        # Mark-to-market equity
        if pos_dir == 1:
            mtm = cash + (c - entry_price) * pos_units
        elif pos_dir == -1:
            mtm = cash + (entry_price - c) * pos_units
        else:
            mtm = cash
        equity_curve.append((dt, mtm))

    metrics = compute_metrics(trades, equity_curve, initial_cash=initial_cash)
    return {"metrics": metrics, "trades": trades, "equity_curve": equity_curve}


def main() -> None:
    df_1m = load_1m_data()
    df_1m_2025 = df_1m.loc["2025-01-01":"2025-12-31"]
    df_1m_2026 = df_1m.loc["2026-01-01":"2026-12-31"]

    df_60_2025, _ = resample_with_subbars(df_1m_2025, 60)
    df_60_2026, _ = resample_with_subbars(df_1m_2026, 60)
    htf_60_2025 = build_htf_ema_series(df_60_2025, 60, ema_len=21)
    htf_60_2026 = build_htf_ema_series(df_60_2026, 60, ema_len=21)

    rows: list[dict[str, Any]] = []
    for tf_name, tf_min in TIMEFRAMES:
        df_is, sb_is = resample_with_subbars(df_1m_2025, tf_min)
        df_oos, sb_oos = resample_with_subbars(df_1m_2026, tf_min)

        # Pure FDAM (no HTF filter)
        res_is = simulate_fdam(df_is, sb_is, htf_series=None)
        res_oos = simulate_fdam(df_oos, sb_oos, htf_series=None)
        m_is, m_oos = res_is["metrics"], res_oos["metrics"]
        rows.append(
            {
                "tf": tf_name,
                "mode": "pure_no_htf",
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

        # Pine default (HTF=1H EMA21) for tf < 60m
        if tf_min < 60:
            res_is_h = simulate_fdam(df_is, sb_is, htf_series=htf_60_2025)
            res_oos_h = simulate_fdam(df_oos, sb_oos, htf_series=htf_60_2026)
            mh_is, mh_oos = res_is_h["metrics"], res_oos_h["metrics"]
            rows.append(
                {
                    "tf": tf_name,
                    "mode": "pine_htf_1H",
                    "is_trades": mh_is["trades"],
                    "is_wr": mh_is["win_rate"],
                    "is_pf": mh_is["pf"],
                    "is_ret": mh_is["ret_pct"],
                    "is_dd": mh_is["max_dd_pct"],
                    "is_sharpe": mh_is["sharpe"],
                    "oos_trades": mh_oos["trades"],
                    "oos_wr": mh_oos["win_rate"],
                    "oos_pf": mh_oos["pf"],
                    "oos_ret": mh_oos["ret_pct"],
                    "oos_dd": mh_oos["max_dd_pct"],
                    "oos_sharpe": mh_oos["sharpe"],
                }
            )

    out_df = pd.DataFrame(rows)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(REPORT_CSV, index=False)
    print("\n=== FDAM Phase 1 Multi-Timeframe Sweep (XAUUSD 2025 IS / 2026 OOS) ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
