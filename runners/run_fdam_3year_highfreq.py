"""High-Frequency 3-Year FDAM Sweep & 5-Sleeve Combo Finder (2024-2026).

Explores shorter cooldowns (cd_bars=5, 10) and relaxed entry gates
(thresh=52, 56; min_ladder=1, 2) on 15m, 30m, and 1H to achieve higher
weekly trade frequency while maintaining positive returns in 2024, 2025, and 2026.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos.fdam_auction_map import FDAMAuctionMapState
from runners.run_fdam_2024_oos import load_2024_1m_data
from runners.run_fdam_full_matrix import _period_returns
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    compute_metrics,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_portfolio import combine_sleeves

OUT_ALL = Path("reports/fdam_3year_highfreq_all.csv")
OUT_CONS = Path("reports/fdam_3year_highfreq_consistent.csv")
OUT_COMBO5 = Path("reports/fdam_3year_highfreq_combo5.csv")

# Shared worker state (populated via initializer)
_G_ENTRY: dict[str, tuple[pd.DataFrame, list[Any]]] = {}
_G_HTF: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}


def _init_worker(
    entry_cache: dict[str, tuple[pd.DataFrame, list[Any]]],
    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]],
) -> None:
    global _G_ENTRY, _G_HTF
    _G_ENTRY = entry_cache
    _G_HTF = htf_cache


def _sim_custom(
    df: pd.DataFrame,
    sub_bars: list[Any],
    htf_series: list[tuple[pd.Timestamp, bool, bool]],
    mode_type: str,
    trail_atr_mult: float,
    cd_bars: int,
    thresh: float,
    min_ladder: int,
    risk_pct: float = 1.0,
    leverage: float = 100.0,
    commission_per_unit: float = 0.35,
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    algo = FDAMAuctionMapState(
        rnd_step=50.0,
        cd_bars=cd_bars,
        thresh=thresh,
        min_ladder=min_ladder,
    )
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0
    rem_units = 0.0
    entry_price = 0.0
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

        if pos_dir == 1:
            if l <= sl_price:
                pnl = (sl_price - entry_price) * rem_units - 2.0 * commission_per_unit * rem_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
            else:
                if mode_type == "partial_trail" and (not tp1_hit) and h >= tp1_price:
                    half = rem_units * 0.5
                    pnl_h = (tp1_price - entry_price) * half - 2.0 * commission_per_unit * half
                    cash += pnl_h
                    trades.append({"pnl": pnl_h})
                    rem_units -= half
                    tp1_hit = True
                    sl_price = max(sl_price, entry_price)
                if pos_dir == 1:
                    peak_price = max(peak_price, h)
                    if trail_atr_mult > 0:
                        sl_price = max(sl_price, peak_price - trail_atr_mult * res.atr_robust)
                    if res.raw_short:
                        pnl = (c - entry_price) * rem_units - 2.0 * commission_per_unit * rem_units
                        cash += pnl
                        trades.append({"pnl": pnl})
                        pos_dir = 0
        elif pos_dir == -1:
            if h >= sl_price:
                pnl = (entry_price - sl_price) * rem_units - 2.0 * commission_per_unit * rem_units
                cash += pnl
                trades.append({"pnl": pnl})
                pos_dir = 0
            else:
                if mode_type == "partial_trail" and (not tp1_hit) and l <= tp1_price:
                    half = rem_units * 0.5
                    pnl_h = (entry_price - tp1_price) * half - 2.0 * commission_per_unit * half
                    cash += pnl_h
                    trades.append({"pnl": pnl_h})
                    rem_units -= half
                    tp1_hit = True
                    sl_price = min(sl_price, entry_price)
                if pos_dir == -1:
                    trough_price = min(trough_price, l)
                    if trail_atr_mult > 0:
                        sl_price = min(sl_price, trough_price + trail_atr_mult * res.atr_robust)
                    if res.raw_long:
                        pnl = (entry_price - c) * rem_units - 2.0 * commission_per_unit * rem_units
                        cash += pnl
                        trades.append({"pnl": pnl})
                        pos_dir = 0

        if pos_dir == 0 and (res.fire_long or res.fire_short) and res.sizing_unit > 0 and cash > 0:
            sl_dist = max(1.5 * res.sizing_unit, 0.5)
            risk_usd = cash * (risk_pct / 100.0)
            units = risk_usd / (sl_dist + 2.0 * commission_per_unit)
            max_units = (cash * leverage) / c
            pos_units = min(units, max_units)
            if pos_units > 0:
                rem_units = pos_units
                entry_price = c
                tp1_hit = False
                peak_price = h
                trough_price = l
                if res.fire_long:
                    pos_dir = 1
                    sl_price = c - 1.5 * res.sizing_unit
                    tp1_price = c + 1.5 * res.sizing_unit
                    tp2_price = c + res.eff_k2 * res.sizing_unit
                else:
                    pos_dir = -1
                    sl_price = c + 1.5 * res.sizing_unit
                    tp1_price = c - 1.5 * res.sizing_unit
                    tp2_price = c - res.eff_k2 * res.sizing_unit

        if pos_dir == 1:
            mtm = cash + (c - entry_price) * rem_units
        elif pos_dir == -1:
            mtm = cash + (entry_price - c) * rem_units
        else:
            mtm = cash
        equity_curve.append((dt, mtm))

    metrics = compute_metrics(trades, equity_curve, initial_cash=initial_cash)
    y_rets = _period_returns(equity_curve, "YE")
    m_rets = _period_returns(equity_curve, "ME")
    return {"metrics": metrics, "y_rets": y_rets, "m_rets": m_rets, "trades": trades, "equity_curve": equity_curve}


def _run_task(task: tuple[str, str, str, str, str, float, int, float, int]) -> dict[str, Any]:
    e_tf, h_tf, mode, ex_name, mtype, tmult, cd, th, ml = task
    df_e, sb_e = _G_ENTRY[e_tf]
    htf_s = _G_HTF[(mode, h_tf)]
    out = _sim_custom(df_e, sb_e, htf_s, mtype, tmult, cd, th, ml)
    m = out["metrics"]
    y = out["y_rets"]
    y24 = y.get("2024", 0.0)
    y25 = y.get("2025", 0.0)
    y26 = y.get("2026", 0.0)
    neg_m = sum(1 for v in out["m_rets"].values() if v < 0)
    return {
        "entry_tf": e_tf,
        "htf": h_tf,
        "mtf_mode": mode,
        "exit_mode": ex_name,
        "cd_bars": cd,
        "thresh": th,
        "min_ladder": ml,
        "trades": m["trades"],
        "win_rate": m["win_rate"],
        "pf": m["pf"],
        "total_ret_pct": m["ret_pct"],
        "max_dd_pct": m["max_dd_pct"],
        "sharpe": m["sharpe"],
        "y2024_pct": y24,
        "y2025_pct": y25,
        "y2026_pct": y26,
        "min_year_pct": round(min(y24, y25, y26), 2),
        "all_years_pos": (y24 > 0 and y25 > 0 and y26 > 0),
        "neg_months_36": neg_m,
    }


def main() -> None:
    df_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]
    df_2526 = load_1m_data().loc["2025-01-01":"2026-12-31"]
    df_1m_full = pd.concat([df_2024, df_2526])
    df_1m_full = df_1m_full[~df_1m_full.index.duplicated(keep="last")].sort_index()

    entry_tfs = [("15m", 15), ("30m", 30), ("1H", 60)]
    htf_tfs = [("1H", 60), ("2H", 120), ("4H", 240), ("1D", 1440)]
    tf_mins = {**dict(entry_tfs), **dict(htf_tfs)}

    entry_cache = {name: resample_with_subbars(df_1m_full, mins) for name, mins in entry_tfs}
    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}
    for h_name, h_min in htf_tfs:
        df_h, _ = resample_with_subbars(df_1m_full, h_min)
        htf_cache[("slope", h_name)] = build_htf_ema_series(df_h, h_min, 21)
        htf_cache[("strict", h_name)] = build_htf_ema_trend_strict(df_h, h_min, 21)

    exits = [
        ("trail_atr_2.5", "trail", 2.5),
        ("partial_tp1_trail_2.0", "partial_trail", 2.0),
    ]
    tasks: list[tuple[str, str, str, str, str, float, int, float, int]] = []
    for e_name, e_min in entry_tfs:
        for h_name, h_min in htf_tfs:
            if h_min <= e_min:
                continue
            for mode in ("slope", "strict"):
                for ex_name, mtype, tmult in exits:
                    for cd in (5, 10):
                        for th in (52.0, 56.0):
                            for ml in (1, 2):
                                tasks.append((e_name, h_name, mode, ex_name, mtype, tmult, cd, th, ml))

    print(f"Running {len(tasks)} high-frequency 3-year simulations across {min(8, os.cpu_count() or 4)} workers...")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=min(8, os.cpu_count() or 4),
        initializer=_init_worker,
        initargs=(entry_cache, htf_cache),
    ) as pool:
        futs = [pool.submit(_run_task, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    all_df = pd.DataFrame(rows).sort_values(
        by=["all_years_pos", "sharpe", "min_year_pct"], ascending=[False, False, False]
    )
    cons_df = all_df[all_df["all_years_pos"]].copy()
    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(OUT_ALL, index=False)
    cons_df.to_csv(OUT_CONS, index=False)

    print(f"\nFound {len(cons_df)} / {len(all_df)} high-frequency setups positive in ALL 3 years (2024, 2025, 2026).")
    print("\n=== Top 15 High-Frequency 3-Year Consistent Sleeves (trades >= 250) ===")
    hf_cons = cons_df[cons_df["trades"] >= 250].sort_values(by=["sharpe", "neg_months_36"], ascending=[False, True])
    print(hf_cons.head(15).to_string(index=False))

    # Build 5-sleeve combo from top diverse high-frequency 3-year-consistent sleeves
    cand_df = (
        hf_cons.sort_values(by=["sharpe", "neg_months_36"], ascending=[False, True])
        .drop_duplicates(subset=["entry_tf", "htf", "mtf_mode"], keep="first")
        .head(14)
        .reset_index(drop=True)
    )
    if len(cand_df) < 5:
        print("Fewer than 5 distinct high-freq consistent sleeves found.")
        return

    exit_map = {ex_name: (mtype, tmult) for ex_name, mtype, tmult in exits}
    sleeve_results: list[dict[str, Any]] = []
    hourly_pnls: list[pd.Series] = []
    labels: list[str] = []
    entry_keys: list[tuple[str, str, str]] = []

    for _, r in cand_df.iterrows():
        e_tf, h_tf, mode, ex_name = str(r.entry_tf), str(r.htf), str(r.mtf_mode), str(r.exit_mode)
        cd, th, ml = int(r.cd_bars), float(r.thresh), int(r.min_ladder)
        mtype, tmult = exit_map[ex_name]
        df_e, sb_e = entry_cache[e_tf]
        res = _sim_custom(df_e, sb_e, htf_cache[(mode, h_tf)], mtype, tmult, cd, th, ml)
        sleeve_results.append(res)
        s = pd.Series(
            [v - 10000.0 for _, v in res["equity_curve"]],
            index=pd.DatetimeIndex([t for t, _ in res["equity_curve"]]),
        ).resample("1h").last().ffill().fillna(0.0)
        hourly_pnls.append(s)
        labels.append(f"{e_tf}+{h_tf}({mode})[{ex_name},cd={cd},th={int(th)},lad={ml}]")
        entry_keys.append((e_tf, h_tf, mode))

    pnl_mat_df = pd.concat(hourly_pnls, axis=1).ffill().fillna(0.0)
    idx_dt = pnl_mat_df.index
    pnl_mat = pnl_mat_df.to_numpy()
    s_dummy = pd.Series(np.arange(len(idx_dt)), index=idx_dt)
    me_idx = s_dummy.resample("ME").last().dropna().astype(int).to_numpy()
    ye_idx = s_dummy.resample("YE").last().dropna().astype(int).to_numpy()
    de_idx = s_dummy.resample("1D").last().dropna().astype(int).to_numpy()

    combo_records: list[dict[str, Any]] = []
    for idxs in combinations(range(len(cand_df)), 5):
        if len({entry_keys[i] for i in idxs}) < 5:
            continue
        eq = 10000.0 + pnl_mat[:, idxs].sum(axis=1)
        peaks = np.maximum.accumulate(eq)
        max_dd = float(np.max((peaks - eq) / peaks * 100.0))
        y_vals = eq[ye_idx]
        y24 = (float(y_vals[0]) - 10000.0) / 10000.0 * 100.0
        y25 = (float(y_vals[1]) - float(y_vals[0])) / float(y_vals[0]) * 100.0
        y26 = (float(y_vals[2]) - float(y_vals[1])) / float(y_vals[1]) * 100.0
        if not (y24 > 0 and y25 > 0 and y26 > 0):
            continue
        m_vals = eq[me_idx]
        m_prev = np.concatenate(([10000.0], m_vals[:-1]))
        m_rets = (m_vals - m_prev) / m_prev * 100.0
        neg_m = int(np.sum(m_rets < 0))
        d_vals = eq[de_idx]
        d_rets = np.diff(d_vals) / d_vals[:-1]
        sharpe = float(np.mean(d_rets) / np.std(d_rets) * np.sqrt(252.0)) if np.std(d_rets) > 0 else 0.0
        combo_records.append({"idxs": idxs, "neg_months": neg_m, "sharpe": sharpe, "max_dd": max_dd})

    rec_df = pd.DataFrame(combo_records).sort_values(by=["neg_months", "sharpe"], ascending=[True, False])
    top_rows: list[dict[str, Any]] = []
    for rank, (_, r) in enumerate(rec_df.head(5).iterrows(), start=1):
        idxs = r["idxs"]
        comb = combine_sleeves([sleeve_results[i] for i in idxs])
        m = comb["metrics"]
        m_vals = list(comb["m_rets"].values())
        top_rows.append(
            {
                "rank": rank,
                "sleeves": " | ".join(labels[i] for i in idxs),
                "trades": m["trades"],
                "win_rate": m["win_rate"],
                "pf": m["pf"],
                "total_ret_pct": m["ret_pct"],
                "y2024_pct": comb["y_rets"].get("2024", 0.0),
                "y2025_pct": comb["y_rets"].get("2025", 0.0),
                "y2026_pct": comb["y_rets"].get("2026", 0.0),
                "max_dd_pct": m["max_dd_pct"],
                "sharpe": m["sharpe"],
                "neg_months_36": sum(1 for v in m_vals if v < 0),
                "pos_months_36": sum(1 for v in m_vals if v > 0),
                "worst_month_pct": min(m_vals),
            }
        )
        if rank == 1:
            print("\n=== #1 HIGH-FREQ 5-SLEEVE COMBO ===")
            print("Sleeves:", " | ".join(labels[i] for i in idxs))

    c_df = pd.DataFrame(top_rows)
    c_df.to_csv(OUT_COMBO5, index=False)
    print("\n=== Top 5 High-Frequency 5-Sleeve Combos (2024-2026, 1% Risk Per Sleeve) ===")
    print(c_df.drop(columns=["sleeves"]).to_string(index=False))


if __name__ == "__main__":
    main()
