"""Search 5-sleeve combinations from 3-year-consistent FDAM setups (2024-2026).

Optimizes for:
  1. Distinct (entry_tf, htf, mtf_mode) sleeves (true diversification)
  2. Positive return in every year (2024, 2025, 2026)
  3. Fewest negative months (out of 36) + highest Sharpe & lowest MaxDD
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from runners.run_fdam_2024_oos import load_2024_1m_data
from runners.run_fdam_full_matrix import _period_returns
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    compute_metrics,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_phase3_exit_sweep import EXIT_MODES, simulate_fdam_exit
from runners.run_fdam_portfolio import combine_sleeves

CONSISTENT_CSV = Path("reports/fdam_3year_consistent.csv")
OUT_CSV = Path("reports/fdam_3year_combo5_top.csv")


def main() -> None:
    cons_df = pd.read_csv(CONSISTENT_CSV)

    # Pick best exit per distinct (entry_tf, htf, mtf_mode) by Sharpe, plus top low-neg-month variants
    best_per_entry = (
        cons_df.sort_values(by=["sharpe", "min_year_pct"], ascending=False)
        .drop_duplicates(subset=["entry_tf", "htf", "mtf_mode"], keep="first")
        .head(14)
    )
    low_neg = (
        cons_df.sort_values(by=["neg_months_36", "sharpe"], ascending=[True, False])
        .drop_duplicates(subset=["entry_tf", "htf", "mtf_mode"], keep="first")
        .head(6)
    )
    cand_df = (
        pd.concat([best_per_entry, low_neg])
        .drop_duplicates(subset=["entry_tf", "htf", "mtf_mode", "exit_mode"])
        .reset_index(drop=True)
    )

    print(f"Selected {len(cand_df)} diverse 3-year-consistent candidate sleeves for 5-sleeve search:")
    print(cand_df[["entry_tf", "htf", "mtf_mode", "exit_mode", "sharpe", "total_ret_pct", "neg_months_36"]].to_string(index=False))

    # Load 2024-2026 1m data
    df_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]
    df_2526 = load_1m_data().loc["2025-01-01":"2026-12-31"]
    df_1m_full = pd.concat([df_2024, df_2526])
    df_1m_full = df_1m_full[~df_1m_full.index.duplicated(keep="last")].sort_index()

    tf_min_map = {"15m": 15, "30m": 30, "1H": 60, "2H": 120, "4H": 240, "1D": 1440}
    exit_map = {name: (mtype, tmult) for name, mtype, tmult in EXIT_MODES}
    entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]] = {}
    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}

    sleeve_results: list[dict[str, Any]] = []
    hourly_pnls: list[pd.Series] = []
    labels: list[str] = []
    entry_keys: list[tuple[str, str, str]] = []

    for _, row in cand_df.iterrows():
        e_tf, h_tf, mode, ex = str(row.entry_tf), str(row.htf), str(row.mtf_mode), str(row.exit_mode)
        e_min = tf_min_map[e_tf]
        if e_min not in entry_cache:
            entry_cache[e_min] = resample_with_subbars(df_1m_full, e_min)
        df_e, sb_e = entry_cache[e_min]

        if mode == "no_htf":
            htf_series = [(df_e.index[0], True, True)]
        else:
            if (mode, h_tf) not in htf_cache:
                h_min = tf_min_map[h_tf]
                df_h, _ = resample_with_subbars(df_1m_full, h_min)
                htf_cache[(mode, h_tf)] = (
                    build_htf_ema_trend_strict(df_h, h_min, 21)
                    if mode == "strict"
                    else build_htf_ema_series(df_h, h_min, 21)
                )
            htf_series = htf_cache[(mode, h_tf)]

        mtype, tmult = exit_map[ex]
        res = simulate_fdam_exit(df_e, sb_e, htf_series, mode_type=mtype, trail_atr_mult=tmult, risk_pct=1.0)
        sleeve_results.append(res)
        s = pd.Series(
            [v - 10000.0 for _, v in res["equity_curve"]],
            index=pd.DatetimeIndex([t for t, _ in res["equity_curve"]]),
        ).resample("1h").last().ffill().fillna(0.0)
        hourly_pnls.append(s)
        labels.append(f"{e_tf}+{h_tf}({mode})[{ex}]")
        entry_keys.append((e_tf, h_tf, mode))

    # Align all hourly PnL series to common index
    pnl_mat_df = pd.concat(hourly_pnls, axis=1).ffill().fillna(0.0)
    idx_dt = pnl_mat_df.index
    pnl_mat = pnl_mat_df.to_numpy()  # shape (T, N)

    # Precompute month-end and year-end indices on hourly grid
    s_dummy = pd.Series(np.arange(len(idx_dt)), index=idx_dt)
    me_idx = s_dummy.resample("ME").last().dropna().astype(int).to_numpy()
    ye_idx = s_dummy.resample("YE").last().dropna().astype(int).to_numpy()
    # Daily-end indices for fast Sharpe
    de_idx = s_dummy.resample("1D").last().dropna().astype(int).to_numpy()

    combo_records: list[dict[str, Any]] = []
    n_cand = len(cand_df)
    for idxs in combinations(range(n_cand), 5):
        # Require 5 distinct entry setups
        if len({entry_keys[i] for i in idxs}) < 5:
            continue
        eq = 10000.0 + pnl_mat[:, idxs].sum(axis=1)
        peaks = np.maximum.accumulate(eq)
        max_dd = float(np.max((peaks - eq) / peaks * 100.0))
        tot_ret = (float(eq[-1]) - 10000.0) / 10000.0 * 100.0

        # Yearly returns
        y_vals = eq[ye_idx]
        y24 = (float(y_vals[0]) - 10000.0) / 10000.0 * 100.0
        y25 = (float(y_vals[1]) - float(y_vals[0])) / float(y_vals[0]) * 100.0
        y26 = (float(y_vals[2]) - float(y_vals[1])) / float(y_vals[1]) * 100.0
        if not (y24 > 0 and y25 > 0 and y26 > 0):
            continue

        # Monthly returns
        m_vals = eq[me_idx]
        m_prev = np.concatenate(([10000.0], m_vals[:-1]))
        m_rets = (m_vals - m_prev) / m_prev * 100.0
        neg_m = int(np.sum(m_rets < 0))
        worst_m = float(np.min(m_rets))

        # Daily Sharpe
        d_vals = eq[de_idx]
        d_rets = np.diff(d_vals) / d_vals[:-1]
        sharpe = float(np.mean(d_rets) / np.std(d_rets) * np.sqrt(252.0)) if np.std(d_rets) > 0 else 0.0

        combo_records.append(
            {
                "idxs": idxs,
                "neg_months": neg_m,
                "worst_month_pct": round(worst_m, 2),
                "sharpe": round(sharpe, 2),
                "max_dd_pct": round(max_dd, 2),
                "total_ret_pct": round(tot_ret, 2),
                "y2024_pct": round(y24, 2),
                "y2025_pct": round(y25, 2),
                "y2026_pct": round(y26, 2),
            }
        )

    rec_df = pd.DataFrame(combo_records).sort_values(
        by=["neg_months", "sharpe", "total_ret_pct"], ascending=[True, False, False]
    )

    # Full exact evaluation for top 10
    top_rows: list[dict[str, Any]] = []
    for rank, (_, r) in enumerate(rec_df.head(10).iterrows(), start=1):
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
            print("\n=== #1 BEST 5-SLEEVE COMBO (Fewest Neg Months + Highest Sharpe) ===")
            print("Sleeves:", " | ".join(labels[i] for i in idxs))
            print(f"Quarterly: {comb['q_rets']}")
            print(f"Monthly:   {comb['m_rets']}")

    out_df = pd.DataFrame(top_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print("\n=== Top 10 Five-Sleeve Combos (2024-2026, 1% Risk Per Sleeve) ===")
    print(out_df.drop(columns=["sleeves"]).to_string(index=False))


if __name__ == "__main__":
    main()
