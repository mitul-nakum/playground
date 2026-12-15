"""3-Year Consistency Check (2024-2026) across GK XAUUSD Sniper combinations.

Identifies non-overfit (Entry TF, HTF, Exit Mode) sleeves that are profitable
in every single calendar year (2024, 2025, and 2026) at 1% risk of balance,
and searches for the best diversified 4-5 sleeve GK portfolio.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from runners.run_fdam_2024_oos import load_2024_1m_data
from runners.run_fdam_full_matrix import _period_returns
from runners.run_fdam_phase1_sweep import load_1m_data, resample_with_subbars
from runners.run_gk_phase2_mtf_matrix import build_htf_trend_series
from runners.run_gk_phase3_exit_sweep import simulate_gk_exit

ALL_CSV = Path("reports/gk_3year_all.csv")
CONSISTENT_CSV = Path("reports/gk_3year_consistent.csv")
COMBO_CSV = Path("reports/gk_3year_combo_top.csv")

ENTRY_TFS: list[tuple[str, int]] = [
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]

HTF_TFS: list[tuple[str, int]] = [
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
    ("1D", 1440),
]

EXIT_MODES: list[tuple[str, float, float, bool]] = [
    # (name, fixed_tp, trail_atr_mult, be_at_11)
    ("trail_atr_1.5", 0.0, 1.5, False),
    ("trail_atr_2.0", 0.0, 2.0, False),
    ("trail_atr_2.5", 0.0, 2.5, False),
    ("trail_atr_3.0", 0.0, 3.0, False),
    ("be11_trail_2.0", 0.0, 2.0, True),
    ("be11_trail_2.5", 0.0, 2.5, True),
]


def main() -> None:
    print("Loading 1m XAUUSD data (2024-2026)...")
    df_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]
    df_2526 = load_1m_data().loc["2025-01-01":"2026-12-31"]
    df_1m_full = pd.concat([df_2024, df_2526])
    df_1m_full = df_1m_full[~df_1m_full.index.duplicated(keep="last")].sort_index()

    ohlc_cache: dict[str, pd.DataFrame] = {}
    for name, mins in [("15m", 15), ("30m", 30), ("1H", 60), ("2H", 120), ("4H", 240), ("1D", 1440)]:
        ohlc_cache[name], _ = resample_with_subbars(df_1m_full, mins)

    htf_cache: dict[str, list[tuple[pd.Timestamp, bool, bool]]] = {}
    for h_name, h_min in HTF_TFS:
        htf_cache[h_name] = build_htf_trend_series(ohlc_cache[h_name], h_min)

    entry_combos: list[tuple[str, str, list[tuple[pd.Timestamp, bool, bool]] | None]] = []
    for e_name, e_min in ENTRY_TFS:
        entry_combos.append((e_name, "none", None))
        for h_name, h_min in HTF_TFS:
            if h_min <= e_min:
                continue
            entry_combos.append((e_name, h_name, htf_cache[h_name]))

    total_runs = len(entry_combos) * len(EXIT_MODES)
    print(f"Scanning {total_runs} GK combinations across 2024-2026...")

    rows: list[dict[str, Any]] = []
    hourly_pnls: dict[tuple[str, str, str], pd.Series] = {}

    for e_name, h_name, htf_series in entry_combos:
        df_e = ohlc_cache[e_name]
        for exit_name, ftp, tmult, be11 in EXIT_MODES:
            m = simulate_gk_exit(
                df_e,
                htf_series,
                fixed_tp=ftp,
                trail_atr_mult=tmult,
                be_at_11=be11,
                risk_pct=1.0,
            )
            eq = m["equity_curve"]
            y_rets = _period_returns(eq, "YE")
            m_rets = _period_returns(eq, "ME")
            y24 = y_rets.get("2024", 0.0)
            y25 = y_rets.get("2025", 0.0)
            y26 = y_rets.get("2026", 0.0)
            neg_m = sum(1 for v in m_rets.values() if v < 0)

            row = {
                "entry_tf": e_name,
                "htf": h_name,
                "exit_mode": exit_name,
                "trades": m["trades"],
                "win_rate": round(m["win_rate"], 2),
                "pf": round(m["pf"], 2),
                "total_ret_pct": round(m["return_pct"], 2),
                "max_dd_pct": round(m["max_dd"], 2),
                "sharpe": round(m["sharpe"], 2),
                "y2024_pct": y24,
                "y2025_pct": y25,
                "y2026_pct": y26,
                "min_year_pct": round(min(y24, y25, y26), 2),
                "all_years_pos": (y24 > 0 and y25 > 0 and y26 > 0),
                "neg_months_36": neg_m,
            }
            rows.append(row)
            if row["all_years_pos"]:
                s = (
                    pd.Series(
                        [v - 10000.0 for _, v in eq],
                        index=pd.DatetimeIndex([t for t, _ in eq]),
                    )
                    .resample("1h")
                    .last()
                    .ffill()
                    .fillna(0.0)
                )
                hourly_pnls[(e_name, h_name, exit_name)] = s

    all_df = pd.DataFrame(rows).sort_values(
        by=["all_years_pos", "min_year_pct", "sharpe"], ascending=[False, False, False]
    )
    cons_df = all_df[all_df["all_years_pos"]].copy()

    ALL_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(ALL_CSV, index=False)
    cons_df.to_csv(CONSISTENT_CSV, index=False)

    print(f"\nFound {len(cons_df)} / {len(all_df)} GK combinations positive in ALL 3 years (2024, 2025, 2026).")
    if cons_df.empty:
        print("None positive in all 3 years! Top 15 by min_year_pct:")
        print(all_df.head(15).to_string(index=False))
        return

    print("\n=== All 3-Year Consistent GK Combinations ===")
    print(cons_df.to_string(index=False))

    # Pick best exit per distinct (entry_tf, htf) for 4-sleeve and 5-sleeve portfolio search
    best_per_pair = (
        cons_df.sort_values(by=["sharpe", "min_year_pct"], ascending=False)
        .drop_duplicates(subset=["entry_tf", "htf"], keep="first")
        .reset_index(drop=True)
    )
    print(f"\nDistinct consistent (entry_tf, htf) pairs: {len(best_per_pair)}")

    if len(best_per_pair) >= 2:
        k_max = min(5, len(best_per_pair))
        k_min = min(4, len(best_per_pair))
        keys = [(r.entry_tf, r.htf, r.exit_mode) for _, r in best_per_pair.iterrows()]
        pnl_df = pd.concat([hourly_pnls[k] for k in keys], axis=1).ffill().fillna(0.0)
        idx_dt = pnl_df.index
        pnl_mat = pnl_df.to_numpy()
        s_dummy = pd.Series(np.arange(len(idx_dt)), index=idx_dt)
        me_idx = s_dummy.resample("ME").last().dropna().astype(int).to_numpy()
        ye_idx = s_dummy.resample("YE").last().dropna().astype(int).to_numpy()
        de_idx = s_dummy.resample("1D").last().dropna().astype(int).to_numpy()

        combo_rows = []
        for k in range(k_min, k_max + 1):
            for idxs in combinations(range(len(keys)), k):
                eq_arr = 10000.0 + pnl_mat[:, idxs].sum(axis=1)
                tot_ret = (eq_arr[-1] - 10000.0) / 10000.0 * 100.0
                peaks = np.maximum.accumulate(eq_arr)
                max_dd = float(np.max((peaks - eq_arr) / peaks * 100.0))

                d_eq = eq_arr[de_idx]
                d_rets = np.diff(d_eq) / d_eq[:-1]
                sharpe = float(np.mean(d_rets) / np.std(d_rets) * np.sqrt(252.0)) if np.std(d_rets) > 0 else 0.0

                y_eq = np.concatenate(([10000.0], eq_arr[ye_idx]))
                y_rets = (np.diff(y_eq) / y_eq[:-1]) * 100.0

                m_eq = np.concatenate(([10000.0], eq_arr[me_idx]))
                m_rets = (np.diff(m_eq) / m_eq[:-1]) * 100.0
                neg_m = int(np.sum(m_rets < 0))
                pos_m = int(np.sum(m_rets > 0))
                worst_m = float(np.min(m_rets))

                lbl = " | ".join(f"{keys[i][0]}+{keys[i][1]}[{keys[i][2]}]" for i in idxs)
                combo_rows.append(
                    {
                        "k": k,
                        "sleeves": lbl,
                        "total_ret_pct": round(tot_ret, 2),
                        "y2024_pct": round(float(y_rets[0]), 2),
                        "y2025_pct": round(float(y_rets[1]), 2),
                        "y2026_pct": round(float(y_rets[2]), 2),
                        "max_dd_pct": round(max_dd, 2),
                        "sharpe": round(sharpe, 2),
                        "neg_months_36": neg_m,
                        "pos_months_36": pos_m,
                        "worst_month_pct": round(worst_m, 2),
                    }
                )
        combo_df = pd.DataFrame(combo_rows).sort_values(
            by=["neg_months_36", "sharpe", "total_ret_pct"], ascending=[True, False, False]
        )
        combo_df.to_csv(COMBO_CSV, index=False)
        print("\n=== Top GK 3-Year Portfolios ===")
        print(combo_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
