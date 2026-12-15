"""3-Year Consistency Check (2024-2026) across ALL 240 FDAM combinations.

Identifies non-overfit parameter plateaus that are profitable in every single
calendar year (2024, 2025, and 2026) at 1% risk of balance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from runners.run_fdam_2024_oos import load_2024_1m_data
from runners.run_fdam_full_matrix import ENTRY_TFS, HTF_TFS, _period_returns
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_phase3_exit_sweep import EXIT_MODES, simulate_fdam_exit

ALL_CSV = Path("reports/fdam_3year_all240.csv")
CONSISTENT_CSV = Path("reports/fdam_3year_consistent.csv")


def main() -> None:
    df_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]
    df_2526 = load_1m_data().loc["2025-01-01":"2026-12-31"]
    df_1m_full = pd.concat([df_2024, df_2526])
    df_1m_full = df_1m_full[~df_1m_full.index.duplicated(keep="last")].sort_index()

    entry_cache: dict[str, tuple[pd.DataFrame, list[Any]]] = {}
    for e_name, e_min in ENTRY_TFS:
        entry_cache[e_name] = resample_with_subbars(df_1m_full, e_min)

    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}
    for h_name, h_min in HTF_TFS:
        df_h, _ = resample_with_subbars(df_1m_full, h_min)
        htf_cache[("slope", h_name)] = build_htf_ema_series(df_h, h_min, 21)
        htf_cache[("strict", h_name)] = build_htf_ema_trend_strict(df_h, h_min, 21)

    entry_combos: list[tuple[str, str, str, list[tuple[pd.Timestamp, bool, bool]]]] = []
    for e_name, e_min in ENTRY_TFS:
        df_e, _ = entry_cache[e_name]
        no_htf_series = [(df_e.index[0], True, True)]
        entry_combos.append((e_name, "none", "no_htf", no_htf_series))
        for h_name, h_min in HTF_TFS:
            if h_min <= e_min:
                continue
            for mode in ("slope", "strict"):
                entry_combos.append((e_name, h_name, mode, htf_cache[(mode, h_name)]))

    rows: list[dict[str, Any]] = []
    print(f"Running 3-year (2024-2026) consistency check across {len(entry_combos) * len(EXIT_MODES)} combinations...")

    for e_name, h_name, mode, htf_series in entry_combos:
        df_e, sb_e = entry_cache[e_name]
        for exit_name, mode_type, trail_mult in EXIT_MODES:
            res = simulate_fdam_exit(
                df_e,
                sb_e,
                htf_series,
                mode_type=mode_type,
                trail_atr_mult=trail_mult,
                risk_pct=1.0,
            )
            m = res["metrics"]
            y_rets = _period_returns(res["equity_curve"], "YE")
            m_rets = _period_returns(res["equity_curve"], "ME")
            y24 = y_rets.get("2024", 0.0)
            y25 = y_rets.get("2025", 0.0)
            y26 = y_rets.get("2026", 0.0)
            neg_m = sum(1 for v in m_rets.values() if v < 0)

            rows.append(
                {
                    "entry_tf": e_name,
                    "htf": h_name,
                    "mtf_mode": mode,
                    "exit_mode": exit_name,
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
            )

    all_df = pd.DataFrame(rows).sort_values(
        by=["all_years_pos", "min_year_pct", "sharpe"], ascending=[False, False, False]
    )
    cons_df = all_df[all_df["all_years_pos"]].copy()

    ALL_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(ALL_CSV, index=False)
    cons_df.to_csv(CONSISTENT_CSV, index=False)

    print(f"\nFound {len(cons_df)} / {len(all_df)} combinations positive in ALL 3 years (2024, 2025, 2026).")
    print("\n=== All 3-Year Consistent Combinations (Sorted by Worst-Year Return & Sharpe) ===")
    if not cons_df.empty:
        print(cons_df.to_string(index=False))
    else:
        print("None! Top 15 by min_year_pct:")
        print(all_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
