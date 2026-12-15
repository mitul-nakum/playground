"""Combined Additive Portfolio Runner for Top FDAM Sleeves (1% risk per sleeve)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from runners.run_fdam_full_matrix import _period_returns
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    compute_metrics,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_phase3_exit_sweep import EXIT_MODES, simulate_fdam_exit

OUT_CSV = Path("reports/fdam_combined_portfolio.csv")

# Top 10 from Yearly & Overall Summary (2025-2026, 1% risk of balance)
TOP_10_SPECS: list[tuple[str, int, str, int, str, str]] = [
    ("2H", 120, "1D", 1440, "strict", "trail_atr_2.5"),
    ("2H", 120, "1D", 1440, "strict", "trail_atr_3.0"),
    ("2H", 120, "4H", 240, "strict", "trail_atr_2.5"),
    ("1H", 60, "2H", 120, "strict", "trail_atr_2.5"),
    ("1H", 60, "2H", 120, "strict", "trail_atr_3.0"),
    ("1H", 60, "2H", 120, "strict", "native_tp2"),
    ("2H", 120, "1D", 1440, "strict", "trail_atr_2.0"),
    ("15m", 15, "1D", 1440, "strict", "trail_atr_3.0"),
    ("2H", 120, "4H", 240, "strict", "trail_atr_3.0"),
    ("2H", 120, "1D", 1440, "slope", "trail_atr_2.5"),
]

# Diversified Top 4 (distinct entry/HTF/exit pairs)
TOP_4_DIVERSE = [
    ("2H", 120, "1D", 1440, "strict", "trail_atr_2.5"),
    ("2H", 120, "4H", 240, "strict", "trail_atr_2.5"),
    ("1H", 60, "2H", 120, "strict", "trail_atr_2.5"),
    ("1H", 60, "4H", 240, "strict", "trail_atr_3.0"),
]

# Diversified Top 5 (adding 15m+1D strict trail_atr_3.0)
TOP_5_DIVERSE = TOP_4_DIVERSE + [
    ("15m", 15, "1D", 1440, "strict", "trail_atr_3.0"),
]


def combine_sleeves(
    sleeve_results: list[dict[str, Any]],
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    """Combine multiple independent 1%-risk sleeves additively on a shared $10k account."""
    all_trades: list[dict[str, Any]] = []
    eq_series_list: list[pd.Series] = []

    for res in sleeve_results:
        all_trades.extend(res["trades"])
        eq = res["equity_curve"]
        s = pd.Series(
            [v - initial_cash for _, v in eq],
            index=pd.DatetimeIndex([t for t, _ in eq]),
        )
        # Resample to 15m/1H common grid (1H is clean and fast)
        eq_series_list.append(s.resample("1h").last().ffill().fillna(0.0))

    combined_pnl_df = pd.concat(eq_series_list, axis=1).ffill().fillna(0.0)
    combined_eq = initial_cash + combined_pnl_df.sum(axis=1)
    equity_curve = [(dt, float(val)) for dt, val in combined_eq.items()]

    metrics = compute_metrics(all_trades, equity_curve, initial_cash=initial_cash)
    y_rets = _period_returns(equity_curve, "YE")
    q_rets = _period_returns(equity_curve, "QE")
    m_rets = _period_returns(equity_curve, "ME")
    return {
        "metrics": metrics,
        "y_rets": y_rets,
        "q_rets": q_rets,
        "m_rets": m_rets,
    }


def main() -> None:
    df_1m = load_1m_data()
    df_1m_full = df_1m.loc["2025-01-01":"2026-12-31"]

    exit_map = {name: (mtype, tmult) for name, mtype, tmult in EXIT_MODES}
    entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]] = {}
    htf_cache: dict[tuple[str, int], list[tuple[pd.Timestamp, bool, bool]]] = {}

    def run_spec(spec: tuple[str, int, str, int, str, str]) -> dict[str, Any]:
        e_tf, e_min, h_tf, h_min, mtf_mode, exit_name = spec
        if e_min not in entry_cache:
            entry_cache[e_min] = resample_with_subbars(df_1m_full, e_min)
        if (mtf_mode, h_min) not in htf_cache:
            df_h, _ = resample_with_subbars(df_1m_full, h_min)
            if mtf_mode == "strict":
                htf_cache[(mtf_mode, h_min)] = build_htf_ema_trend_strict(df_h, h_min, 21)
            else:
                htf_cache[(mtf_mode, h_min)] = build_htf_ema_series(df_h, h_min, 21)
        df_e, sb_e = entry_cache[e_min]
        mtype, tmult = exit_map[exit_name]
        return simulate_fdam_exit(
            df_e,
            sb_e,
            htf_cache[(mtf_mode, h_min)],
            mode_type=mtype,
            trail_atr_mult=tmult,
            risk_pct=1.0,
        )

    groups = [
        ("Top4_Diverse (2H+1D, 2H+4H, 1H+2H, 1H+4H)", TOP_4_DIVERSE),
        ("Top5_Diverse (Top4 + 15m+1D)", TOP_5_DIVERSE),
        ("Top10_All (Top 10 of 240)", TOP_10_SPECS),
    ]

    summary_rows: list[dict[str, Any]] = []
    for gname, specs in groups:
        results = [run_spec(s) for s in specs]
        comb = combine_sleeves(results)
        m = comb["metrics"]
        m_vals = list(comb["m_rets"].values())
        neg_m = sum(1 for v in m_vals if v < 0)
        pos_m = sum(1 for v in m_vals if v > 0)
        worst_m = min(m_vals) if m_vals else 0.0

        summary_rows.append(
            {
                "portfolio": gname,
                "sleeves": len(specs),
                "trades": m["trades"],
                "win_rate": m["win_rate"],
                "pf": m["pf"],
                "total_ret_pct": m["ret_pct"],
                "y2025_pct": comb["y_rets"].get("2025", 0.0),
                "y2026_pct": comb["y_rets"].get("2026", 0.0),
                "max_dd_pct": m["max_dd_pct"],
                "sharpe": m["sharpe"],
                "neg_months": neg_m,
                "pos_months": pos_m,
                "worst_month_pct": worst_m,
            }
        )
        print(f"\n=== {gname} ===")
        print(f"Quarterly: {comb['q_rets']}")
        print(f"Monthly:   {comb['m_rets']}")

    out_df = pd.DataFrame(summary_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print("\n=== FDAM Combined Additive Portfolios (2025-2026, 1% Risk Per Sleeve) ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
