"""Full FDAM Matrix across ALL (Entry TF, HTF, MTF Mode, Exit Mode) combinations.

Computes Monthly, Quarterly, and Yearly returns & stats at 1% risk of balance
over 2025-2026 XAUUSD raw tick-derived bars.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    compute_metrics,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_phase3_exit_sweep import EXIT_MODES, simulate_fdam_exit

OUT_DIR = Path("reports")
YEARLY_CSV = OUT_DIR / "fdam_full_matrix_yearly.csv"
QUARTERLY_CSV = OUT_DIR / "fdam_full_matrix_quarterly.csv"
MONTHLY_CSV = OUT_DIR / "fdam_full_matrix_monthly.csv"

ENTRY_TFS: list[tuple[str, int]] = [
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
]

HTF_TFS: list[tuple[str, int]] = [
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
    ("1D", 1440),
]


def _period_returns(
    equity_curve: list[tuple[pd.Timestamp, float]], freq: str
) -> dict[str, float]:
    """Compute % return per calendar period ('Y', 'QE', 'ME') from MTM equity curve."""
    if not equity_curve:
        return {}
    s = pd.Series(
        [e for _, e in equity_curve],
        index=pd.DatetimeIndex([t for t, _ in equity_curve]),
    )
    # Resample to period end, prepend initial 10000.0 so first period return is exact
    per_end = s.resample(freq).last().dropna()
    out: dict[str, float] = {}
    prev_val = 10000.0
    for dt, val in per_end.items():
        if freq == "YE":
            lbl = str(dt.year)
        elif freq == "QE":
            q = (dt.month - 1) // 3 + 1
            lbl = f"{dt.year}-Q{q}"
        else:
            lbl = f"{dt.year}-{dt.month:02d}"
        ret = (float(val) - prev_val) / prev_val * 100.0 if prev_val > 0 else 0.0
        out[lbl] = round(ret, 2)
        prev_val = float(val)
    return out


def main() -> None:
    df_1m = load_1m_data()
    df_1m_full = df_1m.loc["2025-01-01":"2026-12-31"]

    # Prebuild entry TF bars and sub-bars
    entry_cache: dict[str, tuple[pd.DataFrame, list[Any]]] = {}
    for e_name, e_min in ENTRY_TFS:
        entry_cache[e_name] = resample_with_subbars(df_1m_full, e_min)

    # Prebuild HTF series
    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}
    for h_name, h_min in HTF_TFS:
        df_h, _ = resample_with_subbars(df_1m_full, h_min)
        htf_cache[("slope", h_name)] = build_htf_ema_series(df_h, h_min, 21)
        htf_cache[("strict", h_name)] = build_htf_ema_trend_strict(df_h, h_min, 21)

    # Build all (entry_tf, htf, mtf_mode) combinations including no_htf
    entry_combos: list[tuple[str, str, str, list[tuple[pd.Timestamp, bool, bool]]]] = []
    for e_name, e_min in ENTRY_TFS:
        df_e, _ = entry_cache[e_name]
        # Always-true HTF series for pure no_htf
        no_htf_series = [(df_e.index[0], True, True)]
        entry_combos.append((e_name, "none", "no_htf", no_htf_series))
        for h_name, h_min in HTF_TFS:
            if h_min <= e_min:
                continue
            for mode in ("slope", "strict"):
                entry_combos.append((e_name, h_name, mode, htf_cache[(mode, h_name)]))

    yearly_rows: list[dict[str, Any]] = []
    quarterly_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []

    total_runs = len(entry_combos) * len(EXIT_MODES)
    print(f"Running full FDAM matrix: {len(entry_combos)} entry combos x {len(EXIT_MODES)} exits = {total_runs} simulations (1% risk of balance)...")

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
            eq = res["equity_curve"]

            y_rets = _period_returns(eq, "YE")
            q_rets = _period_returns(eq, "QE")
            m_rets = _period_returns(eq, "ME")

            base_info = {
                "entry_tf": e_name,
                "htf": h_name,
                "mtf_mode": mode,
                "exit_mode": exit_name,
            }

            y_row = {
                **base_info,
                "trades": m["trades"],
                "win_rate": m["win_rate"],
                "pf": m["pf"],
                "total_ret_pct": m["ret_pct"],
                "max_dd_pct": m["max_dd_pct"],
                "sharpe": m["sharpe"],
                "y2025_pct": y_rets.get("2025", 0.0),
                "y2026_pct": y_rets.get("2026", 0.0),
            }
            yearly_rows.append(y_row)
            quarterly_rows.append({**base_info, "total_ret_pct": m["ret_pct"], **q_rets})
            monthly_rows.append({**base_info, "total_ret_pct": m["ret_pct"], **m_rets})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y_df = pd.DataFrame(yearly_rows).sort_values(by=["sharpe", "pf"], ascending=False)
    q_df = pd.DataFrame(quarterly_rows).sort_values(by="total_ret_pct", ascending=False)
    m_df = pd.DataFrame(monthly_rows).sort_values(by="total_ret_pct", ascending=False)

    y_df.to_csv(YEARLY_CSV, index=False)
    q_df.to_csv(QUARTERLY_CSV, index=False)
    m_df.to_csv(MONTHLY_CSV, index=False)

    print(f"\nSaved {len(y_df)} rows to:")
    print(f"  Yearly:    {YEARLY_CSV}")
    print(f"  Quarterly: {QUARTERLY_CSV}")
    print(f"  Monthly:   {MONTHLY_CSV}")
    print("\n=== Top 25 Overall (2025-2026 Continuous, 1% Risk of Balance) ===")
    print(y_df.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
