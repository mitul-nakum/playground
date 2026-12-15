"""Run FDAM Top Sleeves & Combined Portfolios on 2024 XAUUSD raw tick data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from backtest.data import stream_ticks_to_ohlc
from runners.run_fdam_full_matrix import _period_returns
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_fdam_phase3_exit_sweep import EXIT_MODES, simulate_fdam_exit
from runners.run_fdam_portfolio import (
    TOP_4_DIVERSE,
    TOP_5_DIVERSE,
    TOP_10_SPECS,
    combine_sleeves,
)

DATA_DIR = Path("data/xauusd")
CACHE_2024_1M = Path("data/cache/xauusd_2024_1m.csv")
SLEEVES_CSV = Path("reports/fdam_2024_sleeves.csv")
PORTFOLIO_CSV = Path("reports/fdam_2024_portfolio.csv")


def load_2024_1m_data() -> pd.DataFrame:
    if CACHE_2024_1M.exists():
        df = pd.read_csv(CACHE_2024_1M, parse_dates=["datetime"])
        df.set_index("datetime", inplace=True)
        return df.sort_index()

    CACHE_2024_1M.parent.mkdir(parents=True, exist_ok=True)
    csvs = sorted(DATA_DIR.glob("xauusd-tick-2024-*.csv"))
    frames: list[pd.DataFrame] = []
    for p in csvs:
        print(f"Streaming 1m bars from {p.name}...")
        df = stream_ticks_to_ohlc(p, timeframe_minutes=1)
        if not df.empty:
            frames.append(df)
    combined = pd.concat(frames)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.to_csv(CACHE_2024_1M)
    return combined


def main() -> None:
    df_1m_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]

    exit_map = {name: (mtype, tmult) for name, mtype, tmult in EXIT_MODES}
    entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]] = {}
    htf_cache: dict[tuple[str, int], list[tuple[pd.Timestamp, bool, bool]]] = {}

    def run_spec(spec: tuple[str, int, str, int, str, str]) -> dict[str, Any]:
        e_tf, e_min, h_tf, h_min, mtf_mode, exit_name = spec
        if e_min not in entry_cache:
            entry_cache[e_min] = resample_with_subbars(df_1m_2024, e_min)
        if (mtf_mode, h_min) not in htf_cache:
            df_h, _ = resample_with_subbars(df_1m_2024, h_min)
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

    # 1. Individual Top 10 sleeves
    sleeve_rows: list[dict[str, Any]] = []
    spec_results: dict[tuple[str, int, str, int, str, str], dict[str, Any]] = {}
    for spec in TOP_10_SPECS:
        e_tf, e_min, h_tf, h_min, mtf_mode, exit_name = spec
        res = run_spec(spec)
        spec_results[spec] = res
        m = res["metrics"]
        q_rets = _period_returns(res["equity_curve"], "QE")
        m_rets = _period_returns(res["equity_curve"], "ME")
        neg_m = sum(1 for v in m_rets.values() if v < 0)
        sleeve_rows.append(
            {
                "entry_tf": e_tf,
                "htf": h_tf,
                "mtf_mode": mtf_mode,
                "exit_mode": exit_name,
                "trades": m["trades"],
                "win_rate": m["win_rate"],
                "pf": m["pf"],
                "y2024_ret_pct": m["ret_pct"],
                "max_dd_pct": m["max_dd_pct"],
                "sharpe": m["sharpe"],
                "neg_months": neg_m,
                **q_rets,
            }
        )

    s_df = pd.DataFrame(sleeve_rows)
    SLEEVES_CSV.parent.mkdir(parents=True, exist_ok=True)
    s_df.to_csv(SLEEVES_CSV, index=False)
    print("\n=== FDAM 2024 OOS — Individual Top 10 Sleeves (1% Risk of Balance) ===")
    print(s_df.to_string(index=False))

    # 2. Combined Portfolios
    groups = [
        ("Top4_Diverse (2H+1D, 2H+4H, 1H+2H, 1H+4H)", TOP_4_DIVERSE),
        ("Top5_Diverse (Top4 + 15m+1D)", TOP_5_DIVERSE),
        ("Top10_All (Top 10 of 240)", TOP_10_SPECS),
    ]

    port_rows: list[dict[str, Any]] = []
    for gname, specs in groups:
        results = [spec_results.get(s) or run_spec(s) for s in specs]
        comb = combine_sleeves(results)
        m = comb["metrics"]
        m_vals = list(comb["m_rets"].values())
        neg_m = sum(1 for v in m_vals if v < 0)
        pos_m = sum(1 for v in m_vals if v > 0)
        worst_m = min(m_vals) if m_vals else 0.0
        port_rows.append(
            {
                "portfolio": gname,
                "sleeves": len(specs),
                "trades": m["trades"],
                "win_rate": m["win_rate"],
                "pf": m["pf"],
                "y2024_ret_pct": m["ret_pct"],
                "max_dd_pct": m["max_dd_pct"],
                "sharpe": m["sharpe"],
                "neg_months": neg_m,
                "pos_months": pos_m,
                "worst_month_pct": worst_m,
            }
        )
        print(f"\n=== 2024 {gname} ===")
        print(f"Quarterly: {comb['q_rets']}")
        print(f"Monthly:   {comb['m_rets']}")

    p_df = pd.DataFrame(port_rows)
    p_df.to_csv(PORTFOLIO_CSV, index=False)
    print("\n=== FDAM 2024 OOS — Combined Additive Portfolios (1% Risk Per Sleeve) ===")
    print(p_df.to_string(index=False))


if __name__ == "__main__":
    main()
