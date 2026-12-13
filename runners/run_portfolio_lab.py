"""Portfolio backtest runner combining H1-MTF-H4-EX, H4-V8, and M30-V9."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest.runner import run_backtest
from runners.run_matrix_lab import (
    BASE_RAW_KWARGS,
    SYMBOL_FEES,
    _compute_chop_zone_trending_gate,
    _compute_ttm_squeeze_off_gate,
    align_htf_renko_bias,
    load_or_build_ohlc_cache,
)


def _to_daily_returns_df(
    curves: dict[str, list[tuple[pd.Timestamp, float]]],
) -> pd.DataFrame:
    """Resample each equity curve onto a common daily UTC calendar and compute daily returns."""
    daily_series: dict[str, pd.Series] = {}
    for name, curve in curves.items():
        if not curve:
            daily_series[name] = pd.Series(dtype="float64")
            continue
        idx = pd.DatetimeIndex([pd.Timestamp(dt) for dt, _ in curve])
        vals = [float(v) for _, v in curve]
        s = pd.Series(vals, index=idx, dtype="float64")
        s = s[~s.index.duplicated(keep="last")].sort_index()
        daily_series[name] = s.resample("1D").last()

    aligned = pd.DataFrame(daily_series).sort_index().ffill().bfill()
    rets = aligned.pct_change().fillna(0.0)
    return rets


def combine_equity_curves(
    curves: dict[str, list[tuple[pd.Timestamp, float]]],
    weights: dict[str, float],
) -> dict[str, Any]:
    """Combine component equity curves using daily weighted returns and compute portfolio metrics."""
    rets_df = _to_daily_returns_df(curves)
    if rets_df.empty:
        return {
            "return_pct": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "equity_curve": pd.Series(dtype="float64"),
        }

    port_rets = pd.Series(0.0, index=rets_df.index, dtype="float64")
    for name, w in weights.items():
        if name in rets_df.columns:
            port_rets = port_rets + float(w) * rets_df[name]

    eq = (1.0 + port_rets).cumprod()
    return_pct = float((eq.iloc[-1] - 1.0) * 100.0)

    peaks = eq.cummax()
    dd = ((peaks - eq) / peaks) * 100.0
    max_dd = float(dd.max()) if not dd.empty else 0.0

    # Annualized Sharpe (252 trading days)
    if len(port_rets) > 1 and port_rets.std(ddof=1) > 0:
        sharpe = float((port_rets.mean() / port_rets.std(ddof=1)) * math.sqrt(252.0))
    else:
        sharpe = 0.0

    # Annualized Return / Max DD (Calmar)
    n_days = max(1, (eq.index[-1] - eq.index[0]).days)
    ann_return_pct = ((float(eq.iloc[-1]) ** (365.0 / n_days)) - 1.0) * 100.0
    calmar = float(ann_return_pct / max_dd) if max_dd > 0 else 0.0

    return {
        "return_pct": return_pct,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "equity_curve": eq,
    }


def compute_daily_correlation_matrix(
    curves: dict[str, list[tuple[pd.Timestamp, float]]],
) -> pd.DataFrame:
    """Compute pairwise Pearson correlation matrix of daily returns."""
    rets_df = _to_daily_returns_df(curves)
    return rets_df.corr(method="pearson")


def evaluate_portfolio_combos(
    curves: dict[str, list[tuple[pd.Timestamp, float]]],
    trades_by_strat: dict[str, list[dict[str, Any]]],
    strat_names: list[str],
    weight_mode: str = "equal",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate full combined portfolios (Equal-Weight & Additive) and rank all 2..N subsets."""
    n_strats = len(strat_names)
    total_trades = sum(len(trades_by_strat.get(s, [])) for s in strat_names)

    def _row(label: str, mode: str, n_bots: int, res: dict[str, Any], trades: int) -> dict[str, Any]:
        ret_pct = float(res["return_pct"])
        max_dd = float(res["max_dd"])
        ret_dd = (ret_pct / max_dd) if max_dd > 0 else 0.0
        return {
            "Combo": label,
            "Mode": mode,
            "Bots": n_bots,
            "Return %": round(ret_pct, 2),
            "Max DD %": round(max_dd, 2),
            "Ret/DD": round(ret_dd, 2),
            "Calmar": round(float(res["calmar"]), 2),
            "Sharpe": round(float(res["sharpe"]), 2),
            "Trades": int(trades),
        }

    eq_all = combine_equity_curves(curves, {s: 1.0 / n_strats for s in strat_names})
    add_all = combine_equity_curves(curves, {s: 1.0 for s in strat_names})
    full_df = pd.DataFrame(
        [
            _row(f"ALL-{n_strats}", "Equal-Weight", n_strats, eq_all, total_trades),
            _row(f"ALL-{n_strats}", "Additive", n_strats, add_all, total_trades),
        ]
    )

    is_additive = weight_mode == "additive"
    mode_lbl = "Additive" if is_additive else "Equal-Weight"
    combo_rows: list[dict[str, Any]] = []
    for k in range(2, n_strats + 1):
        for combo in itertools.combinations(strat_names, k):
            w = {s: (1.0 if is_additive else 1.0 / k) for s in combo}
            res = combine_equity_curves({s: curves[s] for s in combo}, w)
            t_count = sum(len(trades_by_strat.get(s, [])) for s in combo)
            combo_rows.append(_row(" + ".join(combo), mode_lbl, k, res, t_count))

    combos_df = pd.DataFrame(combo_rows)
    if not combos_df.empty:
        combos_df = combos_df.sort_values(
            by=["Calmar", "Sharpe", "Return %"], ascending=[False, False, False]
        ).reset_index(drop=True)

    corr_df = compute_daily_correlation_matrix({s: curves[s] for s in strat_names})
    return full_df, combos_df, corr_df


def run_portfolio_lab(
    symbol: str = "xauusd",
    start: str = "2025-07-01",
    end: str = "2026-12-08",
    fee: float | None = None,
    cash: float = 10_000.0,
    cache_dir: str | Path = Path("data/cache"),
    report_dir: str | Path = Path("reports"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run H1-MTF-H4-EX, H4-V8, and M30-V9 and evaluate combined portfolios."""
    default_fee = SYMBOL_FEES.get(symbol.lower(), 0.35)
    actual_fee = float(fee) if fee is not None else default_fee
    csv_paths = sorted(Path(f"data/{symbol}").glob("*.csv"))

    # Load cached OHLCV bars
    df_m30 = load_or_build_ohlc_cache(symbol, start, end, 30, csv_paths, cache_dir=cache_dir)
    df_h1 = load_or_build_ohlc_cache(symbol, start, end, 60, csv_paths, cache_dir=cache_dir)
    df_h4 = load_or_build_ohlc_cache(symbol, start, end, 240, csv_paths, cache_dir=cache_dir)

    # 1. H1-MTF-H4-EX
    htf_bias = align_htf_renko_bias(df_h1, df_h4, ltf_min=60, htf_min=240)
    res_h1 = run_backtest(
        df_h1,
        commission_per_unit=actual_fee,
        cash=cash,
        strategy_kwargs={
            **BASE_RAW_KWARGS,
            "entry_gate": htf_bias,
            "exit_gate": htf_bias,
            "htf_exit_only": True,
        },
    )

    # 2. H4-V8 (H4 + TTM Squeeze OFF)
    sq_gate = _compute_ttm_squeeze_off_gate(df_h4)
    res_h4 = run_backtest(
        df_h4,
        commission_per_unit=actual_fee,
        cash=cash,
        strategy_kwargs={**BASE_RAW_KWARGS, "entry_gate": sq_gate},
    )

    # 3. M30-V9 (M30 + Chop Zone Trending)
    cz_gate = _compute_chop_zone_trending_gate(df_m30)
    res_m30 = run_backtest(
        df_m30,
        commission_per_unit=actual_fee,
        cash=cash,
        strategy_kwargs={**BASE_RAW_KWARGS, "entry_gate": cz_gate},
    )

    curves = {
        "H1-MTF-H4-EX": res_h1["equity_curve"],
        "H4-V8": res_h4["equity_curve"],
        "M30-V9": res_m30["equity_curve"],
    }
    trade_counts = {
        "H1-MTF-H4-EX": len(res_h1["trades"]),
        "H4-V8": len(res_h4["trades"]),
        "M30-V9": len(res_m30["trades"]),
    }

    configs = [
        ("H1-MTF-H4-EX", {"H1-MTF-H4-EX": 1.0}, trade_counts["H1-MTF-H4-EX"]),
        ("H4-V8", {"H4-V8": 1.0}, trade_counts["H4-V8"]),
        ("M30-V9", {"M30-V9": 1.0}, trade_counts["M30-V9"]),
        (
            "PORTFOLIO-EQ",
            {"H1-MTF-H4-EX": 1.0 / 3.0, "H4-V8": 1.0 / 3.0, "M30-V9": 1.0 / 3.0},
            sum(trade_counts.values()),
        ),
        (
            "PORTFOLIO-2BOT-EQ",
            {"H1-MTF-H4-EX": 0.5, "H4-V8": 0.5},
            trade_counts["H1-MTF-H4-EX"] + trade_counts["H4-V8"],
        ),
        (
            "PORTFOLIO-ADD",
            {"H1-MTF-H4-EX": 1.0, "H4-V8": 1.0, "M30-V9": 1.0},
            sum(trade_counts.values()),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, weights, n_trades in configs:
        m = combine_equity_curves(curves, weights)
        rows.append(
            {
                "Strategy": label,
                "Return %": round(m["return_pct"], 2),
                "Trades": int(n_trades),
                "Max DD %": round(m["max_dd"], 2),
                "Sharpe": round(m["sharpe"], 2),
                "Calmar": round(m["calmar"], 2),
            }
        )

    summary_df = pd.DataFrame(rows)
    corr_df = compute_daily_correlation_matrix(curves).round(4)

    if abs(actual_fee - default_fee) > 1e-12:
        out_name = f"portfolio_{start}_{end}_fee{actual_fee}.csv"
    else:
        out_name = f"portfolio_{start}_{end}.csv"
    out_path = Path(report_dir) / symbol / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)

    return summary_df, corr_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-bot Portfolio Lab.")
    parser.add_argument("--symbol", default="xauusd", help="Symbol (default: xauusd)")
    parser.add_argument("--start", default="2025-07-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-12-08", help="End date (YYYY-MM-DD)")
    parser.add_argument("--fee", type=float, default=0.35, help="Per-unit fee per side")
    args = parser.parse_args()

    summary_df, corr_df = run_portfolio_lab(
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        fee=args.fee,
    )
    print(f"\n=== {args.symbol.upper()} Portfolio Lab ({args.start} to {args.end}, fee=${args.fee}/oz) ===")
    print(summary_df.to_string(index=False))
    print("\n--- Daily Return Correlation Matrix (3x3) ---")
    print(corr_df.to_string())


if __name__ == "__main__":
    main()
