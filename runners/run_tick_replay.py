"""CLI runner for chunked raw-tick Bid/Ask replay with optional monthly breakdown."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from backtest.tick_replay import (
    compute_monthly_breakdown,
    compute_regime_diagnostics,
    replay_ticks_from_csv,
)
from runners.run_portfolio_lab import combine_equity_curves, evaluate_portfolio_combos


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chunked raw-tick Bid/Ask replay.")
    parser.add_argument("--symbol", default="xauusd", help="Symbol (default: xauusd)")
    parser.add_argument("--start", default=None, help="Optional start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Optional end date (YYYY-MM-DD)")
    parser.add_argument("--tick-csv", default=None, help="Optional single tick CSV path")
    parser.add_argument("--slippage", type=float, default=0.0, help="Extra slippage per side ($)")
    parser.add_argument("--monthly", action="store_true", help="Print YYYY-MM monthly breakdown")
    parser.add_argument("--diagnostics", action="store_true", help="Print regime & side diagnostics")
    parser.add_argument("--split-date", default="2025-07-01", help="Regime split date (YYYY-MM-DD)")
    parser.add_argument("--h2-macro", action="store_true", help="Run H2 + 1D EMA50/200 macro replay mode")
    parser.add_argument("--combine", action="store_true", help="Evaluate combined portfolios and rank best subsets")
    args = parser.parse_args()

    if args.tick_csv is not None:
        csv_paths = [Path(args.tick_csv)]
    else:
        csv_paths = sorted(Path(f"data/{args.symbol}").glob("*.csv"))

    t0 = time.perf_counter()
    results = replay_ticks_from_csv(
        csv_paths=csv_paths,
        start=args.start,
        end=args.end,
        initial_cash=10_000.0,
        slippage=args.slippage,
        h2_macro=args.h2_macro,
    )
    elapsed = time.perf_counter() - t0

    strat_names = (
        [
            "H1-MTF-H2-EX",
            "H1-MTF-H2-EX-EMA50",
            "H1-MTF-H2-EX-EMA200",
            "H2-V9",
            "H2-V9-EMA50",
            "H1-MTF-H4-EX-EMA50",
        ]
        if args.h2_macro
        else ["H4-V8", "H1-MTF-H4-EX", "M30-V9"]
    )
    prefix = "tick_replay_h2_macro" if args.h2_macro else "tick_replay"

    # Detect actual start/end dates from equity curves
    all_dts = [
        dt
        for name in strat_names
        for dt, _ in results[name].get("equity_curve", [])
    ]
    start_lbl = args.start or (min(all_dts).strftime("%Y-%m-%d") if all_dts else "start")
    end_lbl = args.end or (max(all_dts).strftime("%Y-%m-%d") if all_dts else "end")

    rows = []
    for name in strat_names:
        m = results[name]
        rows.append(
            {
                "Strategy": name,
                "Return %": round(m["return_pct"], 2),
                "Trades": int(m["trades"]),
                "Win Rate %": round(m["win_rate"], 2),
                "PF": round(m["pf"], 2),
                "Max DD %": round(m["max_dd"], 2),
                "Sharpe": round(m["sharpe"], 2),
                "Avg Spread ($)": round(m["avg_spread"], 4),
            }
        )
    df = pd.DataFrame(rows)
    out_path = Path("reports") / args.symbol / f"{prefix}_{start_lbl}_{end_lbl}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"\n=== {args.symbol.upper()} Raw-Tick Bid/Ask Replay ({start_lbl} to {end_lbl}, {elapsed:.2f}s) ===")
    print(df.to_string(index=False))

    if args.monthly:
        m_dfs: dict[str, pd.DataFrame] = {}
        for name in strat_names:
            ec = results[name]["equity_curve"]
            s = pd.Series(
                [v for _, v in ec],
                index=pd.DatetimeIndex([dt for dt, _ in ec]),
            )
            m_dfs[name] = compute_monthly_breakdown(s, results[name]["trades_list"])

        monthly_cols = {f"{name} %": m_dfs[name]["Return %"] for name in strat_names}
        curves = {name: results[name]["equity_curve"] for name in strat_names}
        all_trades = [t for name in strat_names for t in results[name]["trades_list"]]
        port_eq_res = combine_equity_curves(
            curves, {name: 1.0 / len(strat_names) for name in strat_names}
        )
        m_port_eq = compute_monthly_breakdown(port_eq_res["equity_curve"], all_trades)
        port_add_res = combine_equity_curves(
            curves, {name: 1.0 for name in strat_names}
        )
        m_port_add = compute_monthly_breakdown(port_add_res["equity_curve"], all_trades)
        monthly_cols["PORTFOLIO-EQ %"] = m_port_eq["Return %"]
        monthly_cols["PORTFOLIO-ADD %"] = m_port_add["Return %"]
        monthly_cols["Total Trades"] = m_port_eq["Trades"]

        monthly_matrix = pd.DataFrame(monthly_cols).fillna(0.0)
        if "Total Trades" in monthly_matrix.columns:
            monthly_matrix["Total Trades"] = monthly_matrix["Total Trades"].astype(int)

        m_out = Path("reports") / args.symbol / f"{prefix}_monthly_{start_lbl}_{end_lbl}.csv"
        monthly_matrix.to_csv(m_out, index_label="Month")

        print(f"\n=== Monthly Breakdown ({start_lbl} to {end_lbl}) ===")
        print(monthly_matrix.to_string())

        for col_lbl in ["PORTFOLIO-EQ %", "PORTFOLIO-ADD %"]:
            if col_lbl in monthly_matrix.columns:
                port_rets = monthly_matrix[col_lbl]
                pos_months = int((port_rets > 0).sum())
                tot_months = len(port_rets)
                best_m = float(port_rets.max()) if tot_months > 0 else 0.0
                worst_m = float(port_rets.min()) if tot_months > 0 else 0.0
                print(
                    f"\n{col_lbl.replace(' %', '')} Summary: Positive Months: {pos_months}/{tot_months} | "
                    f"Best Month: {best_m:.2f}% | Worst Month: {worst_m:.2f}%"
                )

    if args.diagnostics:
        diag_frames = []
        for name in strat_names:
            d = compute_regime_diagnostics(
                results[name]["trades_list"],
                split_date=args.split_date,
                initial_cash=10_000.0,
            )
            d.insert(0, "Strategy", name)
            diag_frames.append(d)
        diag_df = pd.concat(diag_frames, ignore_index=True)
        d_out = Path("reports") / args.symbol / f"{prefix}_diagnostics_{start_lbl}_{end_lbl}.csv"
        diag_df.to_csv(d_out, index=False)
        print(f"\n=== Regime Diagnostics (Split: {args.split_date}) ===")
        print(diag_df.to_string(index=False))


    if args.combine:
        curves = {name: results[name]["equity_curve"] for name in strat_names}
        trades_by_strat = {name: results[name]["trades_list"] for name in strat_names}
        full_df, combos_df, corr_df = evaluate_portfolio_combos(
            curves=curves,
            trades_by_strat=trades_by_strat,
            strat_names=strat_names,
            weight_mode="equal",
        )
        _, add_combos_df, _ = evaluate_portfolio_combos(
            curves=curves,
            trades_by_strat=trades_by_strat,
            strat_names=strat_names,
            weight_mode="additive",
        )
        c_out = Path("reports") / args.symbol / f"{prefix}_combined_{start_lbl}_{end_lbl}.csv"
        full_df.to_csv(c_out, index=False)
        k_out = Path("reports") / args.symbol / f"{prefix}_combos_{start_lbl}_{end_lbl}.csv"
        combos_df.to_csv(k_out, index=False)
        ka_out = Path("reports") / args.symbol / f"{prefix}_combos_additive_{start_lbl}_{end_lbl}.csv"
        add_combos_df.to_csv(ka_out, index=False)

        print(f"\n=== Combined All-{len(strat_names)} Portfolio ({start_lbl} to {end_lbl}) ===")
        print(full_df.to_string(index=False))

        print(f"\n=== Top 15 Equal-Weight Combos Ranked by Calmar (1% Total Risk) ===")
        print(combos_df.head(15).to_string(index=False))

        print(f"\n=== Top 15 Additive Combos Ranked by Calmar (1.0x Per Bot, Apples-to-Apples vs ALL-{len(strat_names)} Additive) ===")
        print(add_combos_df.head(15).to_string(index=False))

        if not combos_df.empty:
            best_combo_str = str(combos_df.iloc[0]["Combo"])
            best_members = [m.strip() for m in best_combo_str.split("+")]
            best_add = combine_equity_curves(
                {m: curves[m] for m in best_members},
                {m: 1.0 for m in best_members},
            )
            best_add_ret = float(best_add["return_pct"])
            best_add_dd = float(best_add["max_dd"])
            print(
                f"\nBest Combo (Additive 1.0x each): {best_combo_str} -> "
                f"Return: {best_add_ret:.2f}% | Max DD: {best_add_dd:.2f}% | "
                f"Calmar: {best_add['calmar']:.2f} | Sharpe: {best_add['sharpe']:.2f}"
            )

        print(f"\n=== Daily Return Correlation Matrix ===")
        print(corr_df.round(3).to_string())


if __name__ == "__main__":
    main()
