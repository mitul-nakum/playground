"""Parameter sensitivity, slippage stress test, and visual/ledger export for botrend_mtf."""

from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Any

import backtrader as bt
import pandas as pd
import plotly.graph_objects as go

from ablation_runner import format_quarterly_table
from backtest.data import stream_ticks_to_ohlc
from backtest.runner import RenkoMtrendStrategy


def load_continuous_ohlc(
    data_glob: str = "data/btcusd-tick-2026-*.csv",
    timeframe_minutes: int = 30,
) -> pd.DataFrame:
    """Concatenate all monthly tick CSVs into one sorted, deduplicated OHLC DataFrame."""
    files = sorted(glob.glob(data_glob))
    if not files:
        raise FileNotFoundError(f"No data files matched {data_glob}")
    dfs = [stream_ticks_to_ohlc(f, timeframe_minutes=timeframe_minutes) for f in files]
    full_df = pd.concat(dfs).sort_index()
    full_df = full_df[~full_df.index.duplicated(keep="first")]
    return full_df


def run_continuous_backtest(
    df: pd.DataFrame,
    initial_cash: float,
    fee_per_btc: float,
    risk_pct: float,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Run a single continuous Backtrader Cerebro instance over the full DataFrame."""
    c = bt.Cerebro()
    c.broker.setcash(initial_cash)
    c.broker.setcommission(commission=fee_per_btc, commtype=bt.CommInfoBase.COMM_FIXED)
    c.adddata(bt.feeds.PandasData(dataname=df))
    c.addstrategy(RenkoMtrendStrategy, risk_pct=risk_pct, **kwargs)
    strat = c.run()[0]
    cash = float(c.broker.getvalue())
    return {
        "cash": cash,
        "equity_curve": strat.equity_curve,
        "trades_log": strat.trades_log,
        "closed": [t for t in strat.trades_log if t["pnl"] is not None],
        "results": strat.results,
        "bias_history": strat.mtf_bias_history,
    }


def evaluate_robustness(rows: list[dict[str, Any]]) -> bool:
    """Return True if PF >= 1.50 across all neighborhood tests and >= 1.30 at 2x friction."""
    for r in rows:
        if r.get("is_2x_fee", False):
            if r["PF"] < 1.30:
                return False
        else:
            if r["PF"] < 1.50:
                return False
    return True


def export_winning_trades_csv(
    trades_log: list[dict[str, Any]],
    out_path: Path | str = "winning_trades.csv",
    initial_equity: float = 10_000.0,
) -> None:
    """Pair open/close trade events and export winning_trades.csv with exit_reason."""
    opens_by_id: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    running_eq = initial_equity

    for ev in trades_log:
        tid = int(ev["id"])
        if ev["pnl"] is None:
            opens_by_id[tid] = ev
        else:
            op = opens_by_id.pop(tid, None)
            if op is None:
                continue
            pnl = float(ev["pnl"])
            pnl_pct = (pnl / running_eq * 100.0) if running_eq > 0 else 0.0
            running_eq += pnl
            records.append(
                {
                    "trade_id": tid,
                    "side": ev["side"],
                    "entry_time": op["dt"],
                    "entry_price": op["price"],
                    "exit_time": ev["dt"],
                    "exit_price": ev["price"],
                    "net_pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 4),
                    "exit_reason": ev.get("exit_reason", "other"),
                }
            )

    pd.DataFrame(records).to_csv(out_path, index=False)


def export_winning_chart_html(
    results: list[Any],
    bias_series: list[int],
    trades_log: list[dict[str, Any]],
    out_path: Path | str = "winning_strategy_chart.html",
) -> None:
    """Generate TradingView-style Plotly dark-theme HTML chart with Renko, Tsl/Tsl2, 1H bias, and trades."""
    # Exclude warmup bars where icloseprice == 0 or oprice == 0
    valid = [
        (r, b)
        for r, b in zip(results, bias_series)
        if r.icloseprice > 0 and r.oprice > 0
    ]
    dts = [r.datetime for r, _ in valid]
    clean_bias = [b for _, b in valid]
    tsl = [r.tsl if r.tsl and r.tsl > 0 else None for r, _ in valid]
    tsl2 = [r.tsl2 if r.tsl2 and r.tsl2 > 0 else None for r, _ in valid]

    fig = go.Figure()

    # 1H Bias background tint (green/red)
    if dts and clean_bias:
        cur_bias = clean_bias[0]
        start_dt = dts[0]
        for i in range(1, len(dts)):
            if clean_bias[i] != cur_bias or i == len(dts) - 1:
                color = "rgba(0, 200, 83, 0.07)" if cur_bias == 1 else "rgba(255, 82, 82, 0.07)"
                fig.add_vrect(x0=start_dt, x1=dts[i], fillcolor=color, line_width=0, layer="below")
                cur_bias = clean_bias[i]
                start_dt = dts[i]

    # Renko candles
    fig.add_trace(
        go.Candlestick(
            x=dts,
            open=[r.oprice for r, _ in valid],
            high=[max(r.oprice, r.icloseprice) for r, _ in valid],
            low=[min(r.oprice, r.icloseprice) for r, _ in valid],
            close=[r.icloseprice for r, _ in valid],
            name="Renko Bricks",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        )
    )

    # Tsl / Tsl2 shaded trend zone (break cleanly on None)
    fig.add_trace(
        go.Scatter(
            x=dts, y=tsl2, mode="lines", line=dict(width=0),
            connectgaps=False, showlegend=False, hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dts,
            y=tsl,
            mode="lines",
            name="Tsl / Tsl2 Zone",
            line=dict(color="#ffa726", width=1.5),
            connectgaps=False,
            fill="tonexty",
            fillcolor="rgba(255, 167, 38, 0.15)",
        )
    )

    # Trade markers and connector lines
    opens_by_id: dict[int, dict[str, Any]] = {}
    buy_x, buy_y, sell_x, sell_y = [], [], [], []
    for ev in trades_log:
        if ev["pnl"] is None:
            opens_by_id[int(ev["id"])] = ev
            if ev["side"] == "buy":
                buy_x.append(ev["dt"])
                buy_y.append(ev["price"])
            else:
                sell_x.append(ev["dt"])
                sell_y.append(ev["price"])
        else:
            op = opens_by_id.get(int(ev["id"]))
            if op is not None:
                c_line = "#00e676" if float(ev["pnl"]) > 0 else "#ff5252"
                fig.add_trace(
                    go.Scatter(
                        x=[op["dt"], ev["dt"]],
                        y=[op["price"], ev["price"]],
                        mode="lines",
                        line=dict(color=c_line, width=1.5, dash="dot"),
                        showlegend=False,
                    )
                )

    if buy_x:
        fig.add_trace(
            go.Scatter(
                x=buy_x, y=buy_y, mode="markers", name="Buy",
                marker=dict(symbol="triangle-up", size=10, color="#00e676"),
            )
        )
    if sell_x:
        fig.add_trace(
            go.Scatter(
                x=sell_x, y=sell_y, mode="markers", name="Sell",
                marker=dict(symbol="triangle-down", size=10, color="#ff5252"),
            )
        )

    fig.update_layout(
        title="Winning Strategy: botrend + MTF 1H ER + 1H Bias (12-Month BTCUSD)",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=800,
    )
    fig.write_html(str(out_path))


def run_stress_test(
    data_glob: str = "data/btcusd-tick-2026-*.csv",
    timeframe_minutes: int = 30,
    initial_cash: float = 10_000.0,
    risk_pct: float = 1.0,
) -> tuple[list[dict[str, Any]], bool]:
    full_df = load_continuous_ohlc(data_glob, timeframe_minutes=timeframe_minutes)

    base_kwargs = dict(
        breakout_length=2,
        require_mtrend=True,
        require_waitit_zero=True,
        stop_mode="tsl",
        hard_stop_boxes=3.0,
        sideways_mode="off",
        sideways_threshold=55,
        exit_on_waitit=True,
        veto_sideways_entries=False,
        entry_mode="botrend_mtf",
        mtf_mode="htf_er_bias",
        htf_minutes=60,
        min_box_pct=0.006,
        er_threshold=0.28,
    )

    grid = [
        ("Baseline Winner (0.006 / 0.28 / $30)", {**base_kwargs}, 30.0, False),
        ("min_box_pct = 0.005", {**base_kwargs, "min_box_pct": 0.005}, 30.0, False),
        ("min_box_pct = 0.007", {**base_kwargs, "min_box_pct": 0.007}, 30.0, False),
        ("er_threshold = 0.24", {**base_kwargs, "er_threshold": 0.24}, 30.0, False),
        ("er_threshold = 0.32", {**base_kwargs, "er_threshold": 0.32}, 30.0, False),
        ("Fee Stress = $45/BTC", {**base_kwargs}, 45.0, False),
        ("Fee Stress = $60/BTC (2x)", {**base_kwargs}, 60.0, True),
    ]

    rows: list[dict[str, Any]] = []
    for name, kwargs, fee, is_2x in grid:
        res = run_continuous_backtest(
            full_df,
            initial_cash=initial_cash,
            fee_per_btc=fee,
            risk_pct=risk_pct,
            kwargs=kwargs,
        )
        cash = res["cash"]
        all_eq = res["equity_curve"]
        all_trades = res["trades_log"]
        all_closed = res["closed"]

        if name.startswith("Baseline Winner"):
            export_winning_trades_csv(all_trades, "winning_trades.csv", initial_equity=initial_cash)
            export_winning_chart_html(
                res["results"], res["bias_history"], all_trades, "winning_strategy_chart.html"
            )

        wins = [t["pnl"] for t in all_closed if t["pnl"] > 0]
        losses = [t["pnl"] for t in all_closed if t["pnl"] <= 0]
        pf = (sum(wins) / abs(sum(losses))) if losses else float("inf")
        wr = (len(wins) / len(all_closed) * 100.0) if all_closed else 0.0
        eq = pd.Series([v for _, v in all_eq], index=[dt for dt, _ in all_eq])
        peak = eq.cummax()
        max_dd = float(((peak - eq) / peak * 100.0).max()) if len(eq) else 0.0
        daily_ret = eq.resample("1D").last().pct_change().dropna()
        sharpe = (
            float(daily_ret.mean() / daily_ret.std() * math.sqrt(365))
            if len(daily_ret) > 1 and daily_ret.std() > 0
            else 0.0
        )

        rows.append(
            {
                "Test Case": name,
                "Return %": (cash / initial_cash - 1.0) * 100.0,
                "Trades": len(all_closed),
                "Win Rate %": wr,
                "PF": pf,
                "Max DD %": max_dd,
                "Sharpe": sharpe,
                "is_2x_fee": is_2x,
                "Config": name,
                "_eq": eq,
                "_closed": all_closed,
            }
        )

    robust = evaluate_robustness(rows)
    return rows, robust


def format_stress_table(rows: list[dict[str, Any]], robust: bool) -> str:
    header = (
        f"{'Test Case':38s} | {'Return %':>8s} | {'Trades':>6s} | "
        f"{'Win Rate %':>10s} | {'PF':>5s} | {'Max DD %':>8s} | {'Sharpe':>6s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r['Test Case']:38s} | {r['Return %']:+7.2f}% | {r['Trades']:6d} | "
            f"{r['Win Rate %']:9.2f}% | {r['PF']:5.2f} | {r['Max DD %']:7.2f}% | {r['Sharpe']:6.2f}"
        )
    lines.append(sep)
    lines.append(f"ROBUSTNESS STATUS: {'ROBUST (PASS)' if robust else 'FAIL'}")
    return "\n".join(lines)


def run_timeframe_comparison(
    data_glob: str = "data/btcusd-tick-2026-*.csv",
    initial_cash: float = 10_000.0,
    risk_pct: float = 1.0,
) -> list[dict[str, Any]]:
    df_30m = load_continuous_ohlc(data_glob, timeframe_minutes=30)
    df_15m = load_continuous_ohlc(data_glob, timeframe_minutes=15)

    base_kwargs = dict(
        breakout_length=2,
        require_mtrend=True,
        require_waitit_zero=True,
        stop_mode="tsl",
        hard_stop_boxes=3.0,
        sideways_mode="off",
        sideways_threshold=55,
        exit_on_waitit=True,
        veto_sideways_entries=False,
        entry_mode="botrend_mtf",
        mtf_mode="htf_er_bias",
        htf_minutes=60,
        er_threshold=0.28,
    )

    configs = [
        ("30m + 1H ER/Bias (min_box_pct=0.006)", df_30m, {**base_kwargs, "min_box_pct": 0.006}, 30.0, False),
        ("15m + 1H ER/Bias (min_box_pct=0.006)", df_15m, {**base_kwargs, "min_box_pct": 0.006}, 30.0, True),
        ("15m + 1H ER/Bias (min_box_pct=0.005)", df_15m, {**base_kwargs, "min_box_pct": 0.005}, 30.0, True),
        ("15m + 1H ER/Bias (0.006, $60/BTC 2x)", df_15m, {**base_kwargs, "min_box_pct": 0.006}, 60.0, True),
    ]

    rows: list[dict[str, Any]] = []
    for name, df, kwargs, fee, is_15m in configs:
        res = run_continuous_backtest(
            df, initial_cash=initial_cash, fee_per_btc=fee, risk_pct=risk_pct, kwargs=kwargs
        )
        cash = res["cash"]
        all_closed = res["closed"]
        wins = [t["pnl"] for t in all_closed if t["pnl"] > 0]
        losses = [t["pnl"] for t in all_closed if t["pnl"] <= 0]
        pf = (sum(wins) / abs(sum(losses))) if losses else float("inf")
        wr = (len(wins) / len(all_closed) * 100.0) if all_closed else 0.0
        eq = pd.Series([v for _, v in res["equity_curve"]], index=[dt for dt, _ in res["equity_curve"]])
        peak = eq.cummax()
        max_dd = float(((peak - eq) / peak * 100.0).max()) if len(eq) else 0.0
        daily_ret = eq.resample("1D").last().pct_change().dropna()
        sharpe = (
            float(daily_ret.mean() / daily_ret.std() * math.sqrt(365))
            if len(daily_ret) > 1 and daily_ret.std() > 0
            else 0.0
        )
        rows.append(
            {
                "Config": name,
                "Return %": (cash / initial_cash - 1.0) * 100.0,
                "Trades": len(all_closed),
                "Win Rate %": wr,
                "PF": pf,
                "Max DD %": max_dd,
                "Sharpe": sharpe,
                "is_15m": is_15m,
                "_eq": eq,
                "_closed": all_closed,
            }
        )
    return rows


def format_timeframe_table(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'Config':38s} | {'Return %':>8s} | {'Trades':>6s} | "
        f"{'Win Rate %':>10s} | {'PF':>5s} | {'Max DD %':>8s} | {'Sharpe':>6s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r['Config']:38s} | {r['Return %']:+7.2f}% | {r['Trades']:6d} | "
            f"{r['Win Rate %']:9.2f}% | {r['PF']:5.2f} | {r['Max DD %']:7.2f}% | {r['Sharpe']:6.2f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    tf_rows = run_timeframe_comparison()
    print(format_timeframe_table(tf_rows))
    for r in tf_rows:
        if r.get("is_15m") and r["Trades"] >= 90 and r["PF"] >= 1.80:
            print(format_quarterly_table(r))
