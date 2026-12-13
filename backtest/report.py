"""Interactive HTML report generation for Backtrader simulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DEFAULT_REPORT_PATH = Path("reports") / "renko_backtest.html"


def generate_html_report(
    results: list[Any],
    trades_log: list[dict],
    equity_curve: list[tuple[pd.Timestamp, float]],
    output_path: str | Path = DEFAULT_REPORT_PATH,
    title: str = "Renko + Main Trend (mtrend) Backtrader Simulation",
) -> Path:
    """Generate a TradingView-style dark-theme interactive HTML chart."""
    df = pd.DataFrame([r.__dict__ for r in results])
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22],
        subplot_titles=("Renko Chart + Main Trend (mtrend) & Trades", "Portfolio Equity (USD)"),
    )

    # 1. Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=df["datetime"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            opacity=0.65,
        ),
        row=1,
        col=1,
    )

    # 2. Renko Area (Blue for trend==1, Red for trend==-1)
    if "trend" in df and "icloseprice" in df:
        valid_iclose = df["icloseprice"].where(df["icloseprice"] > 0)
        up_mask = df["trend"] == 1
        dn_mask = df["trend"] == -1
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=valid_iclose.where(up_mask),
                mode="lines",
                line=dict(color="#2196f3", width=1),
                name="Renko Up",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=valid_iclose.where(dn_mask),
                mode="lines",
                line=dict(color="#f44336", width=1),
                name="Renko Down",
            ),
            row=1,
            col=1,
        )

    # 2b. Renko Breakout Line (boline: lime when botrend==1, red when botrend==-1)
    if "boline" in df and "botrend" in df:
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df["boline"].where(df["botrend"] == 1),
                mode="lines",
                line=dict(color="#00ff00", width=3),
                name="Renko Breakout Up (boline)",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df["boline"].where(df["botrend"] == -1),
                mode="lines",
                line=dict(color="#ff1744", width=3),
                name="Renko Breakout Down (boline)",
            ),
            row=1,
            col=1,
        )

    # 3. Main Trend (Tsl)
    if "tsl" in df and "mtrend" in df:
        tsl_valid = df["tsl"] > 0
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df["tsl"].where(tsl_valid & (df["mtrend"] == 1)),
                mode="lines",
                line=dict(color="#00e676", width=2.5),
                name="mtrend Up (Tsl)",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["datetime"],
                y=df["tsl"].where(tsl_valid & (df["mtrend"] == -1)),
                mode="lines",
                line=dict(color="#ff5252", width=2.5),
                name="mtrend Down (Tsl)",
            ),
            row=1,
            col=1,
        )

    # 4. Trade Markers
    if trades_log:
        tdf = pd.DataFrame(trades_log)
        opens = tdf[tdf["pnl"].isna()]
        closes = tdf[tdf["pnl"].notna()]
        fig.add_trace(
            go.Scatter(
                x=opens["dt"],
                y=opens["price"],
                mode="markers+text",
                text=opens["action"],
                textposition="bottom center",
                marker=dict(symbol="triangle-up", size=11, color="#00e676"),
                name="Open Trades",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=closes["dt"],
                y=closes["price"],
                mode="markers+text",
                text=[f"{r['action']} ({r['pnl']:+.2f})" for _, r in closes.iterrows()],
                textposition="top center",
                marker=dict(symbol="triangle-down", size=11, color="#ffab00"),
                name="Close Trades",
            ),
            row=1,
            col=1,
        )

    # 5. Equity Curve
    if equity_curve:
        eq_dt, eq_val = zip(*equity_curve)
        fig.add_trace(
            go.Scatter(x=list(eq_dt), y=list(eq_val), mode="lines", line=dict(color="#29b6f6", width=2), name="Equity"),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        xaxis_rangeslider_visible=False,
        height=850,
        title=title,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out))
    return out
