"""Phase 1: Pure GK XAUUSD Sniper Adaptive multi-timeframe sweep & verification chart."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos.gk_xauusd_sniper import GKXauusdSniperState, GKSniperBarResult
from backtest.data import stream_ticks_to_ohlc

TIMEFRAMES: list[tuple[str, int]] = [
    ("5m", 5),
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
]

DATA_DIR = Path("data/xauusd")
REPORT_PATH = Path("reports/gk_phase1_verification.html")


def _load_ohlc(csv_paths: list[Path], tf_minutes: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in sorted(csv_paths):
        df = stream_ticks_to_ohlc(p, timeframe_minutes=tf_minutes)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    combined = pd.concat(frames)
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def simulate_pure_gk(
    df: pd.DataFrame,
    tp_move: float = 11.0,
    risk_pct: float = 1.0,
    commission_per_unit: float = 0.35,
    initial_cash: float = 10000.0,
) -> dict[str, Any]:
    """Run strictly causal bar-by-bar simulation of pure GK XAUUSD Sniper."""
    algo = GKXauusdSniperState(tp_move=tp_move)
    results: list[GKSniperBarResult] = []
    trades: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    cash = initial_cash
    pos_dir = 0  # 1 long, -1 short, 0 flat
    pos_units = 0.0
    entry_price = 0.0
    entry_dt: pd.Timestamp | None = None

    for dt, row in df.iterrows():
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row.get("volume", 1.0))

        res = algo.update(dt, o, h, l, c, v)
        results.append(res)

        # 1. Check TP exit on current bar if in position
        if pos_dir == 1 and res.buy_tp:
            exit_p = entry_price + tp_move
            pnl = (exit_p - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
            cash += pnl
            trades.append(
                {
                    "dir": "LONG",
                    "entry_dt": entry_dt,
                    "entry_price": entry_price,
                    "exit_dt": dt,
                    "exit_price": exit_p,
                    "reason": "TP",
                    "pnl": pnl,
                }
            )
            pos_dir = 0
        elif pos_dir == -1 and res.sell_tp:
            exit_p = entry_price - tp_move
            pnl = (entry_price - exit_p) * pos_units - 2.0 * commission_per_unit * pos_units
            cash += pnl
            trades.append(
                {
                    "dir": "SHORT",
                    "entry_dt": entry_dt,
                    "entry_price": entry_price,
                    "exit_dt": dt,
                    "exit_price": exit_p,
                    "reason": "TP",
                    "pnl": pnl,
                }
            )
            pos_dir = 0

        # 2. Check opposite signal flip or new entry at bar close
        if res.final_buy:
            if pos_dir == -1:
                pnl = (entry_price - c) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append(
                    {
                        "dir": "SHORT",
                        "entry_dt": entry_dt,
                        "entry_price": entry_price,
                        "exit_dt": dt,
                        "exit_price": c,
                        "reason": "FLIP",
                        "pnl": pnl,
                    }
                )
                pos_dir = 0
            if pos_dir == 0:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * 0.95) / c)
                pos_dir = 1
                entry_price = c
                entry_dt = dt
        elif res.final_sell:
            if pos_dir == 1:
                pnl = (c - entry_price) * pos_units - 2.0 * commission_per_unit * pos_units
                cash += pnl
                trades.append(
                    {
                        "dir": "LONG",
                        "entry_dt": entry_dt,
                        "entry_price": entry_price,
                        "exit_dt": dt,
                        "exit_price": c,
                        "reason": "FLIP",
                        "pnl": pnl,
                    }
                )
                pos_dir = 0
            if pos_dir == 0:
                risk_dist = max(2.0 * res.atr, 1.0)
                pos_units = min((cash * (risk_pct / 100.0)) / risk_dist, (cash * 0.95) / c)
                pos_dir = -1
                entry_price = c
                entry_dt = dt

        # Mark-to-market equity
        unrealized = 0.0
        if pos_dir == 1:
            unrealized = (c - entry_price) * pos_units
        elif pos_dir == -1:
            unrealized = (entry_price - c) * pos_units
        equity_curve.append((dt, cash + unrealized))

    # Metrics
    eq_vals = np.array([v for _, v in equity_curve], dtype=float)
    return_pct = ((eq_vals[-1] - initial_cash) / initial_cash) * 100.0 if len(eq_vals) else 0.0
    peaks = np.maximum.accumulate(eq_vals) if len(eq_vals) else np.array([initial_cash])
    max_dd = float(np.max((peaks - eq_vals) / peaks * 100.0)) if len(eq_vals) else 0.0

    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)

    rets = np.diff(eq_vals) / eq_vals[:-1] if len(eq_vals) > 1 else np.array([])
    sharpe = (
        float(np.mean(rets) / np.std(rets) * math.sqrt(252 * 24))
        if len(rets) > 1 and np.std(rets) > 0
        else 0.0
    )

    return {
        "return_pct": return_pct,
        "trades_count": len(trades),
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "trades": trades,
        "results": results,
    }


def write_verification_chart(
    results: list[GKSniperBarResult],
    trades: list[dict[str, Any]],
    out_path: Path,
    tf_label: str = "15m",
    max_bars: int = 600,
) -> None:
    """Write standalone TradingView-style Lightweight Charts HTML for visual verification."""
    tail = results[-max_bars:]
    t_start = tail[0].dt
    candles_js = [
        {
            "time": int(r.dt.timestamp()),
            "open": round(r.open, 3),
            "high": round(r.high, 3),
            "low": round(r.low, 3),
            "close": round(r.close, 3),
        }
        for r in tail
    ]
    main_line_js = [
        {
            "time": int(r.dt.timestamp()),
            "value": round(r.main_line, 3),
            "color": "#00e676" if r.bull_trend else ("#ff5252" if r.bear_trend else "#ff9800"),
        }
        for r in tail
    ]
    markers_js = []
    for r in tail:
        ts = int(r.dt.timestamp())
        if r.final_buy:
            markers_js.append(
                {"time": ts, "position": "belowBar", "color": "#00c853", "shape": "arrowUp", "text": "GK BUY"}
            )
        if r.final_sell:
            markers_js.append(
                {"time": ts, "position": "aboveBar", "color": "#ff1744", "shape": "arrowDown", "text": "GK SELL"}
            )
        if r.buy_tp:
            markers_js.append(
                {"time": ts, "position": "aboveBar", "color": "#00e676", "shape": "circle", "text": "TP"}
            )
        if r.sell_tp:
            markers_js.append(
                {"time": ts, "position": "belowBar", "color": "#ff5252", "shape": "circle", "text": "TP"}
            )

    for tr in trades:
        if tr["entry_dt"] >= t_start:
            markers_js.append(
                {
                    "time": int(tr["entry_dt"].timestamp()),
                    "position": "belowBar" if tr["dir"] == "LONG" else "aboveBar",
                    "color": "#2979ff",
                    "shape": "square",
                    "text": f"OPEN {tr['dir']} @{tr['entry_price']:.2f}",
                }
            )
        if tr["exit_dt"] >= t_start:
            markers_js.append(
                {
                    "time": int(tr["exit_dt"].timestamp()),
                    "position": "aboveBar" if tr["dir"] == "LONG" else "belowBar",
                    "color": "#ffd600",
                    "shape": "square",
                    "text": f"CLOSE {tr['reason']} @{tr['exit_price']:.2f}",
                }
            )
    markers_js.sort(key=lambda m: m["time"])

    import json

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>GK XAUUSD Sniper ({tf_label}) — Phase 1 Verification</title>
  <script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    body {{ margin: 0; background: #131722; color: #d1d4dc; font-family: -apple-system, sans-serif; }}
    .header {{ padding: 12px 18px; background: #1e222d; border-bottom: 1px solid #2a2e39; display: flex; justify-content: space-between; }}
    #chart {{ width: 100vw; height: calc(100vh - 48px); }}
  </style>
</head>
<body>
  <div class="header">
    <div><strong>GK XAUUSD Sniper Adaptive ({tf_label})</strong> — Algo Signals (GK BUY/SELL, TP) vs Executed Trades (OPEN/CLOSE)</div>
    <div>Last {len(tail)} bars</div>
  </div>
  <div id="chart"></div>
  <script>
    const chart = LightweightCharts.createChart(document.getElementById('chart'), {{
      layout: {{ background: {{ color: '#131722' }}, textColor: '#d1d4dc' }},
      grid: {{ vertLines: {{ color: '#1e222d' }}, horzLines: {{ color: '#1e222d' }} }},
      timeScale: {{ timeVisible: true, secondsVisible: false }},
    }});
    const candles = chart.addCandlestickSeries();
    candles.setData({json.dumps(candles_js)});
    const mainLine = chart.addLineSeries({{ lineWidth: 3 }});
    mainLine.setData({json.dumps(main_line_js)});
    candles.setMarkers({json.dumps(markers_js)});
    chart.timeScale().fitContent();
  </script>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    csvs = sorted(DATA_DIR.glob("xauusd-tick-2025-0[1-3].csv"))
    if not csvs:
        csvs = sorted(DATA_DIR.glob("xauusd-tick-*.csv"))[:3]
    print(f"Phase 1 Pure GK Sweep on {len(csvs)} tick files: {[c.name for c in csvs]}")
    print("-" * 76)
    print(f"{'TF':<6} {'Return %':>10} {'Trades':>8} {'Win %':>8} {'PF':>8} {'MaxDD %':>9} {'Sharpe':>8}")
    print("-" * 76)

    m15_out = None
    for label, mins in TIMEFRAMES:
        df = _load_ohlc(csvs, mins)
        res = simulate_pure_gk(df, tp_move=11.0, risk_pct=1.0, commission_per_unit=0.35, initial_cash=10000.0)
        print(
            f"{label:<6} {res['return_pct']:>10.2f} {res['trades_count']:>8d} "
            f"{res['win_rate']:>8.2f} {res['pf']:>8.2f} {res['max_dd']:>9.2f} {res['sharpe']:>8.2f}"
        )
        if label == "15m":
            m15_out = res

    if m15_out is not None:
        write_verification_chart(m15_out["results"], m15_out["trades"], REPORT_PATH, tf_label="15m")
        print(f"\nVerification chart written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
