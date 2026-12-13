"""Memory-safe, chunked raw-tick Bid/Ask replay engine."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from algos import get_algo
from algos.chop_indicators import CausalChopZone, CausalTTMSqueeze


class CausalEMA:
    """Strictly causal Exponential Moving Average."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._ema: Optional[float] = None
        self._count = 0

    def update(self, value: float) -> Optional[float]:
        self._count += 1
        v = float(value)
        if self._ema is None:
            self._ema = v
        else:
            self._ema = self.alpha * v + (1.0 - self.alpha) * self._ema
        if self._count < self.period:
            return None
        return self._ema


class TickReplayEngine:
    """Single-strategy execution engine filling at real Bid/Ask on triggering tick."""

    def __init__(self, initial_cash: float = 10_000.0, slippage: float = 0.0) -> None:
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.slippage = float(slippage)
        self.pos_dir: Optional[str] = None
        self.pos_size: float = 0.0
        self.pos_entry_price: float = 0.0
        self.pos_entry_dt: Optional[pd.Timestamp] = None
        self.pos_entry_spread: float = 0.0
        self.trades: list[dict[str, Any]] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []

    def mark_to_market(self, dt: pd.Timestamp, bid: float, ask: float) -> float:
        if self.pos_dir == "LONG":
            eq = self.cash + self.pos_size * (bid - self.pos_entry_price)
        elif self.pos_dir == "SHORT":
            eq = self.cash + self.pos_size * (self.pos_entry_price - ask)
        else:
            eq = self.cash
        self.equity_curve.append((dt, eq))
        return eq

    def open_position(
        self, direction: str, size: float, bid: float, ask: float, dt: pd.Timestamp
    ) -> None:
        if size <= 0:
            return
        fill = (ask + self.slippage) if direction == "LONG" else (bid - self.slippage)
        self.pos_dir = direction
        self.pos_size = float(size)
        self.pos_entry_price = float(fill)
        self.pos_entry_dt = dt
        self.pos_entry_spread = max(0.0, float(ask - bid))

    def close_position(
        self, bid: float, ask: float, dt: pd.Timestamp, reason: str = "flip"
    ) -> None:
        if self.pos_dir is None:
            return
        if self.pos_dir == "LONG":
            fill = bid - self.slippage
            pnl = self.pos_size * (fill - self.pos_entry_price)
        else:
            fill = ask + self.slippage
            pnl = self.pos_size * (self.pos_entry_price - fill)

        self.cash += pnl
        exit_spread = max(0.0, float(ask - bid))
        self.trades.append(
            {
                "direction": self.pos_dir,
                "entry_dt": self.pos_entry_dt,
                "exit_dt": dt,
                "entry_price": self.pos_entry_price,
                "exit_price": fill,
                "pnl": pnl,
                "spread_cost": 0.5 * (self.pos_entry_spread + exit_spread),
                "exit_reason": reason,
            }
        )
        self.pos_dir = None
        self.pos_size = 0.0
        self.pos_entry_price = 0.0
        self.pos_entry_dt = None
        self.pos_entry_spread = 0.0


def _compute_order_size(equity: float, close_p: float, box: float, risk_pct: float = 1.0) -> float:
    if equity <= 0 or close_p <= 0:
        return 0.0
    risk_amount = equity * (risk_pct / 100.0)
    stop_dist = max(2.0 * float(box), 1e-6)
    raw_size = risk_amount / stop_dist
    max_affordable = (equity * 0.95) / float(close_p)
    return round(min(raw_size, max_affordable), 6)


def _summarize_engine(engine: TickReplayEngine) -> dict[str, Any]:
    if not engine.equity_curve:
        return {
            "return_pct": 0.0,
            "trades": 0,
            "win_rate": 0.0,
            "pf": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
            "avg_spread": 0.0,
        }
    eq_vals = np.array([v for _, v in engine.equity_curve], dtype=float)
    start_eq = engine.initial_cash
    end_eq = eq_vals[-1]
    return_pct = ((end_eq - start_eq) / start_eq) * 100.0

    peaks = np.maximum.accumulate(eq_vals)
    dd = np.where(peaks > 0, (peaks - eq_vals) / peaks * 100.0, 0.0)
    max_dd = float(np.max(dd))

    eq_s = pd.Series(eq_vals, index=pd.DatetimeIndex([dt for dt, _ in engine.equity_curve]))
    daily_rets = eq_s.resample("1D").last().dropna().pct_change().dropna()
    sharpe = (
        float((daily_rets.mean() / daily_rets.std(ddof=1)) * math.sqrt(252.0))
        if len(daily_rets) > 1 and daily_rets.std(ddof=1) > 0
        else 0.0
    )

    n = len(engine.trades)
    if n == 0:
        return {
            "return_pct": return_pct,
            "trades": 0,
            "win_rate": 0.0,
            "pf": 0.0,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "avg_spread": 0.0,
            "equity_curve": engine.equity_curve,
            "trades_list": engine.trades,
        }

    pnls = [t["pnl"] for t in engine.trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.99 if gp > 0 else 0.0)
    avg_spread = sum(t["spread_cost"] for t in engine.trades) / n

    return {
        "return_pct": return_pct,
        "trades": n,
        "win_rate": (len(wins) / n) * 100.0,
        "pf": pf,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "avg_spread": avg_spread,
        "equity_curve": engine.equity_curve,
        "trades_list": engine.trades,
    }


def compute_monthly_breakdown(
    equity_series: pd.Series,
    trades: list[dict[str, Any]],
) -> pd.DataFrame:
    """Compute monthly (YYYY-MM) Return %, Trades, Win Rate %, and Max DD %."""
    if equity_series.empty:
        return pd.DataFrame(columns=["Return %", "Trades", "Win Rate %", "Max DD %"])

    eq = equity_series.sort_index()
    months = eq.index.strftime("%Y-%m")
    unique_months = list(dict.fromkeys(months))

    rows: list[dict[str, Any]] = []
    prev_end_eq: Optional[float] = None
    for ym in unique_months:
        m_eq = eq[months == ym]
        start_eq = prev_end_eq if prev_end_eq is not None else float(m_eq.iloc[0])
        end_eq = float(m_eq.iloc[-1])
        prev_end_eq = end_eq

        ret_pct = ((end_eq - start_eq) / start_eq) * 100.0 if start_eq > 0 else 0.0
        peaks = m_eq.cummax()
        dd = ((peaks - m_eq) / peaks) * 100.0
        max_dd = float(dd.max()) if not dd.empty else 0.0

        m_trades = [
            t for t in trades if t.get("exit_dt") is not None and pd.Timestamp(t["exit_dt"]).strftime("%Y-%m") == ym
        ]
        n_tr = len(m_trades)
        wins = sum(1 for t in m_trades if float(t["pnl"]) > 0)
        wr = (wins / n_tr) * 100.0 if n_tr > 0 else 0.0

        rows.append(
            {
                "Month": ym,
                "Return %": round(ret_pct, 2),
                "Trades": int(n_tr),
                "Win Rate %": round(wr, 2),
                "Max DD %": round(max_dd, 2),
            }
        )

    df = pd.DataFrame(rows).set_index("Month")
    return df


def compute_regime_diagnostics(
    trades_list: list[dict[str, Any]],
    split_date: str = "2025-07-01",
    initial_cash: float = 10_000.0,
) -> pd.DataFrame:
    """Split closed trades into Pre-Split and Post-Split regimes and break down by ALL/LONG/SHORT."""
    split_ts = pd.Timestamp(split_date, tz="UTC")
    regimes = [
        ("Regime 1: Pre-Split", lambda t: pd.Timestamp(t["exit_dt"]) < split_ts),
        ("Regime 2: Post-Split", lambda t: pd.Timestamp(t["exit_dt"]) >= split_ts),
    ]
    sides = ["ALL", "LONG", "SHORT"]

    rows: list[dict[str, Any]] = []
    for reg_name, reg_pred in regimes:
        reg_trades = [t for t in trades_list if t.get("exit_dt") is not None and reg_pred(t)]
        for side in sides:
            sub = (
                reg_trades
                if side == "ALL"
                else [t for t in reg_trades if t.get("direction") == side]
            )
            n = len(sub)
            if n == 0:
                rows.append(
                    {
                        "Regime": reg_name,
                        "Side": side,
                        "Trades": 0,
                        "Total PnL %": 0.0,
                        "Win Rate %": 0.0,
                        "PF": 0.0,
                        "Avg Win %": 0.0,
                        "Avg Loss %": 0.0,
                        "Payoff Ratio": 0.0,
                    }
                )
                continue

            pnl_pcts = [(float(t["pnl"]) / initial_cash) * 100.0 for t in sub]
            wins = [p for p in pnl_pcts if p > 0]
            losses = [p for p in pnl_pcts if p < 0]

            total_pnl_pct = sum(pnl_pcts)
            win_rate = (len(wins) / n) * 100.0
            gp = sum(wins)
            gl = abs(sum(losses))
            pf = (gp / gl) if gl > 0 else (99.99 if gp > 0 else 0.0)
            avg_win = (sum(wins) / len(wins)) if wins else 0.0
            avg_loss = (sum(losses) / len(losses)) if losses else 0.0
            payoff = (avg_win / abs(avg_loss)) if avg_loss < 0 else (99.99 if avg_win > 0 else 0.0)

            rows.append(
                {
                    "Regime": reg_name,
                    "Side": side,
                    "Trades": n,
                    "Total PnL %": round(total_pnl_pct, 2),
                    "Win Rate %": round(win_rate, 2),
                    "PF": round(pf, 2),
                    "Avg Win %": round(avg_win, 2),
                    "Avg Loss %": round(avg_loss, 2),
                    "Payoff Ratio": round(payoff, 2),
                }
            )

    return pd.DataFrame(rows)


def _make_renko_algo():
    return get_algo(
        "renko_mtrend",
        mode="ATR",
        modevalue=14,
        boxsize=10.0,
        source="hl",
        tremalen=34,
        barcountwhip=3,
        thsreversal=3.0,
        thsreversal2=1.5,
        breakout_length=1,
        min_box_pct=0.0,
    )


def replay_ticks_from_csv(
    csv_paths: Iterable[str | Path],
    start: Optional[str] = None,
    end: Optional[str] = None,
    initial_cash: float = 10_000.0,
    slippage: float = 0.0,
    chunksize: int = 500_000,
    h2_macro: bool = False,
) -> dict[str, dict[str, Any]]:
    """Stream raw ticks in chunks, build bars, and replay strategies."""
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000) if start else None
    end_ms = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000) if end else None

    # Algos
    algo_h4 = _make_renko_algo()
    sq_h4 = CausalTTMSqueeze(length=20, bb_mult=2.0, kc_mult=1.5)
    algo_h2 = _make_renko_algo()
    cz_h2 = CausalChopZone(ema_period=34, range_period=30)
    algo_h1 = _make_renko_algo()
    algo_m30 = _make_renko_algo()
    cz_m30 = CausalChopZone(ema_period=34, range_period=30)

    ema50_1d = CausalEMA(50)
    ema200_1d = CausalEMA(200)
    ema50_bias: int = 0
    ema200_bias: int = 0

    # Execution engines
    eng_h4_v8 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h1_mtf = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_m30_v9 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)

    eng_h1_h2 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h1_h2_e50 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h1_h2_e200 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h2_v9 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h2_v9_e50 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)
    eng_h1_h4_e50 = TickReplayEngine(initial_cash=initial_cash, slippage=slippage)

    # Bar accumulators
    tfs = (30, 60, 120, 240, 1440) if h2_macro else (30, 60, 240)
    tf_ms_map = {tf: tf * 60_000 for tf in tfs}
    cur_bucket: dict[int, Optional[int]] = {tf: None for tf in tfs}
    ohlc: dict[int, list[float]] = {tf: [0.0, 0.0, 0.0, 0.0] for tf in tfs}

    htf_botrend: int = 0
    h2_botrend: int = 0

    for path in sorted(Path(p) for p in csv_paths):
        for chunk in pd.read_csv(path, chunksize=chunksize):
            cols = set(chunk.columns)
            ts_col = "timestamp"
            bid_col = "bidPrice" if "bidPrice" in cols else "bid"
            ask_col = "askPrice" if "askPrice" in cols else "ask"

            ts_arr = chunk[ts_col].to_numpy(dtype=np.int64)
            if start_ms is not None or end_ms is not None:
                mask = np.ones(len(ts_arr), dtype=bool)
                if start_ms is not None:
                    mask &= ts_arr >= start_ms
                if end_ms is not None:
                    mask &= ts_arr < end_ms
                if not mask.any():
                    continue
                ts_arr = ts_arr[mask]
                bid_arr = chunk[bid_col].to_numpy(dtype=float)[mask]
                ask_arr = chunk[ask_col].to_numpy(dtype=float)[mask]
            else:
                bid_arr = chunk[bid_col].to_numpy(dtype=float)
                ask_arr = chunk[ask_col].to_numpy(dtype=float)

            for ts, bid, ask in zip(ts_arr, bid_arr, ask_arr):
                mid = 0.5 * (bid + ask)
                ts_int = int(ts)

                # Check bar closures in strictly descending order: 1440m -> 240m -> 120m -> 60m -> 30m
                closed_1440 = h2_macro and cur_bucket[1440] is not None and (ts_int // tf_ms_map[1440]) * tf_ms_map[1440] != cur_bucket[1440]
                closed_240 = cur_bucket[240] is not None and (ts_int // tf_ms_map[240]) * tf_ms_map[240] != cur_bucket[240]
                closed_120 = h2_macro and cur_bucket[120] is not None and (ts_int // tf_ms_map[120]) * tf_ms_map[120] != cur_bucket[120]
                closed_60 = cur_bucket[60] is not None and (ts_int // tf_ms_map[60]) * tf_ms_map[60] != cur_bucket[60]
                closed_30 = cur_bucket[30] is not None and (ts_int // tf_ms_map[30]) * tf_ms_map[30] != cur_bucket[30]

                if closed_1440:
                    _, _, _, c_1d = ohlc[1440]
                    e50 = ema50_1d.update(c_1d)
                    e200 = ema200_1d.update(c_1d)
                    ema50_bias = 0 if e50 is None else (1 if c_1d > e50 else (-1 if c_1d < e50 else 0))
                    ema200_bias = 0 if e200 is None else (1 if c_1d > e200 else (-1 if c_1d < e200 else 0))

                if closed_240:
                    dt_close = pd.to_datetime(cur_bucket[240] + tf_ms_map[240], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[240]
                    res_h4 = algo_h4.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    htf_botrend = int(res_h4.botrend)
                    sq_on = sq_h4.update(h, l, c)
                    sq_off = sq_on is False

                    eq = eng_h4_v8.mark_to_market(dt_close, bid, ask)
                    if eng_h4_v8.pos_dir == "LONG" and res_h4.botrend == -1:
                        eng_h4_v8.close_position(bid, ask, dt_close, "botrend_flip")
                        if res_h4.set_b == 1 and sq_off:
                            sz = _compute_order_size(eng_h4_v8.cash, c, res_h4.box)
                            eng_h4_v8.open_position("SHORT", sz, bid, ask, dt_close)
                    elif eng_h4_v8.pos_dir == "SHORT" and res_h4.botrend == 1:
                        eng_h4_v8.close_position(bid, ask, dt_close, "botrend_flip")
                        if res_h4.set_a == 1 and sq_off:
                            sz = _compute_order_size(eng_h4_v8.cash, c, res_h4.box)
                            eng_h4_v8.open_position("LONG", sz, bid, ask, dt_close)
                    elif eng_h4_v8.pos_dir is None and sq_off:
                        if res_h4.set_a == 1:
                            sz = _compute_order_size(eq, c, res_h4.box)
                            eng_h4_v8.open_position("LONG", sz, bid, ask, dt_close)
                        elif res_h4.set_b == 1:
                            sz = _compute_order_size(eq, c, res_h4.box)
                            eng_h4_v8.open_position("SHORT", sz, bid, ask, dt_close)

                if closed_120:
                    dt_close = pd.to_datetime(cur_bucket[120] + tf_ms_map[120], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[120]
                    res_h2 = algo_h2.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    h2_botrend = int(res_h2.botrend)
                    cz_h2_trend = cz_h2.update(h, l, c) is True

                    for eng, bias_req in ((eng_h2_v9, None), (eng_h2_v9_e50, ema50_bias)):
                        eq = eng.mark_to_market(dt_close, bid, ask)
                        if eng.pos_dir == "LONG" and res_h2.botrend == -1:
                            eng.close_position(bid, ask, dt_close, "botrend_flip")
                            if res_h2.set_b == 1 and cz_h2_trend and (bias_req is None or bias_req == -1):
                                sz = _compute_order_size(eng.cash, c, res_h2.box)
                                eng.open_position("SHORT", sz, bid, ask, dt_close)
                        elif eng.pos_dir == "SHORT" and res_h2.botrend == 1:
                            eng.close_position(bid, ask, dt_close, "botrend_flip")
                            if res_h2.set_a == 1 and cz_h2_trend and (bias_req is None or bias_req == 1):
                                sz = _compute_order_size(eng.cash, c, res_h2.box)
                                eng.open_position("LONG", sz, bid, ask, dt_close)
                        elif eng.pos_dir is None and cz_h2_trend:
                            if res_h2.set_a == 1 and (bias_req is None or bias_req == 1):
                                sz = _compute_order_size(eq, c, res_h2.box)
                                eng.open_position("LONG", sz, bid, ask, dt_close)
                            elif res_h2.set_b == 1 and (bias_req is None or bias_req == -1):
                                sz = _compute_order_size(eq, c, res_h2.box)
                                eng.open_position("SHORT", sz, bid, ask, dt_close)

                if closed_60:
                    dt_close = pd.to_datetime(cur_bucket[60] + tf_ms_map[60], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[60]
                    res_h1 = algo_h1.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    if h2_macro:
                        for eng, htf_b, bias_req in (
                            (eng_h1_h2, h2_botrend, None),
                            (eng_h1_h2_e50, h2_botrend, ema50_bias),
                            (eng_h1_h2_e200, h2_botrend, ema200_bias),
                            (eng_h1_h4_e50, htf_botrend, ema50_bias),
                        ):
                            eq = eng.mark_to_market(dt_close, bid, ask)
                            if eng.pos_dir == "LONG" and htf_b <= 0:
                                eng.close_position(bid, ask, dt_close, "exit_gate")
                            elif eng.pos_dir == "SHORT" and htf_b >= 0:
                                eng.close_position(bid, ask, dt_close, "exit_gate")
                            elif eng.pos_dir is None:
                                if res_h1.set_a == 1 and htf_b == 1 and (bias_req is None or bias_req == 1):
                                    sz = _compute_order_size(eq, c, res_h1.box)
                                    eng.open_position("LONG", sz, bid, ask, dt_close)
                                elif res_h1.set_b == 1 and htf_b == -1 and (bias_req is None or bias_req == -1):
                                    sz = _compute_order_size(eq, c, res_h1.box)
                                    eng.open_position("SHORT", sz, bid, ask, dt_close)
                    else:
                        eq = eng_h1_mtf.mark_to_market(dt_close, bid, ask)

                        if eng_h1_mtf.pos_dir == "LONG" and htf_botrend <= 0:
                            eng_h1_mtf.close_position(bid, ask, dt_close, "exit_gate")
                        elif eng_h1_mtf.pos_dir == "SHORT" and htf_botrend >= 0:
                            eng_h1_mtf.close_position(bid, ask, dt_close, "exit_gate")
                        elif eng_h1_mtf.pos_dir is None:
                            if res_h1.set_a == 1 and htf_botrend == 1:
                                sz = _compute_order_size(eq, c, res_h1.box)
                                eng_h1_mtf.open_position("LONG", sz, bid, ask, dt_close)
                            elif res_h1.set_b == 1 and htf_botrend == -1:
                                sz = _compute_order_size(eq, c, res_h1.box)
                                eng_h1_mtf.open_position("SHORT", sz, bid, ask, dt_close)

                if closed_30:
                    dt_close = pd.to_datetime(cur_bucket[30] + tf_ms_map[30], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[30]
                    res_m30 = algo_m30.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    cz_trend = cz_m30.update(h, l, c) is True
                    eq = eng_m30_v9.mark_to_market(dt_close, bid, ask)

                    if eng_m30_v9.pos_dir == "LONG" and res_m30.botrend == -1:
                        eng_m30_v9.close_position(bid, ask, dt_close, "botrend_flip")
                        if res_m30.set_b == 1 and cz_trend:
                            sz = _compute_order_size(eng_m30_v9.cash, c, res_m30.box)
                            eng_m30_v9.open_position("SHORT", sz, bid, ask, dt_close)
                    elif eng_m30_v9.pos_dir == "SHORT" and res_m30.botrend == 1:
                        eng_m30_v9.close_position(bid, ask, dt_close, "botrend_flip")
                        if res_m30.set_a == 1 and cz_trend:
                            sz = _compute_order_size(eng_m30_v9.cash, c, res_m30.box)
                            eng_m30_v9.open_position("LONG", sz, bid, ask, dt_close)
                    elif eng_m30_v9.pos_dir is None and cz_trend:
                        if res_m30.set_a == 1:
                            sz = _compute_order_size(eq, c, res_m30.box)
                            eng_m30_v9.open_position("LONG", sz, bid, ask, dt_close)
                        elif res_m30.set_b == 1:
                            sz = _compute_order_size(eq, c, res_m30.box)
                            eng_m30_v9.open_position("SHORT", sz, bid, ask, dt_close)

                # Update buckets with current tick
                for tf in tfs:
                    b = (ts_int // tf_ms_map[tf]) * tf_ms_map[tf]
                    if cur_bucket[tf] != b:
                        cur_bucket[tf] = b
                        ohlc[tf] = [mid, mid, mid, mid]
                    else:
                        if mid > ohlc[tf][1]:
                            ohlc[tf][1] = mid
                        if mid < ohlc[tf][2]:
                            ohlc[tf][2] = mid
                        ohlc[tf][3] = mid

    if h2_macro:
        return {
            "H1-MTF-H2-EX": _summarize_engine(eng_h1_h2),
            "H1-MTF-H2-EX-EMA50": _summarize_engine(eng_h1_h2_e50),
            "H1-MTF-H2-EX-EMA200": _summarize_engine(eng_h1_h2_e200),
            "H2-V9": _summarize_engine(eng_h2_v9),
            "H2-V9-EMA50": _summarize_engine(eng_h2_v9_e50),
            "H1-MTF-H4-EX-EMA50": _summarize_engine(eng_h1_h4_e50),
        }

    return {
        "H4-V8": _summarize_engine(eng_h4_v8),
        "H1-MTF-H4-EX": _summarize_engine(eng_h1_mtf),
        "M30-V9": _summarize_engine(eng_m30_v9),
    }
