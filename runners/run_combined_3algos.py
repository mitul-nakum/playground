"""Unified Single-Account Simulation of All 3 Algos (16 Finalised Combos).

Runs all finalised combos concurrently on a single shared account starting at
100,000 cents ($1,000.00 USD) with 1% additive risk per combo:
  - Renko (renko_mtrend): 6 combos (H1-MTF-H2-EX, H1-MTF-H2-EX-EMA50,
    H1-MTF-H2-EX-EMA200, H1-MTF-H4-EX-EMA50, H2-V9, H2-V9-EMA50)
  - GK XAUUSD Sniper Adaptive (gk_xauusd_sniper): 5 3-year-consistent combos
    (2H+none[trail_atr_2.5], 4H+none[trail_atr_2.0], 1H+4H[trail_atr_3.0],
     1H+2H[trail_atr_2.0], 1H+none[trail_atr_1.5])
  - FDAM Auction Map (fdam_auction_map): 5 combos
    (1H+2H strict trail_atr_2.5, 2H+1D strict partial_tp1_trail_2.0,
     2H+1D slope trail_atr_2.0, 2H+4H slope trail_atr_1.5, 2H+none no_htf trail_atr_1.5)
"""

from __future__ import annotations

import argparse
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from algos import get_algo
from algos.chop_indicators import CausalChopZone
from algos.fdam_auction_map import FDAMAuctionMapState
from algos.gk_xauusd_sniper import GKXauusdSniperState
from backtest.tick_replay import CausalEMA
from runners.run_fdam_2024_oos import load_2024_1m_data
from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    load_1m_data,
    resample_with_subbars,
)
from runners.run_fdam_phase2_mtf_matrix import build_htf_ema_trend_strict
from runners.run_gk_phase2_mtf_matrix import build_htf_trend_series

DATA_DIR = Path("data/xauusd")
EVENTS_CACHE = Path("data/cache/combined_3algos_events.pkl")
OUT_MONTHLY_CSV = Path("reports/combined_3algos_monthly.csv")
OUT_QUARTERLY_CSV = Path("reports/combined_3algos_quarterly.csv")
OUT_YEARLY_CSV = Path("reports/combined_3algos_yearly.csv")
OUT_SLEEVES_CSV = Path("reports/combined_3algos_sleeves.csv")
OUT_REPORT_MD = Path("reports/combined_3algos_report.md")

INITIAL_CENTS = 100_000.0  # 100,000 cents = $1,000.00 USD
RISK_PCT = 1.0
LEVERAGE = 100.0


@dataclass
class TradeEvent:
    """Chronological trade lifecycle event for a single sleeve."""

    dt: pd.Timestamp
    sleeve_id: str
    algo_group: str
    event_type: str  # "OPEN", "PARTIAL", "CLOSE"
    direction: int  # +1 long, -1 short
    price: float
    stop_dist: float  # in USD/oz (for OPEN sizing)
    commission_per_unit: float  # in USD/oz per side
    fraction: float = 1.0  # 0.5 for TP1 partial close, 1.0 for full close
    reason: str = ""
    trade_seq: int = 0  # ties OPEN/PARTIAL/CLOSE of the same trade


def _load_all_1m_data() -> pd.DataFrame:
    df_2024 = load_2024_1m_data().loc["2024-01-01":"2024-12-31"]
    df_2526 = load_1m_data().loc["2025-01-01":"2026-12-31"]
    df = pd.concat([df_2024, df_2526])
    return df[~df.index.duplicated(keep="last")].sort_index()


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


def extract_renko_events(csv_paths: list[Path]) -> list[TradeEvent]:
    """Stream raw ticks and extract exact Bid/Ask trade events for all 6 Renko combos."""
    algo_h4 = _make_renko_algo()
    algo_h2 = _make_renko_algo()
    cz_h2 = CausalChopZone(ema_period=34, range_period=30)
    algo_h1 = _make_renko_algo()

    ema50_1d = CausalEMA(50)
    ema200_1d = CausalEMA(200)
    ema50_bias = 0
    ema200_bias = 0

    tfs = (60, 120, 240, 1440)
    tf_ms_map = {tf: tf * 60_000 for tf in tfs}
    cur_bucket: dict[int, int | None] = {tf: None for tf in tfs}
    ohlc: dict[int, list[float]] = {tf: [0.0, 0.0, 0.0, 0.0] for tf in tfs}

    htf_botrend = 0
    h2_botrend = 0

    # Track per-bot open state: None or (direction, trade_seq)
    bots = [
        "H1-MTF-H2-EX",
        "H1-MTF-H2-EX-EMA50",
        "H1-MTF-H2-EX-EMA200",
        "H1-MTF-H4-EX-EMA50",
        "H2-V9",
        "H2-V9-EMA50",
    ]
    open_state: dict[str, tuple[int, int] | None] = {b: None for b in bots}
    seq_counter: dict[str, int] = {b: 0 for b in bots}
    events: list[TradeEvent] = []

    def _close_bot(bot: str, dt: pd.Timestamp, bid: float, ask: float, reason: str) -> None:
        st = open_state[bot]
        if st is None:
            return
        d, seq = st
        fill = bid if d == 1 else ask
        events.append(
            TradeEvent(
                dt=dt,
                sleeve_id=f"Renko:{bot}",
                algo_group="Renko",
                event_type="CLOSE",
                direction=d,
                price=fill,
                stop_dist=0.0,
                commission_per_unit=0.0,
                reason=reason,
                trade_seq=seq,
            )
        )
        open_state[bot] = None

    def _open_bot(bot: str, dt: pd.Timestamp, d: int, bid: float, ask: float, box: float) -> None:
        seq_counter[bot] += 1
        seq = seq_counter[bot]
        fill = ask if d == 1 else bid
        stop_dist = max(2.0 * float(box), 1e-6)
        events.append(
            TradeEvent(
                dt=dt,
                sleeve_id=f"Renko:{bot}",
                algo_group="Renko",
                event_type="OPEN",
                direction=d,
                price=fill,
                stop_dist=stop_dist,
                commission_per_unit=0.0,
                reason="entry",
                trade_seq=seq,
            )
        )
        open_state[bot] = (d, seq)

    for path in sorted(csv_paths):
        for chunk in pd.read_csv(path, chunksize=500_000):
            cols = set(chunk.columns)
            bid_col = "bidPrice" if "bidPrice" in cols else "bid"
            ask_col = "askPrice" if "askPrice" in cols else "ask"
            ts_arr = chunk["timestamp"].to_numpy(dtype=np.int64)
            bid_arr = chunk[bid_col].to_numpy(dtype=float)
            ask_arr = chunk[ask_col].to_numpy(dtype=float)

            for ts, bid, ask in zip(ts_arr, bid_arr, ask_arr):
                mid = 0.5 * (bid + ask)
                ts_int = int(ts)

                closed_1440 = cur_bucket[1440] is not None and (ts_int // tf_ms_map[1440]) * tf_ms_map[1440] != cur_bucket[1440]
                closed_240 = cur_bucket[240] is not None and (ts_int // tf_ms_map[240]) * tf_ms_map[240] != cur_bucket[240]
                closed_120 = cur_bucket[120] is not None and (ts_int // tf_ms_map[120]) * tf_ms_map[120] != cur_bucket[120]
                closed_60 = cur_bucket[60] is not None and (ts_int // tf_ms_map[60]) * tf_ms_map[60] != cur_bucket[60]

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

                if closed_120:
                    dt_close = pd.to_datetime(cur_bucket[120] + tf_ms_map[120], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[120]
                    res_h2 = algo_h2.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    h2_botrend = int(res_h2.botrend)
                    cz_h2_trend = cz_h2.update(h, l, c) is True

                    for bot, bias_req in (("H2-V9", None), ("H2-V9-EMA50", ema50_bias)):
                        st = open_state[bot]
                        if st is not None and st[0] == 1 and res_h2.botrend == -1:
                            _close_bot(bot, dt_close, bid, ask, "botrend_flip")
                            if res_h2.set_b == 1 and cz_h2_trend and (bias_req is None or bias_req == -1):
                                _open_bot(bot, dt_close, -1, bid, ask, res_h2.box)
                        elif st is not None and st[0] == -1 and res_h2.botrend == 1:
                            _close_bot(bot, dt_close, bid, ask, "botrend_flip")
                            if res_h2.set_a == 1 and cz_h2_trend and (bias_req is None or bias_req == 1):
                                _open_bot(bot, dt_close, 1, bid, ask, res_h2.box)
                        elif st is None and cz_h2_trend:
                            if res_h2.set_a == 1 and (bias_req is None or bias_req == 1):
                                _open_bot(bot, dt_close, 1, bid, ask, res_h2.box)
                            elif res_h2.set_b == 1 and (bias_req is None or bias_req == -1):
                                _open_bot(bot, dt_close, -1, bid, ask, res_h2.box)

                if closed_60:
                    dt_close = pd.to_datetime(cur_bucket[60] + tf_ms_map[60], unit="ms", utc=True)  # type: ignore[operator]
                    o, h, l, c = ohlc[60]
                    res_h1 = algo_h1.update(dt=dt_close, open_p=o, high=h, low=l, close=c, volume=1.0)
                    for bot, htf_b, bias_req in (
                        ("H1-MTF-H2-EX", h2_botrend, None),
                        ("H1-MTF-H2-EX-EMA50", h2_botrend, ema50_bias),
                        ("H1-MTF-H2-EX-EMA200", h2_botrend, ema200_bias),
                        ("H1-MTF-H4-EX-EMA50", htf_botrend, ema50_bias),
                    ):
                        st = open_state[bot]
                        if st is not None and st[0] == 1 and htf_b <= 0:
                            _close_bot(bot, dt_close, bid, ask, "exit_gate")
                        elif st is not None and st[0] == -1 and htf_b >= 0:
                            _close_bot(bot, dt_close, bid, ask, "exit_gate")
                        elif st is None:
                            if res_h1.set_a == 1 and htf_b == 1 and (bias_req is None or bias_req == 1):
                                _open_bot(bot, dt_close, 1, bid, ask, res_h1.box)
                            elif res_h1.set_b == 1 and htf_b == -1 and (bias_req is None or bias_req == -1):
                                _open_bot(bot, dt_close, -1, bid, ask, res_h1.box)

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

    return events


def extract_gk_events(
    entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]],
    htf_ohlc_cache: dict[int, pd.DataFrame],
) -> list[TradeEvent]:
    """Extract causal trade events for the 5 3-year-consistent GK combos."""
    combos: list[tuple[str, int, int | None, float]] = [
        ("2H+none[trail_atr_2.5]", 120, None, 2.5),
        ("4H+none[trail_atr_2.0]", 240, None, 2.0),
        ("1H+4H[trail_atr_3.0]", 60, 240, 3.0),
        ("1H+2H[trail_atr_2.0]", 60, 120, 2.0),
        ("1H+none[trail_atr_1.5]", 60, None, 1.5),
    ]
    htf_gk_cache: dict[int, list[tuple[pd.Timestamp, bool, bool]]] = {}
    events: list[TradeEvent] = []

    for cname, e_min, h_min, trail_atr_mult in combos:
        sleeve_id = f"GK:{cname}"
        df_entry, _ = entry_cache[e_min]
        if h_min is None:
            htf_series = None
        else:
            if h_min not in htf_gk_cache:
                htf_gk_cache[h_min] = build_htf_trend_series(htf_ohlc_cache[h_min], h_min)
            htf_series = htf_gk_cache[h_min]

        algo = GKXauusdSniperState(tp_move=11.0)
        pos_dir = 0
        entry_price = 0.0
        peak_price = 0.0
        trough_price = 0.0
        sl_price: float | None = None
        seq = 0

        htf_idx = 0
        n_htf = len(htf_series) if htf_series is not None else 0
        htf_bull = htf_series is None
        htf_bear = htf_series is None

        opens = df_entry["open"].to_numpy()
        highs = df_entry["high"].to_numpy()
        lows = df_entry["low"].to_numpy()
        closes = df_entry["close"].to_numpy()
        vols = df_entry["volume"].to_numpy()
        dts = df_entry.index
        bar_offset = pd.Timedelta(minutes=e_min)

        for i in range(len(df_entry)):
            dt = dts[i]
            if htf_series is not None:
                while htf_idx < n_htf and htf_series[htf_idx][0] <= dt:
                    _, htf_bull, htf_bear = htf_series[htf_idx]
                    htf_idx += 1

            o, h, l, c, v = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i]), float(vols[i])
            res = algo.update(dt, o, h, l, c, v)
            dt_exec = dt + bar_offset

            # 1. Trailing SL check
            if pos_dir == 1:
                if sl_price is not None and l <= sl_price:
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "CLOSE", 1, sl_price, 0.0, 0.35, 1.0, "trail_sl", seq))
                    pos_dir = 0
                    sl_price = None
                else:
                    peak_price = max(peak_price, h)
                    cand_sl = peak_price - trail_atr_mult * res.atr
                    sl_price = cand_sl if sl_price is None else max(sl_price, cand_sl)
            elif pos_dir == -1:
                if sl_price is not None and h >= sl_price:
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "CLOSE", -1, sl_price, 0.0, 0.35, 1.0, "trail_sl", seq))
                    pos_dir = 0
                    sl_price = None
                else:
                    trough_price = min(trough_price, l)
                    cand_sl = trough_price + trail_atr_mult * res.atr
                    sl_price = cand_sl if sl_price is None else min(sl_price, cand_sl)

            # 2. Opposite flip exit + MTF-gated new entry
            if res.final_buy:
                if pos_dir == -1:
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "CLOSE", -1, c, 0.0, 0.35, 1.0, "flip", seq))
                    pos_dir = 0
                    sl_price = None
                if pos_dir == 0 and htf_bull:
                    seq += 1
                    risk_dist = max(2.0 * res.atr, 1.0)
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "OPEN", 1, c, risk_dist, 0.35, 1.0, "entry", seq))
                    pos_dir = 1
                    entry_price = c
                    peak_price = c
                    sl_price = c - trail_atr_mult * res.atr
            elif res.final_sell:
                if pos_dir == 1:
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "CLOSE", 1, c, 0.0, 0.35, 1.0, "flip", seq))
                    pos_dir = 0
                    sl_price = None
                if pos_dir == 0 and htf_bear:
                    seq += 1
                    risk_dist = max(2.0 * res.atr, 1.0)
                    events.append(TradeEvent(dt_exec, sleeve_id, "GK", "OPEN", -1, c, risk_dist, 0.35, 1.0, "entry", seq))
                    pos_dir = -1
                    entry_price = c
                    trough_price = c
                    sl_price = c + trail_atr_mult * res.atr

    return events


def extract_fdam_events(
    entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]],
    htf_ohlc_cache: dict[int, pd.DataFrame],
) -> list[TradeEvent]:
    """Extract causal trade events for the 5 finalised FDAM combos."""
    specs: list[tuple[str, int, int | None, str, str, float]] = [
        ("1H+2H(strict)[trail_atr_2.5]", 60, 120, "strict", "trail", 2.5),
        ("2H+1D(strict)[partial_tp1_trail_2.0]", 120, 1440, "strict", "partial_trail", 2.0),
        ("2H+1D(slope)[trail_atr_2.0]", 120, 1440, "slope", "trail", 2.0),
        ("2H+4H(slope)[trail_atr_1.5]", 120, 240, "slope", "trail", 1.5),
        ("2H+none(no_htf)[trail_atr_1.5]", 120, None, "no_htf", "trail", 1.5),
    ]
    htf_fdam_cache: dict[tuple[str, int], list[tuple[pd.Timestamp, bool, bool]]] = {}
    events: list[TradeEvent] = []

    for cname, e_min, h_min, mtf_mode, mode_type, trail_atr_mult in specs:
        sleeve_id = f"FDAM:{cname}"
        df, sub_bars = entry_cache[e_min]
        if mtf_mode == "no_htf" or h_min is None:
            htf_series = [(df.index[0], True, True)]
        else:
            if (mtf_mode, h_min) not in htf_fdam_cache:
                df_h = htf_ohlc_cache[h_min]
                htf_fdam_cache[(mtf_mode, h_min)] = (
                    build_htf_ema_trend_strict(df_h, h_min, 21)
                    if mtf_mode == "strict"
                    else build_htf_ema_series(df_h, h_min, 21)
                )
            htf_series = htf_fdam_cache[(mtf_mode, h_min)]

        algo = FDAMAuctionMapState(rnd_step=50.0, cd_bars=20, k1=1.5, k2=2.5, k3=1.5)
        pos_dir = 0
        rem_frac = 1.0
        entry_price = 0.0
        sl_price = 0.0
        tp1_price = 0.0
        tp2_price = 0.0
        tp1_hit = False
        peak_price = 0.0
        trough_price = 0.0
        seq = 0

        htf_idx = 0
        n_htf = len(htf_series)
        htf_up = False
        htf_dn = False

        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        vols = df["volume"].to_numpy()
        dts = df.index
        bar_offset = pd.Timedelta(minutes=e_min)

        for i in range(len(df)):
            dt = dts[i]
            while htf_idx < n_htf and htf_series[htf_idx][0] <= dt:
                _, htf_up, htf_dn = htf_series[htf_idx]
                htf_idx += 1

            o, h, l, c, v = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i]), float(vols[i])
            sb = sub_bars[i]
            res = algo.update(dt, o, h, l, c, v, sub_bars=sb, htf_long_ok=htf_up, htf_short_ok=htf_dn)
            dt_exec = dt + bar_offset

            if pos_dir == 1:
                if l <= sl_price:
                    events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", 1, sl_price, 0.0, 0.35, rem_frac, "SL", seq))
                    pos_dir = 0
                else:
                    if mode_type in ("partial_be", "partial_trail") and (not tp1_hit) and h >= tp1_price:
                        half = rem_frac * 0.5
                        events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "PARTIAL", 1, tp1_price, 0.0, 0.35, half, "TP1_PARTIAL", seq))
                        rem_frac -= half
                        tp1_hit = True
                        sl_price = max(sl_price, entry_price)

                    if pos_dir == 1:
                        if mode_type == "native" and h >= tp2_price:
                            events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", 1, tp2_price, 0.0, 0.35, rem_frac, "TP2", seq))
                            pos_dir = 0
                        elif mode_type in ("trail", "partial_trail"):
                            peak_price = max(peak_price, h)
                            if trail_atr_mult > 0:
                                sl_price = max(sl_price, peak_price - trail_atr_mult * res.atr_robust)
                            if res.raw_short:
                                events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", 1, c, 0.0, 0.35, rem_frac, "FLIP", seq))
                                pos_dir = 0
            elif pos_dir == -1:
                if h >= sl_price:
                    events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", -1, sl_price, 0.0, 0.35, rem_frac, "SL", seq))
                    pos_dir = 0
                else:
                    if mode_type in ("partial_be", "partial_trail") and (not tp1_hit) and l <= tp1_price:
                        half = rem_frac * 0.5
                        events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "PARTIAL", -1, tp1_price, 0.0, 0.35, half, "TP1_PARTIAL", seq))
                        rem_frac -= half
                        tp1_hit = True
                        sl_price = min(sl_price, entry_price)

                    if pos_dir == -1:
                        if mode_type == "native" and l <= tp2_price:
                            events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", -1, tp2_price, 0.0, 0.35, rem_frac, "TP2", seq))
                            pos_dir = 0
                        elif mode_type in ("trail", "partial_trail"):
                            trough_price = min(trough_price, l)
                            if trail_atr_mult > 0:
                                sl_price = min(sl_price, trough_price + trail_atr_mult * res.atr_robust)
                            if res.raw_long:
                                events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "CLOSE", -1, c, 0.0, 0.35, rem_frac, "FLIP", seq))
                                pos_dir = 0

            # New entries
            if pos_dir == 0 and (res.fire_long or res.fire_short) and res.sizing_unit > 0:
                sl_dist = max(1.5 * res.sizing_unit, 0.5)
                risk_dist = sl_dist + 2.0 * 0.35
                seq += 1
                if res.fire_long:
                    events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "OPEN", 1, c, risk_dist, 0.35, 1.0, "entry", seq))
                    pos_dir = 1
                    rem_frac = 1.0
                    entry_price = c
                    sl_price = c - 1.5 * res.sizing_unit
                    tp1_price = c + 1.5 * res.sizing_unit
                    tp2_price = c + res.eff_k2 * res.sizing_unit
                    tp1_hit = False
                    peak_price = h
                else:
                    events.append(TradeEvent(dt_exec, sleeve_id, "FDAM", "OPEN", -1, c, risk_dist, 0.35, 1.0, "entry", seq))
                    pos_dir = -1
                    rem_frac = 1.0
                    entry_price = c
                    sl_price = c + 1.5 * res.sizing_unit
                    tp1_price = c - 1.5 * res.sizing_unit
                    tp2_price = c - res.eff_k2 * res.sizing_unit
                    tp1_hit = False
                    trough_price = l

    return events


def simulate_unified_account(
    events: list[TradeEvent],
    hourly_close: pd.Series,
    initial_cents: float = INITIAL_CENTS,
    risk_pct: float = RISK_PCT,
    leverage: float = LEVERAGE,
    max_dd_limit: float | None = None,
    monthly_dd_limit: float | None = None,
    floating_dd_limit: float | None = None,
) -> dict[str, Any]:
    """Replay all trade events chronologically on one shared account (in cents)."""
    # Sort events by timestamp, with CLOSE/PARTIAL before OPEN at identical timestamps
    order_map = {"CLOSE": 0, "PARTIAL": 1, "OPEN": 2}
    sorted_events = sorted(events, key=lambda e: (e.dt, order_map[e.event_type], e.sleeve_id))

    cash_cents = float(initial_cents)
    peak_eq = float(initial_cents)
    month_peak_eq = float(initial_cents)
    cur_ym: tuple[int, int] | None = None
    blocked_opens = 0
    # Open positions keyed by (sleeve_id, trade_seq): {dir, units_orig, units_rem, entry_price, comm, algo_group}
    open_pos: dict[tuple[str, int], dict[str, Any]] = {}
    trade_log: list[dict[str, Any]] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = []

    # Pre-index hourly prices for fast lookup
    h_idx = hourly_close.index
    h_vals = hourly_close.to_numpy(dtype=float)
    n_h = len(h_idx)

    ev_idx = 0
    n_ev = len(sorted_events)

    def _current_equity(ref_price: float) -> float:
        unreal = 0.0
        for p in open_pos.values():
            unreal += p["dir"] * (ref_price - p["entry_price"]) * p["units_rem"] * 100.0
        return cash_cents + unreal

    def _used_margin(ref_price: float) -> float:
        notional_cents = 0.0
        for p in open_pos.values():
            notional_cents += p["units_rem"] * ref_price * 100.0
        return notional_cents / leverage

    for i in range(n_h):
        h_dt = h_idx[i]
        h_price = float(h_vals[i])
        ym = (h_dt.year, h_dt.month)
        if cur_ym != ym:
            cur_ym = ym
            month_peak_eq = _current_equity(h_price)

        while ev_idx < n_ev and sorted_events[ev_idx].dt <= h_dt:
            ev = sorted_events[ev_idx]
            ev_idx += 1
            key = (ev.sleeve_id, ev.trade_seq)
            ev_ym = (ev.dt.year, ev.dt.month)
            if cur_ym != ev_ym:
                cur_ym = ev_ym
                month_peak_eq = _current_equity(ev.price)

            if ev.event_type == "OPEN":
                eq = _current_equity(ev.price)
                if eq > peak_eq:
                    peak_eq = eq
                if eq > month_peak_eq:
                    month_peak_eq = eq
                cur_dd = ((peak_eq - eq) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
                m_dd = ((month_peak_eq - eq) / month_peak_eq) * 100.0 if month_peak_eq > 0 else 0.0
                float_dd = max(0.0, ((cash_cents - eq) / cash_cents) * 100.0) if cash_cents > 0 else 0.0
                if max_dd_limit is not None and cur_dd > max_dd_limit:
                    blocked_opens += 1
                    continue
                if monthly_dd_limit is not None and m_dd > monthly_dd_limit:
                    blocked_opens += 1
                    continue
                if floating_dd_limit is not None and float_dd > floating_dd_limit:
                    blocked_opens += 1
                    continue
                if eq <= 0 or ev.stop_dist <= 0 or ev.price <= 0:
                    continue
                risk_cents = eq * (risk_pct / 100.0)
                raw_units = risk_cents / (ev.stop_dist * 100.0)
                free_margin = max(0.0, eq - _used_margin(ev.price))
                max_units = (free_margin * leverage * 0.95) / (ev.price * 100.0)
                units = min(raw_units, max_units)
                units = round(units, 4)
                if units <= 0:
                    continue
                open_pos[key] = {
                    "sleeve_id": ev.sleeve_id,
                    "algo_group": ev.algo_group,
                    "dir": ev.direction,
                    "units_orig": units,
                    "units_rem": units,
                    "entry_price": ev.price,
                    "entry_dt": ev.dt,
                    "comm": ev.commission_per_unit,
                }
            elif ev.event_type in ("PARTIAL", "CLOSE"):
                pos = open_pos.get(key)
                if pos is None:
                    continue
                if ev.event_type == "PARTIAL":
                    close_units = pos["units_orig"] * ev.fraction
                    close_units = min(close_units, pos["units_rem"])
                else:
                    close_units = pos["units_rem"]

                pnl_usd = (ev.price - pos["entry_price"]) * pos["dir"] * close_units - 2.0 * pos["comm"] * close_units
                pnl_cents = pnl_usd * 100.0
                cash_cents += pnl_cents
                pos["units_rem"] -= close_units

                trade_log.append(
                    {
                        "sleeve_id": pos["sleeve_id"],
                        "algo_group": pos["algo_group"],
                        "entry_dt": pos["entry_dt"],
                        "exit_dt": ev.dt,
                        "dir": "LONG" if pos["dir"] == 1 else "SHORT",
                        "units": close_units,
                        "entry_price": pos["entry_price"],
                        "exit_price": ev.price,
                        "pnl_cents": pnl_cents,
                        "reason": ev.reason,
                    }
                )
                if ev.event_type == "CLOSE" or pos["units_rem"] <= 1e-9:
                    open_pos.pop(key, None)

        cur_eq = _current_equity(h_price)
        if cur_eq > peak_eq:
            peak_eq = cur_eq
        if cur_eq > month_peak_eq:
            month_peak_eq = cur_eq
        equity_curve.append((h_dt, cur_eq))

    return {
        "equity_curve": equity_curve,
        "trades": trade_log,
        "final_cash_cents": cash_cents,
        "blocked_opens": blocked_opens,
    }


def _compute_period_table(eq_series: pd.Series, freq: str, initial_cents: float) -> pd.DataFrame:
    """Compute period-by-period return %, PnL (cents), start/end balance (cents)."""
    # Prepend initial balance at start
    period_ends = eq_series.resample(freq).last().dropna()
    rows = []
    prev_eq = initial_cents
    for dt, end_eq in period_ends.items():
        pnl_cents = float(end_eq - prev_eq)
        ret_pct = (pnl_cents / prev_eq) * 100.0 if prev_eq > 0 else 0.0
        if freq == "ME":
            label = dt.strftime("%Y-%m")
        elif freq == "QE":
            q = (dt.month - 1) // 3 + 1
            label = f"{dt.year}-Q{q}"
        else:
            label = dt.strftime("%Y")
        rows.append(
            {
                "Period": label,
                "Start (cents)": round(prev_eq, 2),
                "End (cents)": round(float(end_eq), 2),
                "PnL (cents)": round(pnl_cents, 2),
                "Return %": round(ret_pct, 2),
            }
        )
        prev_eq = float(end_eq)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 3-algo single-account simulator.")
    parser.add_argument("--max-dd", type=float, default=None, help="Block new trades when all-time DD > X%%")
    parser.add_argument("--monthly-dd", type=float, default=None, help="Block new trades for rest of month when monthly DD > X%%")
    parser.add_argument("--floating-dd", type=float, default=None, help="Block new trades while floating open-trade DD vs balance > X%%")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild cached trade events from raw ticks/1m")
    parser.add_argument("--rebuild-gk", action="store_true", help="Rebuild only GK events in cache")
    parser.add_argument("--rebuild-fdam", action="store_true", help="Rebuild only FDAM events in cache")
    args = parser.parse_args()

    if EVENTS_CACHE.exists() and not args.rebuild:
        print(f"Loading cached events from {EVENTS_CACHE}...")
        with open(EVENTS_CACHE, "rb") as f:
            cached = pickle.load(f)
        all_events = cached["all_events"]
        hourly_close = cached["hourly_close"]
        if args.rebuild_gk or args.rebuild_fdam:
            df_1m = _load_all_1m_data()
            entry_cache = {tf: resample_with_subbars(df_1m, tf) for tf in (60, 120, 240)}
            htf_ohlc_cache = {
                120: entry_cache[120][0],
                240: entry_cache[240][0],
                1440: resample_with_subbars(df_1m, 1440)[0],
            }
            if args.rebuild_gk:
                print("Rebuilding GK events (5 3-year-consistent combos)...")
                gk_events = extract_gk_events(entry_cache, htf_ohlc_cache)
                all_events = [e for e in all_events if e.algo_group != "GK"] + gk_events
                print(f"  Updated cache with {len(gk_events)} GK events.")
            if args.rebuild_fdam:
                print("Rebuilding FDAM events (5 3-year-consistent combos)...")
                fdam_events = extract_fdam_events(entry_cache, htf_ohlc_cache)
                all_events = [e for e in all_events if e.algo_group != "FDAM"] + fdam_events
                print(f"  Updated cache with {len(fdam_events)} FDAM events.")
            with open(EVENTS_CACHE, "wb") as f:
                pickle.dump({"all_events": all_events, "hourly_close": hourly_close}, f)
    else:
        print("Loading 1m XAUUSD data (2024-01-01 to 2026-12-11)...")
        df_1m = _load_all_1m_data()
        print(f"Loaded {len(df_1m):,} 1m bars ({df_1m.index[0]} -> {df_1m.index[-1]})")

        entry_cache: dict[int, tuple[pd.DataFrame, list[Any]]] = {}
        for tf_min in (15, 30, 60, 120, 240):
            entry_cache[tf_min] = resample_with_subbars(df_1m, tf_min)

        htf_ohlc_cache: dict[int, pd.DataFrame] = {}
        for tf_min in (120, 240, 1440):
            if tf_min in entry_cache:
                htf_ohlc_cache[tf_min] = entry_cache[tf_min][0]
            else:
                htf_ohlc_cache[tf_min], _ = resample_with_subbars(df_1m, tf_min)

        print("Extracting GK events (5 combos)...")
        gk_events = extract_gk_events(entry_cache, htf_ohlc_cache)
        print(f"  GK events: {len(gk_events)}")

        print("Extracting FDAM events (5 combos)...")
        fdam_events = extract_fdam_events(entry_cache, htf_ohlc_cache)
        print(f"  FDAM events: {len(fdam_events)}")

        print("Extracting Renko raw-tick Bid/Ask events (6 combos)...")
        tick_csvs = sorted(DATA_DIR.glob("xauusd-tick-*.csv"))
        renko_events = extract_renko_events(tick_csvs)
        print(f"  Renko events: {len(renko_events)}")

        all_events = renko_events + gk_events + fdam_events
        hourly_close = df_1m["close"].resample("1h").last().dropna()
        EVENTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(EVENTS_CACHE, "wb") as f:
            pickle.dump({"all_events": all_events, "hourly_close": hourly_close}, f)
        print(f"Cached events to {EVENTS_CACHE}")

    dd_lbl = ""
    if args.max_dd is not None:
        dd_lbl += f" | max_dd_gate={args.max_dd:.1f}%"
    if args.monthly_dd is not None:
        dd_lbl += f" | monthly_dd_gate={args.monthly_dd:.1f}%"
    if args.floating_dd is not None:
        dd_lbl += f" | floating_dd_gate={args.floating_dd:.1f}%"
    print(f"\nSimulating unified single account (start={INITIAL_CENTS:,.0f} cents, 1% additive risk per combo{dd_lbl})...")
    res = simulate_unified_account(
        all_events,
        hourly_close,
        initial_cents=INITIAL_CENTS,
        risk_pct=RISK_PCT,
        leverage=LEVERAGE,
        max_dd_limit=args.max_dd,
        monthly_dd_limit=args.monthly_dd,
        floating_dd_limit=args.floating_dd,
    )
    if args.max_dd is not None or args.monthly_dd is not None or args.floating_dd is not None:
        print(f"Blocked new trade opens: {res['blocked_opens']}")

    eq_df = pd.Series(
        [v for _, v in res["equity_curve"]],
        index=pd.DatetimeIndex([t for t, _ in res["equity_curve"]]),
    )
    eq_vals = eq_df.to_numpy(dtype=float)
    final_eq = float(eq_vals[-1])
    total_ret_pct = ((final_eq - INITIAL_CENTS) / INITIAL_CENTS) * 100.0
    peaks = np.maximum.accumulate(eq_vals)
    max_dd_pct = float(np.max((peaks - eq_vals) / peaks * 100.0))

    daily_eq = eq_df.resample("1D").last().dropna()
    daily_rets = daily_eq.pct_change().dropna()
    sharpe = float((daily_rets.mean() / daily_rets.std(ddof=1)) * math.sqrt(252.0)) if len(daily_rets) > 1 and daily_rets.std(ddof=1) > 0 else 0.0
    n_days = max(1, (eq_df.index[-1] - eq_df.index[0]).days)
    cagr_pct = (((final_eq / INITIAL_CENTS) ** (365.0 / n_days)) - 1.0) * 100.0
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 0 else 0.0

    trades_df = pd.DataFrame(res["trades"])
    total_trades = len(trades_df)
    wins = trades_df[trades_df["pnl_cents"] > 0]
    losses = trades_df[trades_df["pnl_cents"] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades else 0.0
    pf = (wins["pnl_cents"].sum() / abs(losses["pnl_cents"].sum())) if len(losses) and losses["pnl_cents"].sum() != 0 else 99.9

    monthly_df = _compute_period_table(eq_df, "ME", INITIAL_CENTS)
    quarterly_df = _compute_period_table(eq_df, "QE", INITIAL_CENTS)
    yearly_df = _compute_period_table(eq_df, "YE", INITIAL_CENTS)

    # Monthly averages
    avg_monthly_ret_pct = float(monthly_df["Return %"].mean())
    median_monthly_ret_pct = float(monthly_df["Return %"].median())
    avg_monthly_pnl_cents = float(monthly_df["PnL (cents)"].mean())
    pos_months = int((monthly_df["Return %"] > 0).sum())
    neg_months = int((monthly_df["Return %"] < 0).sum())
    total_months = len(monthly_df)
    cagr_monthly_pct = (((final_eq / INITIAL_CENTS) ** (1.0 / max(1, total_months))) - 1.0) * 100.0

    # Per-algo & per-sleeve breakdown
    sleeve_rows = []
    for sid, grp in trades_df.groupby("sleeve_id"):
        w = grp[grp["pnl_cents"] > 0]
        l = grp[grp["pnl_cents"] <= 0]
        gp = float(w["pnl_cents"].sum())
        gl = abs(float(l["pnl_cents"].sum()))
        sleeve_rows.append(
            {
                "Sleeve": sid,
                "Algo": grp["algo_group"].iloc[0],
                "Trades": len(grp),
                "Win %": round(len(w) / len(grp) * 100.0, 2),
                "PF": round(gp / gl if gl > 0 else 99.9, 2),
                "PnL (cents)": round(float(grp["pnl_cents"].sum()), 2),
            }
        )
    sleeves_df = pd.DataFrame(sleeve_rows).sort_values("PnL (cents)", ascending=False)

    algo_summary = (
        trades_df.groupby("algo_group")
        .agg(
            Trades=("pnl_cents", "count"),
            Wins=("pnl_cents", lambda s: int((s > 0).sum())),
            PnL_cents=("pnl_cents", "sum"),
        )
        .reset_index()
    )
    algo_summary["Win %"] = (algo_summary["Wins"] / algo_summary["Trades"] * 100.0).round(2)
    algo_summary["PnL (cents)"] = algo_summary["PnL_cents"].round(2)

    # Save CSVs
    OUT_MONTHLY_CSV.parent.mkdir(parents=True, exist_ok=True)
    monthly_df.to_csv(OUT_MONTHLY_CSV, index=False)
    quarterly_df.to_csv(OUT_QUARTERLY_CSV, index=False)
    yearly_df.to_csv(OUT_YEARLY_CSV, index=False)
    sleeves_df.to_csv(OUT_SLEEVES_CSV, index=False)

    print("\n" + "=" * 78)
    print("UNIFIED 3-ALGO (16-COMBO) SINGLE ACCOUNT SUMMARY (100,000 cents start)")
    print("=" * 78)
    print(f"Start Balance   : {INITIAL_CENTS:,.2f} cents ($1,000.00)")
    print(f"Final Balance   : {final_eq:,.2f} cents (${final_eq / 100.0:,.2f})")
    print(f"Total Return    : +{total_ret_pct:,.2f}%")
    print(f"CAGR            : +{cagr_pct:.2f}%")
    print(f"Max Drawdown    : {max_dd_pct:.2f}%")
    print(f"Sharpe / Calmar : {sharpe:.2f} / {calmar:.2f}")
    print(f"Total Trades    : {total_trades} (WR {win_rate:.2f}%, PF {pf:.2f})")
    print(f"Monthly Average : {avg_monthly_ret_pct:+.2f}% arithmetic | {cagr_monthly_pct:+.2f}% geometric (CMGR) | median {median_monthly_ret_pct:+.2f}%")
    print(f"Avg Monthly PnL : {avg_monthly_pnl_cents:+,.2f} cents/month")
    print(f"Positive Months : {pos_months}/{total_months} (Negative: {neg_months}/{total_months})")
    print("\n--- Yearly ---")
    print(yearly_df.to_string(index=False))
    print("\n--- Quarterly ---")
    print(quarterly_df.to_string(index=False))
    print("\n--- Monthly ---")
    print(monthly_df.to_string(index=False))
    print("\n--- Algo Contribution ---")
    print(algo_summary[["algo_group", "Trades", "Win %", "PnL (cents)"]].to_string(index=False))
    print("\n--- Per-Sleeve Contribution ---")
    print(sleeves_df.to_string(index=False))


if __name__ == "__main__":
    main()
