"""Strictly causal Renko + Main Trend (mtrend) + Backtrader simulator.

Faithfully ports LonesomeTheBlue's Pine Script v4 "Renko Chart" with
Breakout Strategy and Main Trend (mtrend) into:
1. A pure O(1)-per-bar causal indicator state machine (`RenkoMtrendState`).
2. A causal raw-tick-to-OHLC bar aggregator (`stream_ticks_to_ohlc`).
3. A Backtrader Strategy (`RenkoMtrendStrategy`) that executes trades on
   `mtrend` flips (with bid/ask spread & commission support).
4. A TradingView-style dark-theme interactive HTML report (`generate_html_report`).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import backtrader as bt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass
class RenkoBarResult:
    """Indicator state snapshot for a single bar."""

    datetime: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    box: float
    trend: int
    iopenprice: float
    icloseprice: float
    oprice: float
    mtrend: int
    waitit: int
    tsl: float
    tsl2: float
    mtrend_change: int  # +1 flip to up, -1 flip to down, 0 no change
    botrend: int  # +1 breakout uptrend, -1 breakout downtrend, 0 none
    boline: Optional[float]
    set_a: int  # 1 when breakout uptrend starts
    set_b: int  # 1 when breakout downtrend starts


class RenkoMtrendState:
    """Strictly causal bar-by-bar port of LonesomeTheBlue's Pine Script v4."""

    def __init__(
        self,
        mode: str = "ATR",
        modevalue: int = 14,
        boxsize: float = 10.0,
        source: str = "hl",
        tremalen: int = 34,
        barcountwhip: int = 3,
        thsreversal: float = 3.0,
        thsreversal2: float = 1.5,
        breakout_length: int = 1,
        mintick: float = 0.01,
        reversal: int = 2,
    ) -> None:
        self.mode = mode
        self.modevalue = modevalue
        self.boxsize = boxsize
        self.source = source
        self.tremalen = tremalen
        self.barcountwhip = barcountwhip
        self.thsreversal = thsreversal
        self.thsreversal2 = thsreversal2
        self.breakout_length = breakout_length
        self.mintick = mintick
        self.reversal = reversal

        # ATR state (RMA of True Range, matching Pine's atr())
        self.bar_index = 0
        self.prev_close: Optional[float] = None
        self.atr_rma: Optional[float] = None
        self._tr_init: list[float] = []

        # Renko state
        self.box: Optional[float] = None
        self.prev_box: Optional[float] = None
        self.trend: int = 0
        self.prev_trend: int = 0
        self.beginprice: Optional[float] = None
        self.iopenprice: float = 0.0
        self.icloseprice: float = 0.0
        self.prev_icloseprice: float = 0.0

        # mtrend / EMA state
        self.trcnt1: int = 0
        self.countch: int = 0
        self.trch: bool = False
        self.iclose_history: list[float] = []
        self.em_history: list[Optional[float]] = []
        self.obox: Optional[float] = None

        self.trend_up: Optional[float] = None
        self.trend_down: Optional[float] = None
        self.prev_trend_up: Optional[float] = None
        self.prev_trend_down: Optional[float] = None
        self.mtrend: int = 1
        self.prev_mtrend: int = 1
        self.waitit: int = 0
        self.prev_waitit: int = 0
        self.prev2_waitit: int = 0

        # Breakout strategy state
        self.trend_history: list[int] = []
        self.iopen_history: list[float] = []
        self.box_history: list[float] = []
        self.switch: int = 0
        self.botrend: int = 0

    def _conv_atr(self, val: Optional[float]) -> float:
        s = self.mintick if (val is None or math.isnan(val)) else val
        a = 0
        num = self.mintick
        if num < 1:
            for _ in range(20):
                num *= 10
                if num > 1:
                    break
                a += 1
        s = round(s * (10**a)) / (10**a)
        return max(s, self.mintick)

    def _update_atr(self, high: float, low: float, close: float) -> Optional[float]:
        if self.prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self.prev_close), abs(low - self.prev_close))
        self.prev_close = close

        if self.atr_rma is None:
            self._tr_init.append(tr)
            if len(self._tr_init) == self.modevalue:
                self.atr_rma = sum(self._tr_init) / self.modevalue
        else:
            alpha = 1.0 / self.modevalue
            self.atr_rma = alpha * tr + (1.0 - alpha) * self.atr_rma
        return self.atr_rma

    def _mysma(self, length: int) -> Optional[float]:
        if not self.iclose_history or self.iclose_history[-1] == 0:
            return None
        s = self.iclose_history[-1]
        nn = 1
        if length > 1:
            for i in range(len(self.iclose_history) - 1, 0, -1):
                cur = self.iclose_history[i]
                nxt = self.iclose_history[i - 1]
                if cur == 0 or nxt == 0:
                    break
                if cur != nxt:
                    nn += 1
                    s += nxt
                    if nn == length:
                        break
        return s / length if nn == length else None

    def _myema(self, ser: float, length: int, trcnt: int, obox: Optional[float]) -> Optional[float]:
        em: Optional[float] = None
        if self.countch <= length:
            em = self._mysma(length)
        elif (
            len(self.iclose_history) > trcnt
            and obox is not None
            and obox > 0
            and ser != self.iclose_history[-1 - trcnt]
        ):
            prev_ser = self.iclose_history[-1 - trcnt]
            prev_em = self.em_history[-1 - trcnt] if len(self.em_history) > trcnt else None
            prev_em_val = 0.0 if prev_em is None else prev_em
            alpha = 2.0 / (length + 1.0)
            bb = 1 if ser > prev_ser else -1
            kats = self.reversal if self.trch else 1
            st = prev_ser + bb * obox * kats
            em = alpha * st + (1.0 - alpha) * prev_em_val
            st += bb * obox
            for _ in range(4000):
                if (st > ser and bb > 0) or (st < ser and bb < 0):
                    break
                em = alpha * st + (1.0 - alpha) * em
                st += bb * obox

        if em is None and self.em_history:
            em = self.em_history[-1]
        return em

    def _f_brick_high(self) -> bool:
        if self.trend != 1:
            return False
        box_now = self.box_history[-1]
        iclose_now = self.iclose_history[-1]
        iopen_now = self.iopen_history[-1]
        _l = math.floor((iclose_now - iopen_now) / box_now) - 1
        ret = True
        if _l < self.breakout_length:
            n = len(self.trend_history)
            for x in range(min(3001, n - 1)):
                idx = n - 1 - x
                prev_idx = idx - 1
                if prev_idx < 0:
                    ret = False
                    break
                if self.trend_history[idx] != self.trend_history[prev_idx]:
                    t_prev = self.trend_history[prev_idx]
                    ic_prev = self.iclose_history[prev_idx]
                    io_prev = self.iopen_history[prev_idx]
                    b_prev = self.box_history[prev_idx]
                    if t_prev == 1:
                        if ic_prev >= iclose_now:
                            ret = False
                            break
                        _l += math.floor((ic_prev - io_prev) / b_prev)
                    elif t_prev == -1:
                        start = ic_prev + b_prev
                        forlen = math.floor((io_prev - ic_prev) / box_now) - 1
                        for _ in range(max(0, forlen + 1)):
                            if start < iclose_now:
                                _l += 1
                            start += b_prev
                    if _l >= self.breakout_length:
                        ret = True
                        break
        return ret

    def _f_brick_low(self) -> bool:
        if self.trend != -1:
            return False
        box_now = self.box_history[-1]
        iclose_now = self.iclose_history[-1]
        iopen_now = self.iopen_history[-1]
        _l = math.floor((iopen_now - iclose_now) / box_now) - 1
        ret = True
        if _l < self.breakout_length:
            n = len(self.trend_history)
            for x in range(min(3001, n - 1)):
                idx = n - 1 - x
                prev_idx = idx - 1
                if prev_idx < 0:
                    ret = False
                    break
                if self.trend_history[idx] != self.trend_history[prev_idx]:
                    t_prev = self.trend_history[prev_idx]
                    ic_prev = self.iclose_history[prev_idx]
                    io_prev = self.iopen_history[prev_idx]
                    b_prev = self.box_history[prev_idx]
                    if t_prev == -1:
                        if ic_prev <= iclose_now:
                            ret = False
                            break
                        _l += math.floor((io_prev - ic_prev) / b_prev)
                    elif t_prev == 1:
                        start = ic_prev - b_prev
                        forlen = math.floor((ic_prev - io_prev) / box_now) - 1
                        for _ in range(max(0, forlen + 1)):
                            if start > iclose_now:
                                _l += 1
                            start -= b_prev
                    if _l >= self.breakout_length:
                        ret = True
                        break
        return ret

    def update(
        self, dt: pd.Timestamp, open_p: float, high: float, low: float, close: float, volume: float = 1.0
    ) -> RenkoBarResult:
        """Process one OHLC bar causally and return the updated indicator state."""
        atr_val = self._update_atr(high, low, close)
        atrboxsize = self._conv_atr(atr_val)

        if self.box is None:
            self.box = atrboxsize if self.mode == "ATR" else self.boxsize

        prev_box_val = self.box if self.prev_box is None else self.prev_box
        prev_trend_val = self.trend
        prev_iclose_val = self.icloseprice
        prev_iopen_val = self.iopenprice

        currentprice = close if self.source == "close" else (high if self.trend == 1 else low)
        if self.beginprice is None:
            self.beginprice = math.floor(open_p / self.box) * self.box

        iopen = 0.0
        iclose = 0.0

        if self.trend == 0 and self.box * self.reversal <= abs(self.beginprice - currentprice):
            numcell = math.floor(abs(self.beginprice - currentprice) / self.box)
            if self.beginprice > currentprice:
                iopen = self.beginprice
                iclose = self.beginprice - numcell * self.box
                self.trend = -1
            elif self.beginprice < currentprice:
                iopen = self.beginprice
                iclose = self.beginprice + numcell * self.box
                self.trend = 1

        if self.trend == -1:
            nok = True
            if self.beginprice > currentprice and self.box <= abs(self.beginprice - currentprice):
                numcell = math.floor(abs(self.beginprice - currentprice) / self.box)
                iclose = self.beginprice - numcell * self.box
                self.trend = -1
                self.beginprice = iclose
                nok = False
            else:
                iopen = prev_iopen_val if iopen == 0 else iopen
                iclose = prev_iclose_val if iclose == 0 else iclose

            tempcurrent = close if self.source == "close" else high
            if self.beginprice < tempcurrent and self.box * self.reversal <= abs(self.beginprice - tempcurrent) and nok:
                numcell = math.floor(abs(self.beginprice - tempcurrent) / self.box)
                iopen = self.beginprice + self.box
                iclose = self.beginprice + numcell * self.box
                self.trend = 1
                self.beginprice = iclose
            else:
                iopen = prev_iopen_val if iopen == 0 else iopen
                iclose = prev_iclose_val if iclose == 0 else iclose
        elif self.trend == 1:
            nok = True
            if self.beginprice < currentprice and self.box <= abs(self.beginprice - currentprice):
                numcell = math.floor(abs(self.beginprice - currentprice) / self.box)
                iclose = self.beginprice + numcell * self.box
                self.trend = 1
                self.beginprice = iclose
                nok = False
            else:
                iopen = prev_iopen_val if iopen == 0 else iopen
                iclose = prev_iclose_val if iclose == 0 else iclose

            tempcurrent = close if self.source == "close" else low
            if self.beginprice > tempcurrent and self.box * self.reversal <= abs(self.beginprice - tempcurrent) and nok:
                numcell = math.floor(abs(self.beginprice - tempcurrent) / self.box)
                iopen = self.beginprice - self.box
                iclose = self.beginprice - numcell * self.box
                self.trend = -1
                self.beginprice = iclose
            else:
                iopen = prev_iopen_val if iopen == 0 else iopen
                iclose = prev_iclose_val if iclose == 0 else iclose

        self.iopenprice = iopen
        self.icloseprice = iclose

        iclose_changed = self.bar_index > 0 and self.icloseprice != prev_iclose_val
        trend_changed = self.bar_index > 0 and self.trend != prev_trend_val

        if iclose_changed:
            self.box = atrboxsize if self.mode == "ATR" else self.boxsize

        # oprice for Area / Candle plotting
        if self.trend == 1:
            oprice = (prev_iclose_val - prev_box_val) if prev_trend_val == 1 else (prev_iclose_val + prev_box_val)
        elif self.trend == -1:
            oprice = (prev_iclose_val + prev_box_val) if prev_trend_val == -1 else (prev_iclose_val - prev_box_val)
        else:
            oprice = prev_iclose_val
        oprice = max(0.0, oprice)

        # mtrend calculation
        self.trcnt1 = 1 if iclose_changed else min(4000, self.trcnt1 + 1)
        if iclose_changed:
            self.countch += 1
        if trend_changed and iclose_changed:
            self.trch = True
        elif not trend_changed and iclose_changed:
            self.trch = False

        if iclose_changed:
            self.obox = prev_box_val

        self.iclose_history.append(self.icloseprice)
        self.trend_history.append(self.trend)
        self.iopen_history.append(self.iopenprice)
        self.box_history.append(self.box)

        brick_high = self._f_brick_high()
        brick_low = self._f_brick_low()
        set_a = 0
        set_b = 0
        if brick_high and self.switch == 0:
            self.switch = 1
            set_a = 1
        elif brick_low and self.switch == 1:
            self.switch = 0
            set_b = 1
        if set_a == 1:
            self.botrend = 1
        elif set_b == 1:
            self.botrend = -1

        if self.botrend == 1:
            boline = self.icloseprice if self.trend == 1 else oprice
        elif self.botrend == -1:
            boline = oprice if self.trend == 1 else self.icloseprice
        else:
            boline = None

        tmp = self._myema(self.icloseprice, self.tremalen, self.trcnt1, self.obox)
        self.em_history.append(tmp)

        if tmp is not None and self.obox is not None and self.obox > 0:
            tema = self.icloseprice - math.floor((self.icloseprice - tmp) / self.obox) * self.obox
        else:
            tema = None

        if tema is not None:
            upt = min(tema - self.thsreversal * self.box, self.icloseprice - self.reversal * self.box)
            dnt = max(tema + self.thsreversal * self.box, self.icloseprice + self.reversal * self.box)
        else:
            upt = None
            dnt = None

        prev_tu = self.trend_up
        prev_td = self.trend_down

        if iclose_changed and self.waitit == 0 and upt is not None:
            if prev_tu is not None and prev_iclose_val > prev_tu:
                self.trend_up = max(upt, prev_tu)
            else:
                self.trend_up = upt

        if self.mtrend == 1 and self.trend_up is not None and prev_tu is not None and self.trend_up < prev_tu:
            self.trend_up = prev_tu

        if iclose_changed and self.waitit == 0 and dnt is not None:
            if prev_td is not None and prev_iclose_val < prev_td:
                self.trend_down = min(dnt, prev_td)
            else:
                self.trend_down = dnt

        if self.mtrend == -1 and self.trend_down is not None and prev_td is not None and self.trend_down > prev_td:
            self.trend_down = prev_td

        mtrend_before = self.mtrend
        if self.waitit == 0:
            if prev_td is not None and self.icloseprice > prev_td:
                self.mtrend = 1
            elif prev_tu is not None and self.icloseprice < prev_tu:
                self.mtrend = -1

        if self.mtrend != mtrend_before and self.waitit == 0 and self.prev2_waitit == 0:
            self.waitit = 1
        elif self.waitit != 0:
            self.waitit += 1

        if self.waitit > 0:
            self.mtrend = mtrend_before

        if self.waitit > self.barcountwhip:
            if self.mtrend == 1 and self.trend_up is not None:
                if self.icloseprice >= self.trend_up + self.thsreversal2 * self.box:
                    self.waitit = 0
                elif self.icloseprice <= self.trend_up - self.thsreversal2 * self.box:
                    self.waitit = 0
                    self.mtrend = -1
                    if dnt is not None:
                        self.trend_down = min(dnt, prev_td) if (prev_td is not None and prev_iclose_val < prev_td) else dnt
            elif self.mtrend == -1 and self.trend_down is not None:
                if self.icloseprice <= self.trend_down - self.thsreversal2 * self.box:
                    self.waitit = 0
                elif self.icloseprice >= self.trend_down + self.thsreversal2 * self.box:
                    self.waitit = 0
                    self.mtrend = 1
                    if upt is not None:
                        self.trend_up = max(upt, prev_tu) if (prev_tu is not None and prev_iclose_val > prev_tu) else upt

        tsl = (self.trend_up if self.mtrend == 1 else self.trend_down) or 0.0
        if self.mtrend == 1 and self.trend_up is not None:
            tsl2 = self.trend_up + self.thsreversal * self.box
            if tsl2 > self.icloseprice:
                tsl2 = self.icloseprice
        elif self.mtrend == -1 and self.trend_down is not None:
            tsl2 = self.trend_down - self.thsreversal * self.box
            if tsl2 < self.icloseprice:
                tsl2 = self.icloseprice
        else:
            tsl2 = 0.0
        tsl2 = max(0.0, tsl2)

        mtrend_change = 0
        if self.bar_index > 0:
            if self.mtrend > self.prev_mtrend:
                mtrend_change = 1
            elif self.mtrend < self.prev_mtrend:
                mtrend_change = -1

        # Advance previous-bar trackers
        self.prev_box = self.box
        self.prev_trend = self.trend
        self.prev_icloseprice = self.icloseprice
        self.prev2_waitit = self.prev_waitit
        self.prev_waitit = self.waitit
        self.prev_mtrend = self.mtrend
        self.bar_index += 1

        return RenkoBarResult(
            datetime=dt,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            box=self.box,
            trend=self.trend,
            iopenprice=self.iopenprice,
            icloseprice=self.icloseprice,
            oprice=oprice,
            mtrend=self.mtrend,
            waitit=self.waitit,
            tsl=tsl,
            tsl2=tsl2,
            mtrend_change=mtrend_change,
            botrend=self.botrend,
            boline=boline,
            set_a=set_a,
            set_b=set_b,
        )


def stream_ticks_to_ohlc(
    csv_path: str | Path,
    timeframe_minutes: int = 15,
    max_ticks: Optional[int] = None,
) -> pd.DataFrame:
    """Strictly causal tick-by-tick aggregator into OHLCV bars."""
    tf_ms = timeframe_minutes * 60 * 1000
    bars: list[dict] = []
    cur_bucket: Optional[int] = None
    o = h = l = c = v = 0.0

    chunksize = 200_000
    seen = 0
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        for row in chunk.itertuples(index=False):
            ts = int(row.timestamp)
            mid = 0.5 * (float(row.askPrice) + float(row.bidPrice))
            vol = float(row.askVolume) + float(row.bidVolume)
            bucket = (ts // tf_ms) * tf_ms

            if cur_bucket is None:
                cur_bucket = bucket
                o = h = l = c = mid
                v = vol
            elif bucket != cur_bucket:
                bars.append(
                    {
                        "datetime": pd.to_datetime(cur_bucket, unit="ms", utc=True),
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": v,
                    }
                )
                cur_bucket = bucket
                o = h = l = c = mid
                v = vol
            else:
                if mid > h:
                    h = mid
                if mid < l:
                    l = mid
                c = mid
                v += vol

            seen += 1
            if max_ticks is not None and seen >= max_ticks:
                break
        if max_ticks is not None and seen >= max_ticks:
            break

    if cur_bucket is not None:
        bars.append(
            {
                "datetime": pd.to_datetime(cur_bucket, unit="ms", utc=True),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
            }
        )

    df = pd.DataFrame(bars)
    if not df.empty:
        df.set_index("datetime", inplace=True)
    return df


class RenkoMtrendStrategy(bt.Strategy):
    """Backtrader strategy executing on Renko Main Trend (mtrend) flips."""

    params = dict(
        mode="ATR",
        modevalue=14,
        boxsize=10.0,
        source="hl",
        tremalen=34,
        barcountwhip=3,
        thsreversal=3.0,
        thsreversal2=1.5,
        breakout_length=2,
        signal_mode="breakout",
        size=0.1,
        risk_pct=1.0,
        require_mtrend=True,
        require_waitit_zero=True,
        stop_mode="tsl",
        partial_tp_boxes=0.0,
        partial_tp_frac=0.5,
        trail_after_tp=False,
    )

    def __init__(self) -> None:
        self.engine = RenkoMtrendState(
            mode=self.p.mode,
            modevalue=self.p.modevalue,
            boxsize=self.p.boxsize,
            source=self.p.source,
            tremalen=self.p.tremalen,
            barcountwhip=self.p.barcountwhip,
            thsreversal=self.p.thsreversal,
            thsreversal2=self.p.thsreversal2,
            breakout_length=self.p.breakout_length,
        )
        self.results: list[RenkoBarResult] = []
        self.trades_log: list[dict] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []
        self._trade_seq = 0
        self._open_side: Optional[str] = None
        self._open_price: float = 0.0
        self._open_dt: Optional[pd.Timestamp] = None
        self._entry_price: float = 0.0
        self._partial_taken: bool = False
        self._best_price: float = 0.0

    def _compute_order_size(self, res: RenkoBarResult) -> float:
        """Compute position size risking risk_pct% of equity over 2*box, capped by 95% equity."""
        if self.p.risk_pct <= 0:
            return float(self.p.size)
        equity = max(float(self.broker.getvalue()), 0.0)
        if equity <= 0 or res.close <= 0:
            return 0.0
        risk_amount = equity * (float(self.p.risk_pct) / 100.0)
        stop_dist = max(2.0 * float(res.box), 1e-6)
        raw_size = risk_amount / stop_dist
        max_affordable = (equity * 0.95) / float(res.close)
        return round(min(raw_size, max_affordable), 6)

    def next(self) -> None:
        dt = pd.Timestamp(self.data.datetime.datetime(0), tz="UTC")
        res = self.engine.update(
            dt=dt,
            open_p=float(self.data.open[0]),
            high=float(self.data.high[0]),
            low=float(self.data.low[0]),
            close=float(self.data.close[0]),
            volume=float(self.data.volume[0]),
        )
        self.results.append(res)
        self.equity_curve.append((dt, float(self.broker.getvalue())))

        if self.p.signal_mode == "breakout":
            buy_sig = res.set_a == 1
            sell_sig = res.set_b == 1
        else:
            buy_sig = res.mtrend_change == 1
            sell_sig = res.mtrend_change == -1

        allow_long = (not self.p.require_mtrend or res.mtrend == 1) and (
            not self.p.require_waitit_zero or res.waitit == 0
        )
        allow_short = (not self.p.require_mtrend or res.mtrend == -1) and (
            not self.p.require_waitit_zero or res.waitit == 0
        )

        if buy_sig:
            if self.position.size < 0:
                self.close()
            if self.position.size <= 0 and allow_long:
                order_size = self._compute_order_size(res)
                if order_size > 0:
                    self.buy(size=order_size)
        elif sell_sig:
            if self.position.size > 0:
                self.close()
            if self.position.size >= 0 and allow_short:
                order_size = self._compute_order_size(res)
                if order_size > 0:
                    self.sell(size=order_size)
        elif self.position.size > 0 and self.p.stop_mode != "none":
            stop_hit = (
                (self.p.stop_mode == "tsl" and res.tsl > 0 and res.close < res.tsl)
                or (self.p.stop_mode == "oprice" and res.oprice > 0 and res.close < res.oprice)
                or (self.p.stop_mode == "boline" and res.boline is not None and res.close < res.boline)
            )
            if stop_hit:
                self.close()
        elif self.position.size < 0 and self.p.stop_mode != "none":
            stop_hit = (
                (self.p.stop_mode == "tsl" and res.tsl > 0 and res.close > res.tsl)
                or (self.p.stop_mode == "oprice" and res.oprice > 0 and res.close > res.oprice)
                or (self.p.stop_mode == "boline" and res.boline is not None and res.close > res.boline)
            )
            if stop_hit:
                self.close()
                return

        # Track favorable excursion and apply partial TP / trailing stop
        if self.position.size > 0 and self._entry_price > 0:
            self._best_price = max(self._best_price, res.high)
            if (
                not self._partial_taken
                and self.p.partial_tp_boxes > 0
                and (res.close - self._entry_price) >= self.p.partial_tp_boxes * res.box
            ):
                tp_size = round(abs(self.position.size) * float(self.p.partial_tp_frac), 6)
                if tp_size > 0:
                    self.sell(size=tp_size)
                    self._partial_taken = True
            elif self._partial_taken and self.p.trail_after_tp:
                if res.close <= self._entry_price or res.close <= (self._best_price - 2.0 * res.box):
                    self.close()
        elif self.position.size < 0 and self._entry_price > 0:
            self._best_price = min(self._best_price, res.low) if self._best_price > 0 else res.low
            if (
                not self._partial_taken
                and self.p.partial_tp_boxes > 0
                and (self._entry_price - res.close) >= self.p.partial_tp_boxes * res.box
            ):
                tp_size = round(abs(self.position.size) * float(self.p.partial_tp_frac), 6)
                if tp_size > 0:
                    self.buy(size=tp_size)
                    self._partial_taken = True
            elif self._partial_taken and self.p.trail_after_tp:
                if res.close >= self._entry_price or res.close >= (self._best_price + 2.0 * res.box):
                    self.close()

    def notify_trade(self, trade: bt.Trade) -> None:
        dt = pd.Timestamp(self.data.datetime.datetime(0), tz="UTC")
        if trade.justopened:
            self._trade_seq += 1
            self._entry_price = float(trade.price)
            self._partial_taken = False
            self._best_price = float(trade.price)
            side = "buy" if trade.size > 0 else "sell"
            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"Open {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": float(trade.price),
                    "pnl": None,
                }
            )
        elif trade.isclosed:
            self._entry_price = 0.0
            self._partial_taken = False
            self._best_price = 0.0
            side = "buy" if self.trades_log and self.trades_log[-1]["side"] == "buy" else "sell"
            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"close {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": float(self.data.close[0]),
                    "pnl": float(trade.pnlcomm),
                }
            )


def generate_html_report(
    results: list[RenkoBarResult],
    trades_log: list[dict],
    equity_curve: list[tuple[pd.Timestamp, float]],
    output_path: str | Path = "renko_backtest.html",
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
    up_mask = df["trend"] == 1
    dn_mask = df["trend"] == -1
    fig.add_trace(
        go.Scatter(
            x=df["datetime"],
            y=df["icloseprice"].where(up_mask),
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
            y=df["icloseprice"].where(dn_mask),
            mode="lines",
            line=dict(color="#f44336", width=1),
            name="Renko Down",
        ),
        row=1,
        col=1,
    )

    # 2b. Renko Breakout Line (boline: lime when botrend==1, red when botrend==-1)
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

    # 3. Main Trend (Tsl) & Threshold (Tsl2)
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
        title="Renko + Main Trend (mtrend) Backtrader Simulation",
    )
    out = Path(output_path)
    fig.write_html(str(out))
    return out


def run_backtest(
    csv_path: str | Path,
    timeframe_minutes: int = 15,
    max_ticks: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cash: float = 10_000.0,
    commission: float = 0.0005,
    risk_pct: float = 1.0,
    modevalue: int = 14,
    breakout_length: int = 2,
    require_mtrend: bool = True,
    require_waitit_zero: bool = True,
    stop_mode: str = "tsl",
    output_html: str | Path = "renko_backtest.html",
) -> dict:
    """Run the full tick-to-OHLC -> Backtrader -> HTML report pipeline."""
    df = stream_ticks_to_ohlc(csv_path, timeframe_minutes=timeframe_minutes, max_ticks=max_ticks)
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df[df.index < pd.Timestamp(end_date, tz="UTC")]
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=commission)
    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)
    cerebro.addstrategy(
        RenkoMtrendStrategy,
        risk_pct=risk_pct,
        modevalue=modevalue,
        breakout_length=breakout_length,
        require_mtrend=require_mtrend,
        require_waitit_zero=require_waitit_zero,
        stop_mode=stop_mode,
    )
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")

    strats = cerebro.run()
    strat: RenkoMtrendStrategy = strats[0]
    html_path = generate_html_report(strat.results, strat.trades_log, strat.equity_curve, output_html)

    ta = strat.analyzers.trades.get_analysis()
    dd = strat.analyzers.dd.get_analysis()
    total_closed = ta.get("total", {}).get("closed", 0)
    won = ta.get("won", {}).get("total", 0)
    return {
        "bars": len(df),
        "final_value": float(cerebro.broker.getvalue()),
        "total_closed_trades": total_closed,
        "won_trades": won,
        "max_drawdown_pct": float(dd.get("max", {}).get("drawdown", 0.0)),
        "html_path": str(html_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Renko + mtrend Backtrader simulation.")
    parser.add_argument("--csv", default="btcusd-tick-2026-11-01-2026-12-01.csv")
    parser.add_argument("--tf", type=int, default=15, help="Bar timeframe in minutes")
    parser.add_argument("--max-ticks", type=int, default=None, help="Max ticks to stream")
    parser.add_argument("--start-date", default=None, help="Filter start date (UTC), e.g. 2026-12-01")
    parser.add_argument("--end-date", default=None, help="Filter end date (UTC), e.g. 2026-12-02")
    parser.add_argument("--cash", type=float, default=10_000.0, help="Starting cash")
    parser.add_argument("--risk-pct", type=float, default=1.0, help="Risk %% per trade")
    parser.add_argument("--out", default="renko_backtest.html")
    args = parser.parse_args()

    summary = run_backtest(
        args.csv,
        timeframe_minutes=args.tf,
        max_ticks=args.max_ticks,
        start_date=args.start_date,
        end_date=args.end_date,
        cash=args.cash,
        risk_pct=args.risk_pct,
        output_html=args.out,
    )
    print(summary)
