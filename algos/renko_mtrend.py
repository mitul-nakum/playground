"""Causal Renko + Main Trend (mtrend) algorithm state machine.

Faithfully ports LonesomeTheBlue's Pine Script v4 "Renko Chart" with
Breakout Strategy and Main Trend (mtrend) into a pure O(1)-per-bar
causal indicator state machine (`RenkoMtrendState`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import pandas as pd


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
        min_box_pct: float = 0.0,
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
        self.min_box_pct = min_box_pct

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
        eff_atr_box = max(atrboxsize, close * self.min_box_pct) if self.min_box_pct > 0 else atrboxsize

        if self.box is None:
            self.box = eff_atr_box if self.mode == "ATR" else self.boxsize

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
            self.box = eff_atr_box if self.mode == "ATR" else self.boxsize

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
                        self.trend_down = (
                            min(dnt, prev_td) if (prev_td is not None and prev_iclose_val < prev_td) else dnt
                        )
            elif self.mtrend == -1 and self.trend_down is not None:
                if self.icloseprice <= self.trend_down - self.thsreversal2 * self.box:
                    self.waitit = 0
                elif self.icloseprice >= self.trend_down + self.thsreversal2 * self.box:
                    self.waitit = 0
                    self.mtrend = 1
                    if upt is not None:
                        self.trend_up = (
                            max(upt, prev_tu) if (prev_tu is not None and prev_iclose_val > prev_tu) else upt
                        )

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
