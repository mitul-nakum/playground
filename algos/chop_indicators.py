"""Strictly causal chop and trend-strength indicators (ADX, Choppiness Index)."""

from __future__ import annotations

import math
from collections import deque
from typing import Optional


class CausalADX:
    """Wilder's Average Directional Index (ADX), strictly causal."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._prev_high: Optional[float] = None
        self._prev_low: Optional[float] = None
        self._prev_close: Optional[float] = None

        self._tr_sum = 0.0
        self._plus_dm_sum = 0.0
        self._minus_dm_sum = 0.0
        self._smooth_tr: Optional[float] = None
        self._smooth_plus_dm: Optional[float] = None
        self._smooth_minus_dm: Optional[float] = None

        self._dx_buf: list[float] = []
        self._adx: Optional[float] = None
        self._bar_count = 0

    def update(self, high: float, low: float, close: float) -> Optional[float]:
        """Update with a new closed bar and return ADX in [0, 100] or None during warmup."""
        self._bar_count += 1
        if self._prev_close is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None

        tr = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close),
        )
        up_move = high - self._prev_high  # type: ignore[operator]
        down_move = self._prev_low - low  # type: ignore[operator]
        plus_dm = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm = down_move if (down_move > up_move and down_move > 0.0) else 0.0

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        n = self.period
        if self._smooth_tr is None:
            self._tr_sum += tr
            self._plus_dm_sum += plus_dm
            self._minus_dm_sum += minus_dm
            if self._bar_count - 1 < n:
                return None
            self._smooth_tr = self._tr_sum
            self._smooth_plus_dm = self._plus_dm_sum
            self._smooth_minus_dm = self._minus_dm_sum
        else:
            self._smooth_tr = self._smooth_tr - (self._smooth_tr / n) + tr
            self._smooth_plus_dm = self._smooth_plus_dm - (self._smooth_plus_dm / n) + plus_dm  # type: ignore[operator]
            self._smooth_minus_dm = self._smooth_minus_dm - (self._smooth_minus_dm / n) + minus_dm  # type: ignore[operator]

        if self._smooth_tr <= 0.0:
            dx = 0.0
        else:
            plus_di = 100.0 * (self._smooth_plus_dm / self._smooth_tr)  # type: ignore[operator]
            minus_di = 100.0 * (self._smooth_minus_dm / self._smooth_tr)  # type: ignore[operator]
            di_sum = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / di_sum if di_sum > 0.0 else 0.0

        if self._adx is None:
            self._dx_buf.append(dx)
            if len(self._dx_buf) < n:
                return None
            self._adx = sum(self._dx_buf) / n
        else:
            self._adx = ((self._adx * (n - 1)) + dx) / n

        return max(0.0, min(100.0, self._adx))


class CausalCHOP:
    """TradingView Choppiness Index, strictly causal."""

    def __init__(self, period: int = 14) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period
        self._prev_close: Optional[float] = None
        self._tr_win: deque[float] = deque(maxlen=period)
        self._high_win: deque[float] = deque(maxlen=period)
        self._low_win: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float, close: float) -> Optional[float]:
        """Update with a new closed bar and return CHOP in [0, 100] or None during warmup."""
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(
                high - low,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        self._prev_close = close
        self._tr_win.append(tr)
        self._high_win.append(high)
        self._low_win.append(low)

        if len(self._tr_win) < self.period:
            return None

        hl_range = max(self._high_win) - min(self._low_win)
        if hl_range <= 0.0:
            return 100.0
        tr_sum = sum(self._tr_win)
        if tr_sum <= 0.0:
            return 0.0

        val = 100.0 * math.log10(tr_sum / hl_range) / math.log10(self.period)
        return max(0.0, min(100.0, val))


class CausalSuperTrend:
    """Wilder-ATR SuperTrend indicator, strictly causal (+1 bullish, -1 bearish)."""

    def __init__(self, period: int = 10, multiplier: float = 3.0) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self.multiplier = multiplier
        self._prev_close: Optional[float] = None
        self._tr_buf: list[float] = []
        self._atr: Optional[float] = None
        self._final_upper: Optional[float] = None
        self._final_lower: Optional[float] = None
        self._trend: int = 1

    def update(self, high: float, low: float, close: float) -> Optional[int]:
        """Update with a new closed bar and return +1, -1, or None during warmup."""
        tr = (
            high - low
            if self._prev_close is None
            else max(
                high - low,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        )

        if self._atr is None:
            self._tr_buf.append(tr)
            if len(self._tr_buf) < self.period:
                self._prev_close = close
                return None
            self._atr = sum(self._tr_buf) / self.period
        else:
            self._atr = ((self._atr * (self.period - 1)) + tr) / self.period

        hl2 = 0.5 * (high + low)
        basic_upper = hl2 + self.multiplier * self._atr
        basic_lower = hl2 - self.multiplier * self._atr

        if self._final_upper is None or self._prev_close is None:
            self._final_upper = basic_upper
            self._final_lower = basic_lower
            self._trend = 1 if close >= hl2 else -1
        else:
            if basic_upper < self._final_upper or self._prev_close > self._final_upper:
                self._final_upper = basic_upper
            if basic_lower > self._final_lower or self._prev_close < self._final_lower:  # type: ignore[operator]
                self._final_lower = basic_lower

            if self._trend == 1 and close < self._final_lower:
                self._trend = -1
            elif self._trend == -1 and close > self._final_upper:
                self._trend = 1

        self._prev_close = close
        return self._trend


class CausalTTMSqueeze:
    """Strictly causal TTM Squeeze (Bollinger Bands inside Keltner Channels)."""

    def __init__(
        self, length: int = 20, bb_mult: float = 2.0, kc_mult: float = 1.5
    ) -> None:
        self.length = length
        self.bb_mult = bb_mult
        self.kc_mult = kc_mult
        self._closes: deque[float] = deque(maxlen=length)
        self._trs: deque[float] = deque(maxlen=length)
        self._prev_close: Optional[float] = None
        self._ema: Optional[float] = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, high: float, low: float, close: float) -> Optional[bool]:
        """Return True when squeeze is ON (choppy), False when OFF (tradable), or None during warmup."""
        tr = (
            high - low
            if self._prev_close is None
            else max(
                high - low,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        )
        self._prev_close = close
        self._closes.append(close)
        self._trs.append(tr)

        if self._ema is None:
            self._ema = close
        else:
            self._ema = self._alpha * close + (1.0 - self._alpha) * self._ema

        if len(self._closes) < self.length:
            return None

        sma = sum(self._closes) / self.length
        var = sum((c - sma) ** 2 for c in self._closes) / self.length
        std = math.sqrt(var)
        bb_upper = sma + self.bb_mult * std
        bb_lower = sma - self.bb_mult * std

        atr_sma = sum(self._trs) / self.length
        kc_upper = self._ema + self.kc_mult * atr_sma
        kc_lower = self._ema - self.kc_mult * atr_sma

        return bool(bb_upper < kc_upper and bb_lower > kc_lower)


class CausalChopZone:
    """Strictly causal TradingView Chop Zone (EMA angle in degrees)."""

    def __init__(self, ema_period: int = 34, range_period: int = 30) -> None:
        self.ema_period = ema_period
        self.range_period = range_period
        self._alpha = 2.0 / (ema_period + 1.0)
        self._ema: Optional[float] = None
        self._prev_ema: Optional[float] = None
        self._highs: deque[float] = deque(maxlen=range_period)
        self._lows: deque[float] = deque(maxlen=range_period)
        self._bar_count = 0

    def update(self, high: float, low: float, close: float) -> Optional[bool]:
        """Return True when trending (|angle| >= 5 deg), False when choppy, or None during warmup."""
        self._bar_count += 1
        self._highs.append(high)
        self._lows.append(low)

        if self._ema is None:
            self._ema = close
            self._prev_ema = close
        else:
            self._prev_ema = self._ema
            self._ema = self._alpha * close + (1.0 - self._alpha) * self._ema

        if self._bar_count < max(self.ema_period, self.range_period):
            return None

        hl_range = max(self._highs) - min(self._lows)
        if hl_range <= 0.0:
            return False

        norm_slope = (self._ema - self._prev_ema) / hl_range  # type: ignore[operator]
        angle_deg = math.degrees(math.atan(norm_slope * 10.0))
        return abs(angle_deg) >= 5.0
